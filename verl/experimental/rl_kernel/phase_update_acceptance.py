# SPDX-License-Identifier: Apache-2.0
"""Independently verify three real native updates and their complete recovery."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import torch
from examples.operators.dsv4_4l.optimizer_evidence import verify_optimizer_transition
from rl_engine.integrations.common.response_bitwise import compare_fp32_bytes

from verl.experimental.rl_kernel.phase_checkpoint import (
    OMIT_FROZEN,
    file_sha256,
    frozen_summary,
    state_digest,
    verify_sources,
)


def read(path):
    return json.loads(Path(path).read_text())


def digest(value):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def restore_receipts(root, version, rank):
    """Every restore of checkpoint-v{version}: the next update, if any, and both post-update audits."""
    names = ([f"update-{version + 1}"] if version < 3 else []) + [f"v{version}-actor-audit", f"v{version}-fixed-actor"]
    return [(name, read(root / name / f"restore-rank-{rank}.json")) for name in names]


def verify_omitted_frozen(root, version, rank, manifest, record, payload, lock, lock_sha256, previous):
    """A checkpoint without the frozen original tensors: they are named, came from original tensors
    whose bytes match the lock, did not change across updates, and every restore of this checkpoint
    rebuilt them to the saved digest."""
    if manifest["model_lock_sha256"] != lock_sha256:
        raise ValueError("checkpoint was saved against another checkpoint lock")
    if payload["schema_version"] != 2 or payload["checkpoint_format"] != OMIT_FROZEN:
        raise ValueError("raw saved state is not an omit-frozen checkpoint")
    if len(payload["frozen"]) != len(payload["models"]):
        raise ValueError("frozen record does not cover every model chunk")
    summaries = []
    for state, frozen in zip(payload["models"], payload["frozen"], strict=True):
        verify_sources(frozen["source_sha256"], lock)
        if not frozen["names"] or set(frozen["names"]) & set(state):
            raise ValueError("frozen original tensors are missing or also saved")
        summaries.append(frozen_summary(frozen))
    if record["frozen"] != summaries:
        raise ValueError("manifest frozen record differs from the raw saved state")
    if previous is not None and summaries != previous:
        raise ValueError("frozen original tensors changed between updates")
    for name, receipt in restore_receipts(root, version, rank):
        if (
            receipt.get("checkpoint_format") != OMIT_FROZEN
            or receipt["weight_version"] != version
            or receipt["model_lock_sha256"] != lock_sha256
            or receipt["frozen"] != summaries
            or receipt["model_state_digest"] != record["model_state_digest"]
            or receipt["optimizer_state_digest"] != record["optimizer_state_digest"]
        ):
            raise ValueError(f"{name} did not restore checkpoint-v{version} with its frozen original tensors")
    return summaries


def verify(root, model_lock=None):
    """``model_lock``: the original checkpoint lock; required for, and only for, omit-frozen checkpoints."""
    steps = read(root / "steps.json")
    if len(steps) != 3 or [s["update"] for s in steps] != [1, 2, 3]:
        raise ValueError("exactly three consecutive updates are required")
    lock = lock_sha256 = None
    if model_lock is not None:
        lock, lock_sha256 = read(model_lock), file_sha256(model_lock)
    previous_payloads = {}
    previous_frozen = {}
    expected_world = None
    checked = []
    for step in steps:
        version = step["update"]
        update = root / f"update-{version}"
        checkpoint = root / f"checkpoint-v{version}"
        manifest = read(checkpoint / "manifest.json")
        if manifest.get("checkpoint_format") != (None if lock is None else OMIT_FROZEN):
            raise ValueError("checkpoint format and --model-lock disagree (omit-frozen needs the lock)")
        world = manifest["world_size"]
        # PP2 x dense DP: 2 (N1-N4), 8 (N5, DP4), 16 (M4H, DP8). The stage logic below is two-stage.
        if world not in (2, 8, 16) or (expected_world is not None and world != expected_world):
            raise ValueError("actor world size must be 2, 8 or 16 (PP2 x DP1/4/8) and constant across updates")
        expected_world = world
        if manifest["weight_version"] != version or {r["rank"] for r in manifest["ranks"]} != set(range(world)):
            raise ValueError("complete actual PP2 checkpoint/version coverage is required")
        records = {r["rank"]: r for r in manifest["ranks"]}
        last_stage_ranks = set()
        for rank in range(world):
            record = records[rank]
            # Stage from the actual layer ownership: stage 0 owns original layer 0.
            identity = read(update / f"actor-rank-{rank}.json")
            first_stage = identity["original_layers"][0] == 0
            if not first_stage:
                last_stage_ranks.add(rank)
            file = checkpoint / record["file"]
            if file.name != f"rank-{rank}.pt":
                raise ValueError("checkpoint rank filename differs")
            with file.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != record["sha256"]:
                    raise ValueError("raw recovery checkpoint hash differs")
            payload = torch.load(file, map_location="cpu", weights_only=False, mmap=True)
            if payload["weight_version"] != version or state_digest(payload) != record["state_digest"]:
                raise ValueError("raw saved state differs from rank manifest")
            if lock is not None:
                previous_frozen[rank] = verify_omitted_frozen(
                    root, version, rank, manifest, record, payload, lock, lock_sha256, previous_frozen.get(rank)
                )
            native = read(update / f"actor-rank-{rank}-v{version}.json")
            verify_optimizer_transition(native["optimizer_before"], native["optimizer_after"], version=version)
            if not native["gradients_finite"] or not native["gradients_nonzero"] or not native["changed_parameters"]:
                raise ValueError("no real effective native gradient/parameter change")
            for name, sha in native["parameter_after"].items():
                if digest(payload["models"][0][name]) != sha:
                    raise ValueError("actual saved model differs from native updated parameter: " + name)
            directions = {r["direction"] for r in native["pipeline_transfers"]}
            required = {"forward_send", "backward_recv"} if first_stage else {"forward_recv", "backward_send"}
            if not required.issubset(directions):
                raise ValueError("actual PP forward/backward transfer is missing")
            if version > 1:
                recovered = read(update / f"restore-rank-{rank}.json")
                previous = previous_payloads[rank]
                if recovered["optimizer_state_digest"] != state_digest(previous["optimizer"]) or recovered[
                    "scheduler_state_digest"
                ] != state_digest(previous["scheduler"]):
                    raise ValueError("optimizer/scheduler history was not restored exactly")
                for name, sha in native["parameter_before"].items():
                    if digest(previous["models"][0][name]) != sha:
                        raise ValueError("actor parameters changed/reset between update phases")
            previous_payloads[rank] = payload
        batch = read(root / f"v{version - 1}-generate/generated-batch.json")
        expected = Counter(tuple(c["prompt_ids"] + c["response_ids"]) for c in batch["samples"])
        observed = Counter()
        tokens = 0
        # Only last-stage ranks run the loss; each holds its own DP shard (its input_token_rows),
        # so the union over files covers every training sample exactly once (DP1: one rank).
        paths = sorted(update.glob(f"update-forward-rank*-v{version}-micro*.pt"))
        if not paths:
            raise ValueError("no retained actual update-forward scores")
        writers = {int(p.name.split("-rank")[1].split("-")[0]) for p in paths}
        if writers != last_stage_ranks:
            raise ValueError("update-forward scores must come from exactly every last-stage rank")
        for path in paths:
            raw = torch.load(path, map_location="cpu", weights_only=True)
            if raw["weight_version"] != version - 1:
                raise ValueError("update-forward version differs")
            observed.update(tuple(row) for row in raw["input_token_rows"])
            mask = raw["response_mask"].bool()
            left, right = raw["current"][mask], raw["old"][mask]
            if left.dtype != torch.float32 or right.dtype != torch.float32:
                raise TypeError("update scores must remain original FP32")
            result = compare_fp32_bytes(
                left.contiguous().numpy().tobytes(), right.contiguous().numpy().tobytes(), int(mask.sum())
            )
            if result["status"] != "PASS":
                raise ValueError("native PPO update-forward bit parity failed")
            tokens += result["compared_tokens"]
        if observed != expected or tokens != sum(len(c["response_ids"]) for c in batch["samples"]):
            raise ValueError("update forward dropped/duplicated logical samples or response tokens")
        for name in [f"v{version}-actor-audit", f"v{version}-fixed-actor"]:
            audit = read(root / name / "verification.json")
            if (
                audit["status"] != "PASS"
                or audit["expected_tokens"] != audit["compared_tokens"]
                or audit["compared_tokens"] <= 0
                or audit["mismatch_count"]
            ):
                raise ValueError("post-update independent audit is incomplete, including v3")
        checked.append(dict(update=version, expected_tokens=tokens, compared_tokens=tokens, mismatch_count=0))
    result = dict(
        status="PASS",
        completed_updates=3,
        scope="independent three-update/recovery/PP/bit-evidence replay",
        updates=checked,
    )
    if lock is not None:
        result.update(checkpoint_format=OMIT_FROZEN, model_lock_sha256=lock_sha256)
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--model-lock", type=Path, help="original checkpoint lock, for omit-frozen checkpoints")
    args = ap.parse_args()
    try:
        result = verify(args.root, args.model_lock)
    except Exception as e:
        result = dict(status="FAIL", error=f"{type(e).__name__}: {e}")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
