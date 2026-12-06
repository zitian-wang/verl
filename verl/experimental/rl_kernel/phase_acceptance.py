# SPDX-License-Identifier: Apache-2.0
"""Independent CPU replay of actual phase score files, rank receipts and readbacks.

This accepts fixed-weight scoring only. Three-update/target-load acceptance also
requires the update, recovery and post-v3 evidence; startup never qualifies.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from rl_engine.integrations.common.response_bitwise import compare_fp32_bytes, verify_saved_pair

from verl.experimental.rl_kernel.phase_checkpoint import state_digest


def read(path):
    return json.loads(Path(path).read_text())


def tensor_sha(value):
    return hashlib.sha256(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def stage_map_places(stage_map, alloc, pp, dp):
    """(host, PCI) of global rank s * dp + d from the profile's actor_stage_rank_map[s][d] = [node, GPU].

    The node is an index into the allocation's hosts in row order (the executor's --nodes order), the GPU
    the physical GPU ordinal on that node (recipes topology-matrix m4-5.json actor.stage_rank_map).
    """
    pairs = [tuple(pair) for stage in stage_map for pair in stage]
    if len(stage_map) != pp or any(len(stage) != dp for stage in stage_map) or len(set(pairs)) != len(pairs):
        raise ValueError("actor_stage_rank_map must give PP stages of dense DP distinct [node, GPU] pairs")
    return rank_map_places(pairs, alloc, "actor_stage_rank_map")


def engine_map_places(engine_map, engine, tp, alloc):
    """(host, PCI) of TP rank r of rollout engine `engine` from rollout_engine_rank_map[engine][r] = [node, GPU].

    Same [node, GPU] convention as actor_stage_rank_map (recipes topology-matrix m4-4.json
    rollout.engine_rank_map).
    """
    pairs = [tuple(pair) for pair in engine_map[engine]]
    if len(pairs) != tp or len(set(pairs)) != tp:
        raise ValueError("rollout_engine_rank_map must give each engine TP distinct [node, GPU] pairs")
    return rank_map_places(pairs, alloc, "rollout_engine_rank_map")


def rank_map_places(pairs, alloc, name):
    """(host, PCI) of each [node, GPU] pair: node indexes the allocation's hosts in row order."""
    hosts = list(dict.fromkeys(row["node"] for row in alloc))
    rows = {(hosts.index(row["node"]), row["physical_gpu"]): row for row in alloc}
    if not set(pairs) <= set(rows):
        raise ValueError(name + " names GPUs outside the allocation")
    return [(rows[p]["node"], rows[p]["pci_bus_id"].lower()) for p in pairs]


def expected_communicators(rank, pp, dp, ep):
    """Ordered global ranks of rank's groups under Megatron's default order tp-cp-ep-dp-pp (TP1, CP1).

    Stage s holds ranks [s*dp, (s+1)*dp); within it EP is the inner axis of dense DP, so dense DP rank d
    is in EP group d // ep and expert DP group d % ep. Every MoE token dispatcher uses the EP group.
    """
    stage, d = divmod(rank, dp)
    base = stage * dp
    ep_group = [base + d // ep * ep + i for i in range(ep)]
    return dict(
        tp=[rank],
        pp=[d + k * dp for k in range(pp)],
        dp=list(range(base, base + dp)),
        ep=ep_group,
        expert_dp=[base + d % ep + ep * j for j in range(dp // ep)],
        moe_dispatcher_ep=[ep_group],
    )


def verify(args):
    profile = read(args.profile)
    target = profile["actor"]
    pp, tp_a, ep, etp, dp = (target[k] for k in ("pp", "tp", "ep", "etp", "dp"))
    if pp not in (2, 4) or tp_a != 1 or etp != 1 or ep not in (1, 4, 8) or (ep > 1 and dp % ep):
        raise ValueError("actor topology differs from PP2/PP4, TP1, ETP1, EP1/4/8 with DP a multiple of EP")
    n = target["gpus"]
    if n != pp * dp:
        raise ValueError("actor GPU count differs from PP x DP")
    alloc = read(args.allocation)
    # Allocation rows are in global rank order, node-major. Rows carry the host when the
    # job spans nodes; PCI bus ids repeat across identical nodes, so placement is (host, PCI).
    def place(row):
        return (row.get("node") or row.get("hostname"), row["pci_bus_id"].lower())

    multi_node = any("node" in row for row in alloc)
    expected_place = [place(row) if multi_node else (None, row["pci_bus_id"].lower()) for row in alloc]
    stage_map = profile.get("actor_stage_rank_map")
    expected_actor_place = expected_place[:n] if stage_map is None else stage_map_places(stage_map, alloc, pp, dp)
    actors = [read(args.actor / f"actor-rank-{rank}.json") for rank in range(n)]
    # Megatron default order: PP outermost, so ranks [s*dp, (s+1)*dp) form stage s.
    stage_layers = profile["actor_pp_layers"]
    if len(stage_layers) != pp:
        raise ValueError("profile stage layers do not match PP")
    expected_layers = [stage_layers[rank // dp] for rank in range(n)]
    if [r["rank"] for r in actors] != list(range(n)) or [r["original_layers"] for r in actors] != expected_layers:
        raise ValueError("actual actor PP layer ownership differs from the profile")
    # Megatron default order tp-cp-ep-dp-pp: within a stage, EP is the inner axis of dense DP, so
    # dense DP rank d has EP rank d % EP and expert DP rank d // EP (EP4 x DP8: groups 0-3 and 4-7).
    for rank, r in enumerate(actors):
        d = rank % dp
        expected_ids = dict(
            dp_rank=d,
            dp_size=dp,
            ep_size=ep,
            ep_rank=d % ep,
            expert_dp_rank=d // ep,
            expert_dp_size=dp // ep,
        )
        for key, value in expected_ids.items():
            if key in r and r[key] != value:
                raise ValueError(f"actual actor rank {rank} {key} differs")
        # Receipts written before communicators were recorded lack them; an explicit stage map requires them.
        if "communicators" in r or stage_map is not None:
            if r.get("communicators") != expected_communicators(rank, pp, dp, ep):
                raise ValueError(f"actual actor rank {rank} communicator membership differs")
    def actual(r):
        return (r.get("hostname") if multi_node else None, r["pci_bus_id"].lower())

    if [actual(r) for r in actors] != expected_actor_place:
        raise ValueError("actual actor GPU placement differs")
    placement = [
        dict(
            rank=rank,
            hostname=r.get("hostname"),
            pci_bus_id=r["pci_bus_id"].lower(),
            stage=rank // dp,
            dense_dp_rank=rank % dp,
            communicators=r.get("communicators"),
        )
        for rank, r in enumerate(actors)
    ]
    rollout = read(args.rollout / "rollout-ranks.json")
    tp = profile["rollout"]["tp"]
    if len(rollout) != tp or {r["tensor_parallel_rank"] for r in rollout} != set(range(tp)):
        raise ValueError("actual rollout TP ranks are incomplete or duplicated")
    by_rank = sorted(rollout, key=lambda r: r["tensor_parallel_rank"])
    # Engine e uses allocation rows [e*tp, (e+1)*tp): the rows are node-major and the executor fills each
    # node's rows with its node-local engines (one TP8 engine, or TP4 engines on GPUs 0-3 and 4-7); a
    # rollout_engine_rank_map places an engine across nodes explicitly.
    engine = args.engine_index
    engine_map = profile.get("rollout_engine_rank_map")
    if engine_map is None:
        expected_rollout_place = expected_place[engine * tp : (engine + 1) * tp]
    else:
        expected_rollout_place = engine_map_places(engine_map, engine, tp, alloc)
    if [actual(r) for r in by_rank] != expected_rollout_place:
        raise ValueError("actual rollout placement differs")
    payload = torch.load(args.policy, map_location="cpu", weights_only=True)
    model = read(args.model_lock)
    eligible = {k: v for k, v in model["tensors"].items() if v["dtype"] in ("BF16", "F32", "I64")}
    if set(payload["weights"]) != set(payload["manifest"]) or set(payload["weights"]) != set(eligible):
        raise ValueError("policy does not cover every original nonquantized parameter/routing tensor")
    for name, value in payload["weights"].items():
        declared = payload["manifest"][name]
        if (
            list(value.shape) != declared["shape"]
            or str(value.dtype) != declared["dtype"]
            or tensor_sha(value) != declared["sha256"]
        ):
            raise ValueError("policy payload differs from its original-tensor manifest: " + name)
        original_dtype = {"BF16": torch.bfloat16, "F32": torch.float32, "I64": torch.int64}[eligible[name]["dtype"]]
        if value.dtype != original_dtype or list(value.shape) != eligible[name]["shape"]:
            raise ValueError("policy changed original tensor shape or dtype: " + name)
        if payload["weight_version"] == 0 and tensor_sha(value) != eligible[name]["sha256"]:
            raise ValueError("initial policy differs from original frozen snapshot: " + name)
    readbacks = read(args.rollout / "policy-raw-readback.json")
    if len(readbacks) != tp or {r["tensor_parallel_rank"] for r in readbacks} != set(range(tp)):
        raise ValueError("raw parameter readback misses TP ranks")
    partitions = {name: [] for name in payload["weights"]}
    for receipt in readbacks:
        rank = receipt["tensor_parallel_rank"]
        if receipt["weight_version"] != payload["weight_version"] or receipt["original_layer_ids"] != profile["original_layers"]:
            raise ValueError("stale weight version or incomplete rollout layers")
        expected_name = f"pp0-tp{rank}.pt"
        if Path(receipt["raw_readback_file"]).name != expected_name:
            raise ValueError("raw readback filename does not match rank")
        path = args.rollout / "readback" / expected_name
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != receipt["raw_readback_sha256"]:
                raise ValueError("raw readback file hash differs")
        actual = torch.load(path, map_location="cpu", weights_only=True)
        if actual["weight_version"] != payload["weight_version"] or set(actual["tensors"]) != set(payload["weights"]):
            raise ValueError("raw readback tensor-name/version coverage differs")
        for name, tensor in actual["tensors"].items():
            expected = payload["weights"][name]
            ack = receipt["verified_original_tensors"][name]
            part = ack.get("tp_partition")
            if part is not None:
                if name not in ("embed.weight", "head.weight") and not name.endswith(".attn.attn_sink"):
                    raise ValueError("unqualified tensor partition in independent readback")
                if part["axis"] != 0 or part["logical_shape"] != list(expected.shape):
                    raise ValueError("raw readback partition geometry differs")
                a, b = part["start"], part["stop"]
                if not 0 <= a <= b <= expected.shape[0]:
                    raise ValueError("readback partition is out of range")
                expected = expected.narrow(0, a, b - a)
                partitions[name].append((a, b))
            else:
                partitions[name].append(None)
            if (
                tensor.dtype != expected.dtype
                or tensor.shape != expected.shape
                or not torch.equal(tensor.reshape(-1).view(torch.uint8), expected.reshape(-1).view(torch.uint8))
            ):
                raise ValueError("actual rollout tensor bits differ from actor: " + name)
            if tensor_sha(tensor) != ack["sha256"]:
                raise ValueError("acknowledged tensor hash differs from independent raw bytes")
    for name, ranges in partitions.items():
        if all(r is None for r in ranges):
            continue
        if any(r is None for r in ranges):
            raise ValueError("mixed replicated and sharded tensor ownership")
        ranges.sort()
        if (
            ranges[0][0] != 0
            or ranges[-1][1] != payload["weights"][name].shape[0]
            or any(a[1] != b[0] for a, b in zip(ranges[:-1], ranges[1:], strict=True))
        ):
            raise ValueError("missing or overlapping logical tensor partition")
    for path in (args.actor / "scores.json", args.rollout / "scores.json"):
        if read(path)["producer"].get("weight_version") != payload["weight_version"]:
            raise ValueError("score producer used a different weight version")
    scores = verify_saved_pair(
        args.suite, args.actor / "scores.json", args.rollout / "scores.json", args.snapshot_sha256
    )
    if scores["status"] != "PASS":
        return dict(scores, status="FAIL", rank_and_weight_readback="PASS", actual_actor_placement=placement)
    # Negative control derives from actual model scores and never replaces them.
    manifest = read(args.actor / "scores.json")
    raw = (args.actor / manifest["rows"][0]["file"]).read_bytes()
    perturbed = bytearray(raw)
    perturbed[0] ^= 1
    negative = compare_fp32_bytes(raw, perturbed, len(raw) // 4)
    if negative["status"] != "FAIL" or negative["mismatch_count"] != 1:
        raise RuntimeError("actual-score one-bit negative control failed to detect perturbation")
    (args.output.parent / "negative-control.f32").write_bytes(perturbed)
    return dict(
        scores,
        scope="fixed-weight scoring only; not GRPO or target-load acceptance",
        rank_and_weight_readback="PASS",
        actual_actor_ranks=n,
        actual_actor_placement=placement,
        actual_rollout_ranks=tp,
        actual_rollout_placement=[
            dict(
                tensor_parallel_rank=r["tensor_parallel_rank"],
                hostname=r.get("hostname"),
                pci_bus_id=r["pci_bus_id"].lower(),
            )
            for r in by_rank
        ],
        rollout_engine_index=args.engine_index,
        negative_control=negative,
        policy_state_digest=state_digest(payload["weights"]),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ["profile", "allocation", "actor", "rollout", "policy", "model-lock", "suite", "output"]:
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--snapshot-sha256", required=True)
    ap.add_argument("--engine-index", type=int, default=0, help="rollout instance whose evidence --rollout holds")
    args = ap.parse_args()
    try:
        result = verify(args)
    except Exception as e:
        result = dict(status="FAIL", error=f"{type(e).__name__}: {e}")
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    raise SystemExit(0 if result["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
