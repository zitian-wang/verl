# SPDX-License-Identifier: Apache-2.0
"""Complete rank-local phase recovery for the same actor topology.

The original frozen quantized buffers, optimizer masters/moments, scheduler,
weight version and RNG are retained. Saved with the original checkpoint lock
(OMIT_FROZEN), the frozen quantized buffers are left out: the restoring process
loads them from the original checkpoint, every original tensor it reads must
match the lock's sha256, and their bytes must match the saving process's digest.
This is process recovery, not an HF export
or cross-topology optimizer conversion. Success still requires real GPU tests.
"""

import copy
import hashlib
import io
import json
import os
import random
import struct
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        result = copy.copy(value)
        for key, item in value.items():
            result[key] = cpu_copy(item)
        return result
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return copy.deepcopy(value)


def state_digest(value):
    h = hashlib.sha256()

    def visit(item):
        if isinstance(item, torch.Tensor):
            data = item.detach().cpu().contiguous()
            h.update(b"tensor" + str(data.dtype).encode() + repr(tuple(data.shape)).encode())
            h.update(data.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(item, dict):
            h.update(b"dict")
            for key in sorted(item, key=lambda k: (type(k).__name__, repr(k))):
                visit(key)
                visit(item[key])
        elif isinstance(item, (tuple, list)):
            h.update(type(item).__name__.encode() + str(len(item)).encode())
            for child in item:
                visit(child)
        elif isinstance(item, np.ndarray):
            h.update(b"ndarray" + str(item.dtype).encode() + repr(item.shape).encode() + item.tobytes())
        elif isinstance(item, io.BytesIO):
            h.update(b"bytesio" + item.getvalue())
        elif item is None or isinstance(item, (str, int, float, bool, bytes)):
            raw = item if isinstance(item, bytes) else repr(item).encode()
            h.update(type(item).__name__.encode() + struct.pack("<Q", len(raw)) + raw)
        else:
            raise TypeError(f"unsupported recovery state type: {type(item)}")

    visit(value)
    return h.hexdigest()


def section_digests(payload):
    """Digests of the training state alone, comparable across processes and groups.

    ``state_digest(payload)`` also covers provenance and optimizer evidence (pid,
    object ids, data pointers), so it identifies a file, not a trajectory.
    """
    return dict(
        model_state_digest=state_digest(payload["models"]),
        optimizer_state_digest=state_digest(payload["optimizer"]),
        scheduler_state_digest=state_digest(payload["scheduler"]),
        rng_state_digest=state_digest(payload["rng"]),
    )


# Checkpoint format that leaves the frozen original quantized buffers out (schema_version 2).
# Without it (schema_version 1) every state-dict entry is saved.
OMIT_FROZEN = "omit_frozen_original"


def file_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_sources(source_sha256, lock):
    """Every original tensor a process read has the sha256 the checkpoint lock records for it."""
    if not source_sha256:
        raise ValueError("no original tensor sha256 was recorded while loading the actor")
    tensors = lock["tensors"]
    differing = sorted(k for k, sha in source_sha256.items() if k not in tensors or tensors[k]["sha256"] != sha)
    if differing:
        raise ValueError(f"original tensors differ from the checkpoint lock: {differing[:5]}")


def frozen_names(model):
    from rl_engine.integrations.engines.train.megatron.checkpoint_state import frozen_original_state_names

    return frozen_original_state_names(model)


def frozen_summary(frozen):
    """What a manifest record and a restore receipt state about one model chunk's frozen tensors."""
    return dict(
        tensors=len(frozen["names"]),
        bytes=frozen["bytes"],
        state_digest=frozen["state_digest"],
        names_digest=state_digest(frozen["names"]),
        source_tensors=len(frozen["source_sha256"]),
        source_sha256_digest=state_digest(frozen["source_sha256"]),
    )


def _frozen_state(model, names):
    state = model.state_dict()
    omitted = {name: state.pop(name) for name in names}
    return state, dict(
        names=names,
        bytes=sum(t.numel() * t.element_size() for t in omitted.values()),
        state_digest=state_digest(omitted),
        source_sha256=dict(sorted(model._rlk_source_sha256.items())),
    )


def capture(engine, provenance, *, capture_cuda=True, omit_frozen=False):
    """Complete recovery state. ``omit_frozen``: leave the frozen original buffers out and keep,
    per model chunk, their names, their digest and the sha256 of every original tensor read."""
    if engine.optimizer is None or engine.lr_scheduler is None:
        raise ValueError("phase recovery requires initialized optimizer and scheduler")
    if omit_frozen:
        models, frozen = zip(*(_frozen_state(m, frozen_names(m)) for m in engine._rlk_models), strict=True)
        models, frozen = list(models), list(frozen)
    else:
        models = [m.state_dict() for m in engine._rlk_models]
    payload = dict(
        schema_version=1,
        provenance=provenance,
        weight_version=engine.rlk_weight_version,
        models=models,
        optimizer=engine.optimizer.state_dict(),
        scheduler=engine.lr_scheduler.state_dict(),
        optimizer_evidence=getattr(engine, "_rlk_previous_optimizer", None),
        rng=dict(
            python=random.getstate(),
            numpy=np.random.get_state(),
            torch=torch.get_rng_state(),
            cuda=torch.cuda.get_rng_state() if capture_cuda else None,
        ),
    )
    if omit_frozen:
        payload.update(schema_version=2, checkpoint_format=OMIT_FROZEN, frozen=frozen)
    return cpu_copy(payload)


def _restore_omit_frozen(model, state, frozen, lock):
    """Load the saved state; the frozen buffers stay as this process loaded them from the original
    checkpoint, and must equal the saving process's bytes and the lock's tensors."""
    names = frozen_names(model)
    if names != frozen["names"]:
        raise ValueError("frozen original tensor names differ from the saved process")
    sources = getattr(model, "_rlk_source_sha256", None)
    verify_sources(sources, lock)
    if sources != frozen["source_sha256"]:
        raise ValueError("this process read other original tensors or bytes than the saving process")
    result = model.load_state_dict(state, strict=False, assign=False)
    if sorted(result.missing_keys) != names or result.unexpected_keys:
        raise ValueError("saved state does not cover exactly the non-frozen actor state")
    restored, rebuilt = _frozen_state(model, names)
    if state_digest(restored) != state_digest(state):
        raise RuntimeError("actor model/buffer bytes changed during restore")
    if rebuilt["state_digest"] != frozen["state_digest"]:
        raise RuntimeError("frozen original tensors loaded from the locked checkpoint differ from the saved process")
    return frozen_summary(rebuilt)


def restore(engine, payload, expected_provenance, *, restore_cuda=True, model_lock=None):
    """``model_lock``: the parsed checkpoint lock; required for, and only for, an OMIT_FROZEN payload."""
    schema = 1 if model_lock is None else 2
    if payload["schema_version"] != schema or payload["provenance"] != expected_provenance:
        raise ValueError("phase checkpoint source/model/topology provenance differs")
    if model_lock is not None and payload["checkpoint_format"] != OMIT_FROZEN:
        raise ValueError("phase checkpoint format differs")
    if engine.rlk_weight_version != payload["weight_version"]:
        raise ValueError("initialize the new actor at the saved weight version before binding operators")
    if len(engine._rlk_models) != len(payload["models"]):
        raise ValueError("model chunk count changed across phases")
    frozen = []
    for index, (model, state) in enumerate(zip(engine._rlk_models, payload["models"], strict=True)):
        if model_lock is not None:
            frozen.append(_restore_omit_frozen(model, state, payload["frozen"][index], model_lock))
            continue
        model.load_state_dict(state, strict=True, assign=False)
        if state_digest(model.state_dict()) != state_digest(state):
            raise RuntimeError("actor model/buffer bytes changed during restore")
    engine.optimizer.load_state_dict(payload["optimizer"])
    engine.lr_scheduler.load_state_dict(payload["scheduler"])
    if state_digest(engine.optimizer.state_dict()) != state_digest(payload["optimizer"]):
        raise RuntimeError("optimizer masters/moments/scalars changed during restore")
    if state_digest(engine.lr_scheduler.state_dict()) != state_digest(payload["scheduler"]):
        raise RuntimeError("scheduler state changed during restore")
    previous_evidence = payload["optimizer_evidence"]
    engine._rlk_previous_optimizer = None
    if previous_evidence is not None:
        from examples.operators.dsv4_4l.optimizer_evidence import optimizer_snapshot

        # The old process identity and data pointers cannot survive reconstruction.
        # Value equality above proves recovery; subsequent in-process checks start
        # from the new native optimizer identity and retain a separate old receipt.
        engine._rlk_previous_optimizer = optimizer_snapshot(engine)
    random.setstate(payload["rng"]["python"])
    np.random.set_state(payload["rng"]["numpy"])
    torch.set_rng_state(payload["rng"]["torch"])
    if restore_cuda:
        if payload["rng"]["cuda"] is None:
            raise ValueError("GPU phase recovery requires actual saved GPU RNG state")
        torch.cuda.set_rng_state(payload["rng"]["cuda"])
    receipt = dict(
        weight_version=engine.rlk_weight_version,
        lifecycle="process rebuilt; original optimizer values verified, identity rebound explicitly",
        previous_process=(previous_evidence or {}).get("pid"),
        current_process=os.getpid(),
        optimizer_state_digest=state_digest(payload["optimizer"]),
        scheduler_state_digest=state_digest(payload["scheduler"]),
        model_state_digest=state_digest(payload["models"]),
    )
    if model_lock is not None:
        receipt.update(checkpoint_format=OMIT_FROZEN, frozen=frozen)
    return receipt


def _listify(value):
    if isinstance(value, dict):
        return {str(k): _listify(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_listify(v) for v in value]
    return value


def rank_coordinates(engine):
    """This process's parallel coordinates (and expert placement, if recorded) as JSON-able values."""
    from megatron.core import parallel_state as mpu

    coords = dict(
        pp_rank=mpu.get_pipeline_model_parallel_rank(),
        dp_rank=mpu.get_data_parallel_rank(),
        ep_rank=mpu.get_expert_model_parallel_rank(),
    )
    for model in engine._rlk_models:
        placement = getattr(model, "_rlk_expert_placement", None)
        if placement is not None:
            coords.setdefault("expert_placement", []).append(_listify(placement))
    return coords


def save_rank(engine, directory, provenance, *, model_lock=None):
    """``model_lock``: path of the original checkpoint lock. Given, the frozen original buffers are
    left out (OMIT_FROZEN) and every original tensor this process read must match the lock."""
    import torch.distributed as dist

    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    rank, world = dist.get_rank(), dist.get_world_size()
    path = root / f"rank-{rank}.pt"
    if path.exists() or (root / "manifest.json").exists():
        raise FileExistsError("never overwrite an earlier phase checkpoint")
    omit = model_lock is not None
    if omit:
        lock = json.loads(Path(model_lock).read_text())
        for model in engine._rlk_models:
            verify_sources(getattr(model, "_rlk_source_sha256", None), lock)
    payload = capture(engine, provenance, omit_frozen=omit)
    tmp = root / f".rank-{rank}-{uuid4().hex}.pending"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    record = dict(
        rank=rank,
        file=path.name,
        sha256=digest,
        bytes=path.stat().st_size,
        state_digest=state_digest(payload),
        **section_digests(payload),
        weight_version=engine.rlk_weight_version,
        **rank_coordinates(engine),
    )
    if omit:
        record.update(frozen=[frozen_summary(f) for f in payload["frozen"]])
    records = [None] * world
    dist.all_gather_object(records, record)
    if rank == 0:
        if {r["rank"] for r in records} != set(range(world)):
            raise RuntimeError("phase checkpoint rank coverage differs")
        manifest = dict(
            schema_version=1,
            world_size=world,
            provenance=provenance,
            weight_version=engine.rlk_weight_version,
            ranks=records,
        )
        if omit:
            manifest.update(schema_version=2, checkpoint_format=OMIT_FROZEN, model_lock_sha256=file_sha256(model_lock))
        pending = root / "manifest.pending"
        pending.write_text(json.dumps(manifest, indent=2) + "\n")
        os.replace(pending, root / "manifest.json")
    dist.barrier()
    return record


def load_rank(engine, directory, expected_provenance, *, model_lock=None):
    """``model_lock``: required for, and only for, a checkpoint saved with it (OMIT_FROZEN)."""
    import torch.distributed as dist

    root = Path(directory)
    manifest = json.loads((root / "manifest.json").read_text())
    world, rank = dist.get_world_size(), dist.get_rank()
    if manifest["world_size"] != world or manifest["provenance"] != expected_provenance:
        raise ValueError("phase recovery topology or provenance changed")
    lock = None
    if manifest.get("checkpoint_format") != (None if model_lock is None else OMIT_FROZEN):
        raise ValueError("phase checkpoint format differs from this actor's model-lock option")
    if model_lock is not None:
        if file_sha256(model_lock) != manifest["model_lock_sha256"]:
            raise ValueError("checkpoint lock differs from the one the checkpoint was saved against")
        lock = json.loads(Path(model_lock).read_text())
    records = manifest["ranks"]
    if len(records) != world or {r["rank"] for r in records} != set(range(world)):
        raise ValueError("phase checkpoint missing or duplicate ranks")
    rec = next(r for r in records if r["rank"] == rank)
    # Older manifests without coordinates stay loadable.
    current = rank_coordinates(engine)
    for key in ("pp_rank", "dp_rank", "ep_rank", "expert_placement"):
        if key in rec and rec[key] != current.get(key):
            raise ValueError(f"rank checkpoint {key} differs from this process")
    path = root / rec["file"]
    if path.name != f"rank-{rank}.pt" or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("rank checkpoint file ownership differs")
    with path.open("rb") as f:
        if path.stat().st_size != rec["bytes"] or hashlib.file_digest(f, "sha256").hexdigest() != rec["sha256"]:
            raise ValueError("rank checkpoint file hash differs")
    # Only trusted files produced by save_rank in this local experiment are accepted.
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if state_digest(payload) != rec["state_digest"] or payload["weight_version"] != manifest["weight_version"]:
        raise ValueError("rank payload version/state differs from committed manifest")
    result = restore(engine, payload, expected_provenance, model_lock=lock)
    if lock is not None:
        if result["frozen"] != rec["frozen"]:
            raise RuntimeError("restored frozen original tensors differ from the committed manifest")
        result.update(model_lock_sha256=manifest["model_lock_sha256"])
    dist.barrier()
    return result
