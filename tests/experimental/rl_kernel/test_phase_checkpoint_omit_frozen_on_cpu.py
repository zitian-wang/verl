# SPDX-License-Identifier: Apache-2.0
"""CPU contracts of phase checkpoints that leave the frozen original tensors out; no DSV4 GPU run."""

import hashlib
import json
from types import SimpleNamespace as NS

import pytest
import torch

from verl.experimental.rl_kernel import phase_checkpoint as pc

pytest.importorskip("rl_engine.integrations.engines.train.megatron.checkpoint_state")

ORIGINAL = {
    "layers.0.ffn.experts.0.w1.weight": torch.arange(16, dtype=torch.uint8),
    "layers.0.ffn.experts.0.w1.scale": torch.full((2,), 127, dtype=torch.uint8),
    "layers.0.attn_norm.weight": torch.ones(3, dtype=torch.bfloat16),
}


def sha(tensor):
    return hashlib.sha256(tensor.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes()).hexdigest()


def lock_of(tensors):
    return {"tensors": {name: dict(sha256=sha(t)) for name, t in tensors.items()}}


class Frozen(torch.nn.Module):
    frozen_original_buffers = ("codes", "scales")

    def __init__(self, source):
        super().__init__()
        self.register_buffer("codes", source["layers.0.ffn.experts.0.w1.weight"].clone())
        self.register_buffer("scales", source["layers.0.ffn.experts.0.w1.scale"].clone())


def engine(source=ORIGINAL):
    """Built the way the native loader builds the actor: frozen buffers and initial trainables from `source`."""
    model = torch.nn.Module()
    model.experts = Frozen(source)
    model.linear = torch.nn.Linear(3, 2, dtype=torch.float32)
    model.register_buffer("expert_bias", torch.zeros(2))
    model._rlk_source_sha256 = {name: sha(t) for name, t in source.items()}
    optimizer = torch.optim.Adam(model.linear.parameters(), lr=0.01)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.9)
    return NS(
        _rlk_models=[model],
        optimizer=optimizer,
        lr_scheduler=scheduler,
        rlk_weight_version=0,
        _rlk_previous_optimizer=None,
    )


def step(obj):
    obj.optimizer.zero_grad()
    obj._rlk_models[0].linear(torch.tensor([[1.0, 2.0, 3.0]])).square().sum().backward()
    obj.optimizer.step()
    obj.lr_scheduler.step()
    obj._rlk_models[0].expert_bias.add_(0.5)  # a mutable non-frozen buffer stays saved
    obj.rlk_weight_version += 1


PROVENANCE = dict(model="CPU-test-only", topology="same-rank-layout", source="test")
FROZEN = ["experts.codes", "experts.scales"]


def test_default_capture_still_saves_every_state_entry():
    payload = pc.capture(engine(), PROVENANCE, capture_cuda=False)
    assert payload["schema_version"] == 1 and "frozen" not in payload and "checkpoint_format" not in payload
    assert set(FROZEN) < set(payload["models"][0])


def test_three_updates_restore_exactly_without_saving_frozen_tensors():
    torch.manual_seed(8)
    uninterrupted, resumed = engine(), engine()
    resumed._rlk_models[0].load_state_dict(uninterrupted._rlk_models[0].state_dict())
    lock = lock_of(ORIGINAL)
    for version in range(1, 4):
        step(uninterrupted)
        step(resumed)
        payload = pc.capture(resumed, PROVENANCE, capture_cuda=False, omit_frozen=True)
        assert payload["schema_version"] == 2 and payload["checkpoint_format"] == pc.OMIT_FROZEN
        assert not set(FROZEN) & set(payload["models"][0])
        assert payload["frozen"][0]["names"] == FROZEN
        assert payload["frozen"][0]["bytes"] == 18
        fresh = engine()
        fresh.rlk_weight_version = version
        receipt = pc.restore(fresh, payload, PROVENANCE, restore_cuda=False, model_lock=lock)
        assert receipt["frozen"] == [pc.frozen_summary(payload["frozen"][0])]
        for name in ("model", "optimizer", "lr_scheduler"):
            left = uninterrupted._rlk_models[0] if name == "model" else getattr(uninterrupted, name)
            right = fresh._rlk_models[0] if name == "model" else getattr(fresh, name)
            assert pc.state_digest(left.state_dict()) == pc.state_digest(right.state_dict())
        resumed = fresh


def saved():
    original = engine()
    step(original)
    return pc.capture(original, PROVENANCE, capture_cuda=False, omit_frozen=True)


def fresh_at(version, source=ORIGINAL):
    obj = engine(source)
    obj.rlk_weight_version = version
    return obj


def test_rebuilt_frozen_bytes_must_equal_the_saved_process():
    payload = saved()
    # A process whose frozen buffers differ while it reports the original sources (e.g. a packing change).
    fresh = fresh_at(1)
    fresh._rlk_models[0].experts.codes[0] = 255
    with pytest.raises(RuntimeError, match="frozen original tensors"):
        pc.restore(fresh, payload, PROVENANCE, restore_cuda=False, model_lock=lock_of(ORIGINAL))


def test_original_tensors_must_match_the_lock_and_the_saving_process():
    payload = saved()
    changed = dict(ORIGINAL, **{"layers.0.ffn.experts.0.w1.weight": torch.zeros(16, dtype=torch.uint8)})
    with pytest.raises(ValueError, match="checkpoint lock"):
        pc.restore(fresh_at(1, changed), payload, PROVENANCE, restore_cuda=False, model_lock=lock_of(ORIGINAL))
    # Both the lock and the source changed together: the saving process read other bytes.
    with pytest.raises(ValueError, match="saving process"):
        pc.restore(fresh_at(1, changed), payload, PROVENANCE, restore_cuda=False, model_lock=lock_of(changed))
    unrecorded = fresh_at(1)
    del unrecorded._rlk_models[0]._rlk_source_sha256
    with pytest.raises(ValueError, match="no original tensor sha256"):
        pc.restore(unrecorded, payload, PROVENANCE, restore_cuda=False, model_lock=lock_of(ORIGINAL))


def test_format_and_lock_option_must_agree():
    payload = saved()
    with pytest.raises(ValueError, match="provenance"):
        pc.restore(fresh_at(1), payload, PROVENANCE, restore_cuda=False)
    original = engine()
    step(original)
    full = pc.capture(original, PROVENANCE, capture_cuda=False)
    with pytest.raises(ValueError, match="provenance"):
        pc.restore(fresh_at(1), full, PROVENANCE, restore_cuda=False, model_lock=lock_of(ORIGINAL))


def test_saved_state_must_cover_exactly_the_non_frozen_state():
    payload = saved()
    del payload["models"][0]["expert_bias"]
    with pytest.raises(ValueError, match="non-frozen"):
        pc.restore(fresh_at(1), payload, PROVENANCE, restore_cuda=False, model_lock=lock_of(ORIGINAL))


@pytest.fixture
def one_rank(monkeypatch):
    import torch.distributed as dist

    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    monkeypatch.setattr(dist, "get_world_size", lambda: 1)
    monkeypatch.setattr(dist, "barrier", lambda: None)
    monkeypatch.setattr(dist, "all_gather_object", lambda out, obj: out.__setitem__(0, obj))
    monkeypatch.setattr(pc, "rank_coordinates", lambda e: dict(pp_rank=0, dp_rank=0, ep_rank=0))
    # No GPU: save_rank/load_rank save and restore a placeholder GPU RNG state.
    monkeypatch.setattr(torch.cuda, "get_rng_state", lambda: torch.zeros(4, dtype=torch.uint8))
    monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state: None)


def write_lock(path, tensors=ORIGINAL):
    path.write_text(json.dumps(lock_of(tensors)))
    return path


def test_save_and_load_rank_round_trip_with_a_lock(tmp_path, one_rank):
    lock = write_lock(tmp_path / "checkpoint.lock.json")
    original = engine()
    step(original)
    record = pc.save_rank(original, tmp_path / "full", PROVENANCE)
    slim = pc.save_rank(original, tmp_path / "slim", PROVENANCE, model_lock=lock)
    assert "frozen" not in record and slim["frozen"][0]["tensors"] == 2
    manifest = json.loads((tmp_path / "slim/manifest.json").read_text())
    assert manifest["checkpoint_format"] == pc.OMIT_FROZEN
    assert manifest["model_lock_sha256"] == pc.file_sha256(lock)
    assert "checkpoint_format" not in json.loads((tmp_path / "full/manifest.json").read_text())
    receipt = pc.load_rank(fresh_at(1), tmp_path / "slim", PROVENANCE, model_lock=lock)
    assert receipt["frozen"] == slim["frozen"] and receipt["model_lock_sha256"] == manifest["model_lock_sha256"]
    assert "frozen" not in pc.load_rank(fresh_at(1), tmp_path / "full", PROVENANCE)
    with pytest.raises(ValueError, match="model-lock option"):
        pc.load_rank(fresh_at(1), tmp_path / "slim", PROVENANCE)
    with pytest.raises(ValueError, match="model-lock option"):
        pc.load_rank(fresh_at(1), tmp_path / "full", PROVENANCE, model_lock=lock)
    other = write_lock(tmp_path / "other.lock.json", dict(ORIGINAL, extra=torch.ones(1)))
    with pytest.raises(ValueError, match="checkpoint lock differs"):
        pc.load_rank(fresh_at(1), tmp_path / "slim", PROVENANCE, model_lock=other)


def test_save_refuses_sources_that_differ_from_the_lock(tmp_path, one_rank):
    changed = dict(ORIGINAL, **{"layers.0.attn_norm.weight": torch.zeros(3)})
    lock = write_lock(tmp_path / "checkpoint.lock.json", changed)
    original = engine()
    step(original)
    with pytest.raises(ValueError, match="checkpoint lock"):
        pc.save_rank(original, tmp_path / "slim", PROVENANCE, model_lock=lock)


def updates_with_restores(root, lock):
    """checkpoint-v1..v3 of one rank, each restored by the next update and both post-update audits."""
    obj = engine()
    for version in range(1, 4):
        step(obj)
        pc.save_rank(obj, root / f"checkpoint-v{version}", PROVENANCE, model_lock=lock)
        audits = [f"v{version}-actor-audit", f"v{version}-fixed-actor"]
        for name in ([f"update-{version + 1}"] if version < 3 else []) + audits:
            receipt = pc.load_rank(fresh_at(version), root / f"checkpoint-v{version}", PROVENANCE, model_lock=lock)
            (root / name).mkdir(exist_ok=True)
            (root / name / "restore-rank-0.json").write_text(json.dumps(receipt))
        restored = fresh_at(version)
        pc.load_rank(restored, root / f"checkpoint-v{version}", PROVENANCE, model_lock=lock)
        obj = restored


def accept_all(root, lock):
    acceptance = pytest.importorskip("verl.experimental.rl_kernel.phase_update_acceptance")
    lock_json, lock_sha = json.loads(lock.read_text()), pc.file_sha256(lock)
    previous = None
    for version in range(1, 4):
        checkpoint = root / f"checkpoint-v{version}"
        manifest = json.loads((checkpoint / "manifest.json").read_text())
        record = manifest["ranks"][0]
        payload = torch.load(checkpoint / "rank-0.pt", map_location="cpu", weights_only=False, mmap=True)
        previous = acceptance.verify_omitted_frozen(
            root, version, 0, manifest, record, payload, lock_json, lock_sha, previous
        )
    return acceptance


def test_update_acceptance_checks_frozen_evidence_of_every_checkpoint_and_restore(tmp_path, one_rank):
    lock = write_lock(tmp_path / "checkpoint.lock.json")
    updates_with_restores(tmp_path, lock)
    acceptance = accept_all(tmp_path, lock)
    manifest = json.loads((tmp_path / "checkpoint-v2/manifest.json").read_text())
    payload = torch.load(tmp_path / "checkpoint-v2/rank-0.pt", map_location="cpu", weights_only=False)
    lock_json, lock_sha = json.loads(lock.read_text()), pc.file_sha256(lock)
    v1 = [pc.frozen_summary(f) for f in torch.load(tmp_path / "checkpoint-v1/rank-0.pt", weights_only=False)["frozen"]]

    def check(manifest=manifest, payload=payload, lock_json=lock_json, lock_sha=lock_sha, previous=v1):
        return acceptance.verify_omitted_frozen(
            tmp_path, 2, 0, manifest, manifest["ranks"][0], payload, lock_json, lock_sha, previous
        )

    assert check() == v1
    with pytest.raises(ValueError, match="another checkpoint lock"):
        check(lock_sha="0" * 64)
    with pytest.raises(ValueError, match="differ from the checkpoint lock"):
        check(lock_json=lock_of(dict(ORIGINAL, **{"layers.0.attn_norm.weight": torch.zeros(3)})))
    with pytest.raises(ValueError, match="changed between updates"):
        check(previous=[dict(v1[0], state_digest="0" * 64)])
    tampered = json.loads(json.dumps(manifest))
    tampered["ranks"][0]["frozen"][0]["state_digest"] = "0" * 64
    with pytest.raises(ValueError, match="manifest frozen record"):
        check(manifest=tampered)
    overlapping = dict(payload, models=[dict(payload["models"][0], **{FROZEN[0]: torch.zeros(1)})])
    with pytest.raises(ValueError, match="also saved"):
        check(payload=overlapping)
    receipt_path = tmp_path / "v2-fixed-actor/restore-rank-0.json"
    receipt = json.loads(receipt_path.read_text())
    receipt["frozen"][0]["state_digest"] = "0" * 64
    receipt_path.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match="v2-fixed-actor did not restore"):
        check()
    receipt_path.unlink()
    with pytest.raises(FileNotFoundError):
        check()


@pytest.mark.parametrize(
    "profile, lock, expected",
    [
        ({}, None, None),
        ({"actor_checkpoint_omit_frozen": False}, None, None),
        ({"actor_checkpoint_omit_frozen": True}, "lock.json", "lock.json"),
        ({"actor_checkpoint_omit_frozen": True}, None, "requires --model-lock"),
        ({"actor_checkpoint_omit_frozen": 1}, "lock.json", "must be a boolean"),
    ],
)
def test_runtime_option_selects_the_lock(tmp_path, profile, lock, expected):
    from pathlib import Path

    runtime = pytest.importorskip("verl.experimental.rl_kernel.phase_runtime")
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    args = NS(profile=tmp_path / "profile.json", model_lock=None if lock is None else Path(lock))
    if expected is None or expected == lock:
        assert runtime.checkpoint_model_lock(args) == (None if expected is None else Path(lock))
    else:
        with pytest.raises(ValueError, match=expected):
            runtime.checkpoint_model_lock(args)
