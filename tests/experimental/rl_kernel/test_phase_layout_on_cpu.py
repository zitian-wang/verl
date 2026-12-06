# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for PP2/DP1 and PP2xDP4xEP4 rank layout checks (synthetic receipts, no GPU)."""

import json
import sys
from types import SimpleNamespace as NS

import pytest

from verl.experimental.rl_kernel import phase_checkpoint as pc

PCI = [f"0000:{i:02x}:00.0" for i in range(8)]


def _actor_files(root, n, dp, ep, *, bad_dp=False):
    for r in range(n):
        ident = dict(
            rank=r,
            original_layers=[0, 1, 2, 3] if r < n // 2 else [4, 5, 6],
            pci_bus_id=PCI[r].upper(),
            dp_rank=r % dp,
            dp_size=dp,
            ep_rank=r % dp if ep > 1 else 0,
            ep_size=ep,
        )
        if bad_dp and r == 5:
            ident["dp_rank"] = 0
        (root / f"actor-rank-{r}.json").write_text(json.dumps(ident))


def _run(tmp_path, layout, **kw):
    acceptance = pytest.importorskip("verl.experimental.rl_kernel.phase_acceptance")
    n, dp, ep = layout
    actor = tmp_path / "actor"
    actor.mkdir()
    _actor_files(actor, n, dp, ep, **kw)
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(dict(id="X", actor=dict(pp=2, tp=1, ep=ep, etp=1, dp=dp, gpus=n), rollout=dict(tp=8)))
    )
    alloc = tmp_path / "alloc.json"
    alloc.write_text(json.dumps([dict(pci_bus_id=p) for p in PCI]))
    args = NS(
        profile=profile,
        allocation=alloc,
        actor=actor,
        rollout=tmp_path / "missing-rollout",
        policy=tmp_path / "missing.pt",
    )
    return acceptance.verify(args)


@pytest.mark.parametrize("layout", [(2, 1, 1), (8, 4, 4)])
def test_actor_layout_passes_up_to_rollout_files(tmp_path, layout):
    # Layout checks pass; failure is the first later step (missing rollout receipts).
    with pytest.raises(FileNotFoundError):
        _run(tmp_path, layout)


def test_actor_dp_identity_mismatch_rejected(tmp_path):
    with pytest.raises(ValueError, match="dp_rank"):
        _run(tmp_path, (8, 4, 4), bad_dp=True)


def _megatron(monkeypatch, pp, dp, ep):
    mpu = NS(
        get_pipeline_model_parallel_rank=lambda: pp,
        get_data_parallel_rank=lambda: dp,
        get_expert_model_parallel_rank=lambda: ep,
    )
    core = NS(parallel_state=mpu)
    monkeypatch.setitem(sys.modules, "megatron", NS(core=core))
    monkeypatch.setitem(sys.modules, "megatron.core", core)
    monkeypatch.setitem(sys.modules, "megatron.core.parallel_state", mpu)


def test_rank_coordinates_recorded_and_compared(monkeypatch):
    model = NS(_rlk_expert_placement=dict(ep_size=4, ep_rank=2, experts={0: (8, 9)}))
    engine = NS(_rlk_models=[model])
    _megatron(monkeypatch, 1, 2, 2)
    coords = pc.rank_coordinates(engine)
    assert coords["pp_rank"] == 1 and coords["dp_rank"] == 2 and coords["ep_rank"] == 2
    assert coords["expert_placement"] == [dict(ep_size=4, ep_rank=2, experts={"0": [8, 9]})]
    assert json.loads(json.dumps(coords)) == coords
    # No placement and no megatron-recorded key: still well formed.
    assert "expert_placement" not in pc.rank_coordinates(NS(_rlk_models=[NS()]))


def _verify_pp2_dp8(tmp_path, ep, ident):
    """Two nodes, PP2 x dense DP8, node k = stage k; ``ident(rank)`` gives the EP/expert-DP fields."""
    acceptance = pytest.importorskip("verl.experimental.rl_kernel.phase_acceptance")
    actor = tmp_path / "actor"
    actor.mkdir(parents=True)
    for r in range(16):
        row = dict(rank=r, original_layers=[0] if r < 8 else [1], hostname="ab"[r // 8], pci_bus_id=PCI[r % 8])
        (actor / f"actor-rank-{r}.json").write_text(json.dumps(dict(row, dp_rank=r % 8, dp_size=8, **ident(r))))
    profile = tmp_path / "profile.json"
    target = dict(pp=2, tp=1, ep=ep, etp=1, dp=8, expert_dp=8 // ep, gpus=16)
    profile.write_text(json.dumps(dict(id="X", actor=target, actor_pp_layers=[[0], [1]], rollout=dict(tp=8))))
    alloc = tmp_path / "alloc.json"
    alloc.write_text(json.dumps([dict(node="ab"[i // 8], pci_bus_id=PCI[i % 8]) for i in range(16)]))
    args = NS(profile=profile, allocation=alloc, actor=actor, rollout=tmp_path / "missing", policy=None)
    return acceptance.verify(args)


def _megatron_ids(ep):
    # Megatron default order tp-cp-ep-dp-pp: EP is the inner axis of dense DP within a stage.
    return lambda r: dict(ep_size=ep, ep_rank=r % 8 % ep, expert_dp_rank=r % 8 // ep, expert_dp_size=8 // ep)


@pytest.mark.parametrize("ep", [4, 8])
def test_pp2_dp8_ep4_and_ep8_layouts_pass_up_to_rollout_files(tmp_path, ep):
    with pytest.raises(FileNotFoundError):
        _verify_pp2_dp8(tmp_path, ep, _megatron_ids(ep))


def test_ep4_expert_dp2_rank_identities_are_checked(tmp_path):
    # The EP8 mapping (EP rank = dense DP rank) is wrong for EP4: dense DP ranks 4-7 have EP ranks 0-3.
    with pytest.raises(ValueError, match="ep_rank"):
        _verify_pp2_dp8(tmp_path / "a", 4, lambda r: dict(ep_size=4, ep_rank=r % 8))
    wrong = _megatron_ids(4)
    with pytest.raises(ValueError, match="expert_dp_rank"):
        _verify_pp2_dp8(tmp_path / "b", 4, lambda r: dict(wrong(r), expert_dp_rank=0))


# Recipes M4-5H: topology-matrix m4-5.json actor.stage_rank_map stages 0 and 1 ([node, GPU] per dense DP rank).
M45H_STAGE_MAP = [
    [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]],
    [[0, 4], [0, 5], [0, 6], [0, 7], [1, 4], [1, 5], [1, 6], [1, 7]],
]


def _verify_split_stages(tmp_path, place, communicators):
    """PP2 x DP8 x EP8 on hosts a, b with the M4-5H stage map; ``place(rank)`` gives (host, GPU)."""
    acceptance = pytest.importorskip("verl.experimental.rl_kernel.phase_acceptance")
    actor = tmp_path / "actor"
    actor.mkdir(parents=True)
    for r in range(16):
        host, gpu = place(r)
        row = dict(rank=r, original_layers=[0] if r < 8 else [1], hostname=host, pci_bus_id=PCI[gpu])
        ids = dict(dp_rank=r % 8, dp_size=8, ep_size=8, ep_rank=r % 8, expert_dp_rank=0, expert_dp_size=1)
        comms = communicators(r)
        if comms is not None:
            ids["communicators"] = comms
        (actor / f"actor-rank-{r}.json").write_text(json.dumps(dict(row, **ids)))
    profile = tmp_path / "profile.json"
    target = dict(pp=2, tp=1, ep=8, etp=1, dp=8, expert_dp=1, gpus=16)
    profile.write_text(
        json.dumps(
            dict(
                id="M4-5H",
                actor=target,
                actor_pp_layers=[[0], [1]],
                actor_stage_rank_map=M45H_STAGE_MAP,
                rollout=dict(tp=8),
            )
        )
    )
    alloc = tmp_path / "alloc.json"
    rows = [dict(node="ab"[i // 8], physical_gpu=i % 8, pci_bus_id=PCI[i % 8]) for i in range(16)]
    alloc.write_text(json.dumps(rows))
    args = NS(profile=profile, allocation=alloc, actor=actor, rollout=tmp_path / "missing", policy=None)
    return acceptance.verify(args)


def _split_place(r):
    node, gpu = M45H_STAGE_MAP[r // 8][r % 8]
    return "ab"[node], gpu


def _expected(r):
    from verl.experimental.rl_kernel.phase_acceptance import expected_communicators

    return expected_communicators(r, 2, 8, 8)


def test_stage_map_placement_passes_up_to_rollout_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        _verify_split_stages(tmp_path, _split_place, _expected)


def test_stage_map_rejects_node_major_placement(tmp_path):
    # A node-local fallback (node k holds stage k) cannot pass M4-5 (full-43l-no-dp README.md line 23).
    with pytest.raises(ValueError, match="placement differs"):
        _verify_split_stages(tmp_path, lambda r: ("ab"[r // 8], r % 8), _expected)


def test_stage_map_requires_recorded_communicators(tmp_path):
    with pytest.raises(ValueError, match="communicator membership differs"):
        _verify_split_stages(tmp_path / "missing", _split_place, lambda r: None)
    wrong = lambda r: dict(_expected(r), moe_dispatcher_ep=[list(range(16))])  # noqa: E731
    with pytest.raises(ValueError, match="communicator membership differs"):
        _verify_split_stages(tmp_path / "wrong", _split_place, wrong)


def test_stage_map_names_allocated_gpus_only():
    from verl.experimental.rl_kernel.phase_acceptance import stage_map_places

    alloc = [dict(node="ab"[i // 8], physical_gpu=i % 8, pci_bus_id=PCI[i % 8]) for i in range(16)]
    assert stage_map_places(M45H_STAGE_MAP, alloc, 2, 8)[:5] == [("a", PCI[g]) for g in range(4)] + [("b", PCI[0])]
    with pytest.raises(ValueError, match="outside the allocation"):
        stage_map_places([[[2, 0]] + M45H_STAGE_MAP[0][1:], M45H_STAGE_MAP[1]], alloc, 2, 8)
    with pytest.raises(ValueError, match="distinct"):
        stage_map_places([M45H_STAGE_MAP[0], M45H_STAGE_MAP[0]], alloc, 2, 8)


@pytest.mark.parametrize("pp,dp,ep", [(2, 1, 1), (2, 4, 4), (2, 8, 8), (2, 8, 4)])
def test_expected_communicators_match_megatron_rank_generator(pp, dp, ep):
    ps = pytest.importorskip("megatron.core.parallel_state")
    from verl.experimental.rl_kernel.phase_acceptance import expected_communicators

    # As megatron/core/parallel_state.py initialize_model_parallel builds them (TP1, CP1, ETP1).
    order = "tp-cp-ep-dp-pp"
    dense = ps.RankGenerator(tp=1, ep=1, dp=dp, pp=pp, cp=1, order=ps._inject_gtp_remat_axis(order, after="cp"))
    expert = ps.RankGenerator(tp=1, ep=ep, dp=dp // ep, pp=pp, cp=1, order=ps._inject_gtp_remat_axis(order, after="ep"))
    groups = dict(
        tp=dense.get_ranks("tp"), pp=dense.get_ranks("pp"), dp=dense.get_ranks("dp"),
        ep=expert.get_ranks("ep"), expert_dp=expert.get_ranks("dp"),
    )  # fmt: skip
    for rank in range(pp * dp):
        expected = expected_communicators(rank, pp, dp, ep)
        for kind, lists in groups.items():
            assert [g for g in lists if rank in g] == [expected[kind]], (rank, kind)
        assert expected["moe_dispatcher_ep"] == [expected["ep"]]
