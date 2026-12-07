# SPDX-License-Identifier: Apache-2.0
"""Rollout engines split across nodes (recipes M4-4): placement check and per-engine node layout."""

import json
from types import SimpleNamespace as NS

import pytest

PCI = [f"0000:{i:02x}:00.0" for i in range(8)]

# Recipes M4-4H: topology-matrix m4-4.json rollout.engine_rank_map engines 0 and 1 ([node, GPU] per TP rank).
M44H_ENGINE_MAP = [
    [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3]],
    [[0, 4], [0, 5], [0, 6], [0, 7], [1, 4], [1, 5], [1, 6], [1, 7]],
]


def _verify_split_engine(tmp_path, engine, place):
    """M4H actor (node k holds stage k) on hosts a, b; rollout engine `engine` at ``place(tp_rank)`` = (host, GPU)."""
    acceptance = pytest.importorskip("verl.experimental.rl_kernel.phase_acceptance")
    actor = tmp_path / "actor"
    actor.mkdir(parents=True)
    for r in range(16):
        row = dict(rank=r, original_layers=[0] if r < 8 else [1], hostname="ab"[r // 8], pci_bus_id=PCI[r % 8])
        ids = dict(dp_rank=r % 8, dp_size=8, ep_size=8, ep_rank=r % 8, expert_dp_rank=0, expert_dp_size=1)
        (actor / f"actor-rank-{r}.json").write_text(json.dumps(dict(row, **ids)))
    rollout = tmp_path / "rollout"
    rollout.mkdir()
    ranks = []
    for r in range(8):
        host, gpu = place(r)
        ranks.append(dict(tensor_parallel_rank=r, hostname=host, pci_bus_id=PCI[gpu]))
    (rollout / "rollout-ranks.json").write_text(json.dumps(ranks))
    profile = tmp_path / "profile.json"
    profile.write_text(
        json.dumps(
            dict(
                id="M4-4H",
                actor=dict(pp=2, tp=1, ep=8, etp=1, dp=8, expert_dp=1, gpus=16),
                actor_pp_layers=[[0], [1]],
                rollout=dict(pp=1, tp=8, ep=1, dp=1, cp=1, gpus=8, instances=2),
                rollout_engine_rank_map=M44H_ENGINE_MAP,
            )
        )
    )
    alloc = tmp_path / "alloc.json"
    rows = [dict(node="ab"[i // 8], physical_gpu=i % 8, pci_bus_id=PCI[i % 8]) for i in range(16)]
    alloc.write_text(json.dumps(rows))
    args = NS(
        profile=profile,
        allocation=alloc,
        actor=actor,
        rollout=rollout,
        policy=tmp_path / "missing.pt",
        engine_index=engine,
    )
    return acceptance.verify(args)


@pytest.mark.parametrize("engine", [0, 1])
def test_engine_map_placement_passes_up_to_policy(tmp_path, engine):
    # Placement checks pass; failure is the first later step (missing policy).
    def place(r):
        node, gpu = M44H_ENGINE_MAP[engine][r]
        return "ab"[node], gpu

    with pytest.raises(FileNotFoundError):
        _verify_split_engine(tmp_path, engine, place)


def test_engine_map_rejects_node_local_engine(tmp_path):
    # A node-local fallback (engine k on node k) cannot pass M4-4 (full-43l-no-dp README.md line 23).
    with pytest.raises(ValueError, match="actual rollout placement differs"):
        _verify_split_engine(tmp_path, 1, lambda r: ("b", r))


def test_engine_map_rejects_swapped_nodes(tmp_path):
    # TP ranks 0-3 must sit on node 0: vLLM gives node rank k the TP ranks [4k, 4k + 4).
    def place(r):
        node, gpu = M44H_ENGINE_MAP[0][r]
        return "ba"[node], gpu

    with pytest.raises(ValueError, match="actual rollout placement differs"):
        _verify_split_engine(tmp_path, 0, place)


def test_engine_map_names_allocated_gpus_only():
    from verl.experimental.rl_kernel.phase_acceptance import engine_map_places

    alloc = [dict(node="ab"[i // 8], physical_gpu=i % 8, pci_bus_id=PCI[i % 8]) for i in range(16)]
    assert engine_map_places(M44H_ENGINE_MAP, 1, 8, alloc) == [("a", PCI[g]) for g in range(4, 8)] + [
        ("b", PCI[g]) for g in range(4, 8)
    ]
    with pytest.raises(ValueError, match="outside the allocation"):
        engine_map_places([[[2, 0]] + M44H_ENGINE_MAP[0][1:]], 0, 8, alloc)
    with pytest.raises(ValueError, match="distinct"):
        engine_map_places([M44H_ENGINE_MAP[0][:4] * 2], 0, 8, alloc)


def test_engine_nodes():
    runtime = pytest.importorskip("verl.experimental.rl_kernel.phase_runtime")
    rollout = dict(tp=8)
    assert runtime.engine_nodes(dict(rollout=rollout), 0) == (1, 8)
    split = dict(rollout=rollout, rollout_engine_rank_map=M44H_ENGINE_MAP)
    assert runtime.engine_nodes(split, 0) == (2, 4)
    assert runtime.engine_nodes(split, 1) == (2, 4)
    interleaved = [[[r % 2, r // 2] for r in range(8)]]
    with pytest.raises(ValueError, match="contiguous, equal block"):
        runtime.engine_nodes(dict(rollout=rollout, rollout_engine_rank_map=interleaved), 0)
    uneven = [[[0, g] for g in range(6)] + [[1, 0], [1, 1]]]
    with pytest.raises(ValueError, match="contiguous, equal block"):
        runtime.engine_nodes(dict(rollout=rollout, rollout_engine_rank_map=uneven), 0)


def test_follower_result_files_do_not_collide_with_the_leader():
    runtime = pytest.importorskip("verl.experimental.rl_kernel.phase_runtime")
    assert runtime.process_name(NS(rollout_node_rank=0)) == "driver"
    assert runtime.process_name(NS(rollout_node_rank=1)) == "node-1"
