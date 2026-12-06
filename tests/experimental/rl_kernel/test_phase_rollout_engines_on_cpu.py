# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for several rollout engines per node (synthetic receipts, no GPU)."""

import json
from types import SimpleNamespace as NS

import pytest

HOSTS = ["host-a", "host-b"]
PCI = [f"0000:{i:02x}:00.0" for i in range(8)]


def _verify(tmp_path, engine, rollout_rows):
    """phase_acceptance.verify for a 2-node PP2/DP8/EP8 actor and rollout TP4, up to the policy file."""
    acceptance = pytest.importorskip("verl.experimental.rl_kernel.phase_acceptance")
    alloc = [dict(node=h, pci_bus_id=p) for h in HOSTS for p in PCI]
    (tmp_path / "alloc.json").write_text(json.dumps(alloc))
    actor = tmp_path / "actor"
    actor.mkdir()
    for rank, row in enumerate(alloc):
        ident = dict(
            rank=rank,
            original_layers=[0] if rank < 8 else [1],
            hostname=row["node"],
            pci_bus_id=row["pci_bus_id"],
            dp_rank=rank % 8,
            dp_size=8,
            ep_rank=rank % 8,
            ep_size=8,
        )
        (actor / f"actor-rank-{rank}.json").write_text(json.dumps(ident))
    profile = dict(
        id="M4-2H",
        actor=dict(pp=2, tp=1, ep=8, etp=1, dp=8, gpus=16),
        actor_pp_layers=[[0], [1]],
        rollout=dict(tp=4),
    )
    (tmp_path / "profile.json").write_text(json.dumps(profile))
    rollout = tmp_path / f"engine-{engine}"
    rollout.mkdir()
    ranks = [dict(tensor_parallel_rank=r, hostname=h, pci_bus_id=p) for r, (h, p) in enumerate(rollout_rows)]
    (rollout / "rollout-ranks.json").write_text(json.dumps(ranks))
    args = NS(
        profile=tmp_path / "profile.json",
        allocation=tmp_path / "alloc.json",
        actor=actor,
        rollout=rollout,
        policy=tmp_path / "missing.pt",
        engine_index=engine,
    )
    return acceptance.verify(args)


@pytest.mark.parametrize("engine", range(4))
def test_tp4_engines_two_per_node_pass_placement(tmp_path, engine):
    # Engine 2k runs on node k GPUs 0-3, engine 2k+1 on node k GPUs 4-7; the failure is the next step.
    node, first = divmod(engine, 2)
    rows = [(HOSTS[node], PCI[4 * first + r]) for r in range(4)]
    with pytest.raises(FileNotFoundError):
        _verify(tmp_path, engine, rows)


def test_tp4_engine_on_the_sibling_gpus_is_rejected(tmp_path):
    rows = [(HOSTS[0], PCI[r]) for r in range(4)]
    with pytest.raises(ValueError, match="rollout placement"):
        _verify(tmp_path, 1, rows)


def test_rollout_memory_utilization_defaults_and_comes_from_the_profile():
    phase_runtime = pytest.importorskip("verl.experimental.rl_kernel.phase_runtime")
    assert phase_runtime.rollout_memory_utilization(dict(tp=8)) == 0.30
    assert phase_runtime.rollout_memory_utilization(dict(tp=4, gpu_memory_utilization=0.5)) == 0.5
    for bad in (0.0, 1.5, 1, "0.5"):
        with pytest.raises(ValueError, match="gpu_memory_utilization"):
            phase_runtime.rollout_memory_utilization(dict(gpu_memory_utilization=bad))
