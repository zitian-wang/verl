# SPDX-License-Identifier: Apache-2.0
"""CPU contracts of the multi-agent torchrun launcher (no GPU, no torch.distributed)."""

import subprocess
import sys
import time

import pytest

from verl.experimental.rl_kernel import torchrun_agents as ta

VISIBLE = "0,1,2,3,4,5,6,7"


def test_each_agent_sees_its_devices_first_then_the_rest():
    visible = VISIBLE.split(",")
    assert ta.agent_visibility(visible, [0, 1, 2, 3]) == visible
    assert ta.agent_visibility(visible, [4, 5, 6, 7]) == ["4", "5", "6", "7", "0", "1", "2", "3"]
    env = ta.agent_env(dict(HIP_VISIBLE_DEVICES=VISIBLE, X="1"), visible, [4, 5, 6, 7])
    assert env["HIP_VISIBLE_DEVICES"] == env["CUDA_VISIBLE_DEVICES"] == "4,5,6,7,0,1,2,3" and env["X"] == "1"


def test_agent_command_sets_node_rank_and_nproc_per_agent():
    shared = ["--rdzv_backend=static", "--nnodes=4", "-m", "pkg.mod", "actor-score"]
    assert ta.agent_command(2, [4, 5, 6, 7], shared) == [
        sys.executable, "-m", "torch.distributed.run", "--node_rank=2", "--nproc_per_node=4", *shared,
    ]  # fmt: skip
    with pytest.raises(ValueError, match="per agent"):
        ta.agent_command(0, [0], ["--node_rank=1"])


def test_agents_need_distinct_node_ranks_and_disjoint_devices():
    assert ta.parse_agent("2:4,5,6,7") == (2, [4, 5, 6, 7])
    for bad in ("x:0", "0:", "0:1,1"):
        with pytest.raises(ValueError):
            ta.parse_agent(bad)
    visible = VISIBLE.split(",")
    with pytest.raises(ValueError, match="distinct node ranks"):
        ta.check_agents([(0, [0]), (0, [1])], visible)
    with pytest.raises(ValueError, match="disjoint"):
        ta.check_agents([(0, [0, 1]), (2, [1, 2])], visible)
    with pytest.raises(ValueError, match="disjoint"):
        ta.check_agents([(0, [8])], visible)


def _fake(codes_by_rank):
    """popen that runs a short python child per agent: exit code, or sleep forever for None."""
    started = []

    def popen(command, env):
        rank = int(command[3].split("=")[1])
        code = codes_by_rank[rank]
        body = "import time; time.sleep(0.2 if {0} is not None else 600); raise SystemExit({0})".format(code)
        proc = subprocess.Popen([sys.executable, "-c", body], env=env)
        started.append((rank, env["HIP_VISIBLE_DEVICES"], proc))
        return proc

    return popen, started


def test_all_agents_succeed():
    popen, started = _fake({0: 0, 2: 0})
    env = dict(HIP_VISIBLE_DEVICES=VISIBLE)
    assert ta.run([(0, [0, 1, 2, 3]), (2, [4, 5, 6, 7])], ["-m", "m"], env, popen=popen, poll_seconds=0.05) == 0
    assert [(r, v) for r, v, _ in started] == [(0, "0,1,2,3,4,5,6,7"), (2, "4,5,6,7,0,1,2,3")]


def test_a_failed_agent_stops_its_peer_and_sets_the_exit_code():
    popen, started = _fake({0: None, 2: 3})
    began = time.monotonic()
    code = ta.run(
        [(0, [0, 1, 2, 3]), (2, [4, 5, 6, 7])], ["-m", "m"], dict(HIP_VISIBLE_DEVICES=VISIBLE),
        popen=popen, poll_seconds=0.05, grace=5,
    )  # fmt: skip
    assert code == 3 and time.monotonic() - began < 30
    assert all(proc.poll() is not None for _, _, proc in started)
