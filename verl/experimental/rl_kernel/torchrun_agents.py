# SPDX-License-Identifier: Apache-2.0
"""Run several torch.distributed.run agents in one container, each on its own GPUs.

torchrun gives agent (node rank) k the global ranks that follow those of agents 0..k-1
(torch/distributed/elastic/agent/server/api.py _assign_worker_ranks), so one agent per host
can only hold a contiguous block of global ranks. Recipes M4-5H splits each PP stage 4+4
across two hosts (topology-matrix m4-5.json actor.stage_rank_map): global ranks 0-3 and 8-11
sit on the first host, 4-7 and 12-15 on the second. Each host then runs two agents with
their own --node_rank in one container.

Every agent sees all GPUs of the container, its own first: HIP_VISIBLE_DEVICES and
CUDA_VISIBLE_DEVICES list its devices, then the others in the container's order. LOCAL_RANK i
therefore opens the agent's i-th device, and the host's other ranks stay visible in the same
container, as with one agent per host. When one agent fails or the launcher is signalled,
the other agents are stopped.

Usage: python -m verl.experimental.rl_kernel.torchrun_agents
           --agent <node_rank>:<i,j,...> [--agent ...] -- <torch.distributed.run arguments>
The device indices refer to the container's HIP_VISIBLE_DEVICES list. Each agent gets
--node_rank and --nproc_per_node (its device count); the shared arguments must not set them.
"""

import argparse
import os
import signal
import subprocess
import sys
import time

STOP_GRACE_SECONDS = 60


def parse_agent(text):
    node_rank, _, devices = text.partition(":")
    indices = [int(d) for d in devices.split(",") if d]
    if not node_rank.isdigit() or not indices or len(set(indices)) != len(indices):
        raise ValueError(f"--agent expects <node_rank>:<distinct device indices>, got {text!r}")
    return int(node_rank), indices


def check_agents(agents, visible):
    """Agents use distinct node ranks and disjoint devices of the container's visible list."""
    ranks = [rank for rank, _ in agents]
    used = [d for _, devices in agents for d in devices]
    if len(set(ranks)) != len(ranks):
        raise ValueError("agents must use distinct node ranks")
    if len(set(used)) != len(used) or not all(0 <= d < len(visible) for d in used):
        raise ValueError(f"agent devices must be disjoint indices into HIP_VISIBLE_DEVICES={','.join(visible)}")


def agent_visibility(visible, devices):
    """The agent's devices first, then the container's other devices in their order."""
    return [visible[d] for d in devices] + [v for i, v in enumerate(visible) if i not in devices]


def agent_command(node_rank, devices, shared):
    for arg in shared:
        if arg.split("=")[0] in ("--node_rank", "--node-rank", "--nproc_per_node", "--nproc-per-node"):
            raise ValueError(f"{arg.split('=')[0]} is set per agent")
    return [
        sys.executable,
        "-m",
        "torch.distributed.run",
        f"--node_rank={node_rank}",
        f"--nproc_per_node={len(devices)}",
        *shared,
    ]


def agent_env(env, visible, devices):
    order = ",".join(agent_visibility(visible, devices))
    return dict(env, HIP_VISIBLE_DEVICES=order, CUDA_VISIBLE_DEVICES=order)


def stop(procs, grace=STOP_GRACE_SECONDS):
    for proc in procs:
        if proc.poll() is None:
            proc.terminate()
    deadline = time.monotonic() + grace
    for proc in procs:
        try:
            proc.wait(timeout=max(0.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def run(agents, shared, env, *, popen=subprocess.Popen, poll_seconds=1.0, grace=STOP_GRACE_SECONDS):
    """Start every agent, wait for all; the first failure stops the rest and is the exit code."""
    visible = env["HIP_VISIBLE_DEVICES"].split(",")
    check_agents(agents, visible)
    commands = [(agent_command(rank, devices, shared), agent_env(env, visible, devices)) for rank, devices in agents]
    procs = []

    def on_signal(signum, _frame):
        stop(procs, grace)
        raise SystemExit(128 + signum)

    previous = {s: signal.signal(s, on_signal) for s in (signal.SIGTERM, signal.SIGINT)}
    try:
        for command, agent_environment in commands:
            visible_order = "HIP_VISIBLE_DEVICES=" + agent_environment["HIP_VISIBLE_DEVICES"]
            print("RLK_TORCHRUN_AGENT", command, visible_order, flush=True)
            procs.append(popen(command, env=agent_environment))
        while True:
            codes = [proc.poll() for proc in procs]
            failed = [c for c in codes if c not in (None, 0)]
            if failed:
                stop(procs, grace)
                return failed[0]
            if all(c == 0 for c in codes):
                return 0
            time.sleep(poll_seconds)
    finally:
        for s, handler in previous.items():
            signal.signal(s, handler)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: torchrun_agents --agent <node_rank>:<devices> ... -- <torch.distributed.run args>")
    split = argv.index("--")
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--agent", action="append", required=True, type=parse_agent)
    args = ap.parse_args(argv[:split])
    raise SystemExit(run(args.agent, argv[split + 1 :], dict(os.environ)))


if __name__ == "__main__":
    main()
