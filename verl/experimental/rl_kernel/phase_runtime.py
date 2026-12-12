# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402 -- install the explicit opt-in framework ABI adapters first.
"""Real seven-layer actor-TP1 scoring and native verl rollout phase processes.

Each invocation owns one phase. Process exit releases that phase's GPU contexts;
no worker residency or training acceptance is inferred from these entrypoints.
"""

import argparse
import asyncio
import hashlib
import inspect
import json
import math
import os
import struct
import socket
import time
import traceback
from collections import defaultdict
from pathlib import Path
from uuid import uuid4

from rl_engine.integrations.orchestrators.verl.native_imports import install_native_import_adapters

install_native_import_adapters()

import torch
from verl.experimental.rl_kernel.dp_shard import gather_in_order, require_even, shard_cases, shard_indices


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def raw_bytes(values):
    if isinstance(values, torch.Tensor):
        if values.dtype != torch.float32 or not bool(torch.isfinite(values).all()):
            raise ValueError("scores must be original finite FP32")
        return values.detach().cpu().contiguous().numpy().tobytes()
    # The native token API serializes original FP32 values as Python floats.
    # Require exact representability; never round an arbitrary FP64 score.
    out = bytearray()
    for value in values:
        if not math.isfinite(value):
            raise ValueError("native score contains NaN/Inf")
        packed = struct.pack("<f", value)
        if struct.unpack("<f", packed)[0] != value:
            raise ValueError("native API score lost its original FP32 representation")
        out.extend(packed)
    return bytes(out)


def suite(path):
    raw = path.read_bytes()
    value = json.loads(raw)
    if not value.get("samples"):
        raise ValueError("fixed suite cannot be empty")
    ids = set()
    for case in value["samples"]:
        if case["id"] in ids or not case["prompt_ids"] or not case["response_ids"]:
            raise ValueError("duplicate or empty logical input")
        ids.add(case["id"])
        if case["position_ids"] != list(range(len(case["prompt_ids"]) + len(case["response_ids"]))):
            raise ValueError("this native phase requires the actual contiguous original positions")
        if case["mask"] != "full-causal-unpadded-all-response-tokens":
            raise ValueError("logical mask differs from native full causal scoring")
    return value["samples"], hashlib.sha256(raw).hexdigest()


def groups(cases):
    ordered = defaultdict(list)
    for case in cases:
        ordered[case.get("batch_id", case["id"])].append(case)
    return ordered.items()


def save_scores(root, cases, scores, producer, suite_hash, snapshot_hash):
    if len(cases) != len(scores):
        raise ValueError("missing response score row")
    rows = []
    for index, (case, values) in enumerate(zip(cases, scores, strict=True)):
        data = raw_bytes(values)
        if len(data) != len(case["response_ids"]) * 4:
            raise ValueError("missing response-token scores")
        name = f"sample-{index:04d}.f32"
        (root / name).write_bytes(data)
        rows.append(
            dict(
                id=case["id"],
                response_ids=case["response_ids"],
                expected_tokens=len(case["response_ids"]),
                file=name,
                sha256=hashlib.sha256(data).hexdigest(),
            )
        )
    manifest = dict(
        dtype="float32",
        encoding="little-endian-ieee754",
        input_suite_sha256=suite_hash,
        snapshot_sha256=snapshot_hash,
        temperature=1,
        top_k=-1,
        top_p=1,
        producer=producer,
        rows=rows,
    )
    write(root / "scores.json", manifest)
    return manifest


def make_data(cases, *, microbatch=1):
    from tensordict import TensorDict

    from verl.utils import tensordict_utils as tu

    tokens = [torch.tensor(c["prompt_ids"] + c["response_ids"], dtype=torch.int64) for c in cases]
    masks = [torch.tensor([0] * len(c["prompt_ids"]) + [1] * len(c["response_ids"])) for c in cases]
    data = TensorDict(
        dict(
            input_ids=torch.nested.as_nested_tensor(tokens, layout=torch.jagged),
            loss_mask=torch.nested.as_nested_tensor(masks, layout=torch.jagged),
            temperature=torch.ones(len(cases)),
        ),
        batch_size=[len(cases)],
    )
    tu.assign_non_tensor(
        data,
        global_token_num=[len(t) for t in tokens],
        compute_loss=False,
        disable_auto_offload=True,
        micro_batch_size_per_gpu=microbatch,
        calculate_entropy=False,
    )
    return data


def _score_rows(result, cases):
    """Response-token FP32 scores per case on an output-owning rank, else None."""
    if result is None:
        return None
    return [
        row[len(case["prompt_ids"]) - 1 : len(case["prompt_ids"]) + len(case["response_ids"]) - 1]
        .detach()
        .cpu()
        .clone()
        for row, case in zip(result["log_probs"].unbind(), cases, strict=True)
    ]


def dp_coordinates(worker):
    """(dp_rank, dp_size, owns_outputs) of this rank in the actor engine."""
    engine = worker.engine
    return engine.get_data_parallel_rank(), engine.get_data_parallel_size(), engine.is_mp_src_rank_with_outputs()


def is_score_writer(worker):
    """Single writer of score files: the output-owning rank of DP replica 0.

    With PP2/DP1 this is the last pipeline rank, the only rank that wrote scores before DP sharding.
    """
    dp_rank, _, owner = dp_coordinates(worker)
    return owner and dp_rank == 0


def score_batch(worker, batch_cases):
    """Score one logical batch across DP replicas; every rank returns all scores in case order.

    Each DP rank scores its padded shard as one microbatch, so all DP ranks run the
    same number of forward calls (required when the MoE all-to-all spans DP). With
    DP1 this is exactly ``infer_batch(make_data(batch_cases, microbatch=len(batch_cases)))``.
    """
    dp_rank, dp_size, owner = dp_coordinates(worker)
    local, _ = shard_cases(batch_cases, dp_rank, dp_size)
    rows = _score_rows(worker.infer_batch(make_data(local, microbatch=len(local))), local)
    return gather_in_order(rows, len(batch_cases), dp_rank, dp_size, owner)


def score_single_rounds(worker, cases):
    """Score each case alone (microbatch 1) in DP-sharded rounds; all ranks get all scores in order.

    Every round each DP rank scores one case, or a padding duplicate whose output is dropped.
    """
    dp_rank, dp_size, owner = dp_coordinates(worker)
    local, _ = shard_cases(cases, dp_rank, dp_size)
    rows = []
    for case in local:
        scored = _score_rows(worker.infer_batch(make_data([case])), [case])
        rows.append(scored[0] if scored is not None else None)
    return gather_in_order(rows if owner else [], len(cases), dp_rank, dp_size, owner)


def checkpoint_model_lock(args):
    """The original checkpoint lock if the profile leaves frozen original tensors out of phase
    checkpoints (top-level actor_checkpoint_omit_frozen), else None."""
    omit = json.loads(args.profile.read_text()).get("actor_checkpoint_omit_frozen", False)
    if type(omit) is not bool:
        raise ValueError("actor_checkpoint_omit_frozen must be a boolean")
    if omit and getattr(args, "model_lock", None) is None:
        raise ValueError("actor_checkpoint_omit_frozen requires --model-lock")
    return args.model_lock if omit else None


def communicator_ranks(model):
    """Ordered global ranks of this rank's actor communicators.

    TP, PP, dense DP, EP and expert DP from Megatron parallel_state, and the EP group of every MoE
    layer's token dispatcher (Megatron token_dispatcher.py ``self.ep_group``, which runs the expert
    all-to-all); MoE layers are decoder.layers[1::2], as trainer_engine.bind_actor_operators binds them.
    """
    import torch.distributed as dist
    from megatron.core import parallel_state as mpu

    def ranks(group):
        return list(dist.get_process_group_ranks(group))

    moe_layers = model.decoder.layers[1::2]
    dispatchers = {tuple(ranks(layer.inner_layer.mlp.token_dispatcher.ep_group)) for layer in moe_layers}
    return dict(
        tp=ranks(mpu.get_tensor_model_parallel_group()),
        pp=ranks(mpu.get_pipeline_model_parallel_group()),
        dp=ranks(mpu.get_data_parallel_group()),
        ep=ranks(mpu.get_expert_model_parallel_group()),
        expert_dp=ranks(mpu.get_expert_data_parallel_group()),
        moe_dispatcher_ep=[list(g) for g in sorted(dispatchers)],
    )


def build_actor(args, *, training=False):
    import torch.distributed as dist
    from rl_engine.integrations.common.device_identity import hip_device_identity

    from verl.experimental.rl_kernel.trainer_engine import RLKVerlMcoreEngineConfig
    from verl.trainer.config import CheckpointConfig
    from verl.utils.profiler.config import ProfilerConfig
    from verl.workers.config import HFModelConfig, McoreOptimizerConfig, TrainingWorkerConfig
    from verl.workers.engine_workers import TrainingWorker

    profile = json.loads(args.profile.read_text())
    target = profile["actor"]
    if target["tp"] != 1 or target["etp"] != 1 or target["cp"] != 1:
        raise ValueError("native DSV4 actor TP1/ETP1/CP1 restrictions are retained")
    if target["pp"] not in (2, 4) or target["gpus"] != target["pp"] * target["dp"]:
        raise ValueError("native DSV4 actor requires PP2 or PP4 with world = PP x dense DP")
    if target["ep"] not in (1, 4, 8):
        raise ValueError("native DSV4 actor supports EP1, EP4 or EP8")
    # Megatron builds the expert grid from world / (ETP x EP x PP), so expert DP = dense DP / EP:
    # EP8 with DP8 has one expert replica per stage, EP4 with DP8 (recipes M4-3) two.
    if target["ep"] > 1 and (target["dp"] % target["ep"] or target["expert_dp"] != target["dp"] // target["ep"]):
        raise ValueError("EP>1 requires dense DP to be a multiple of EP and expert DP = dense DP / EP")
    # Top-level profile field: profile["actor"] is part of the checkpoint provenance.
    one_in_flight = profile.get("actor_one_microbatch_in_flight", False)
    if type(one_in_flight) is not bool:
        raise ValueError("actor_one_microbatch_in_flight must be a boolean")
    # Training and audit phases save or restore phase checkpoints; actor-score does neither.
    record_sources = training and checkpoint_model_lock(args) is not None
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    if dist.get_world_size() != target["gpus"]:
        raise ValueError("actual actor world differs from target")
    cfg = TrainingWorkerConfig(
        model_type="language_model",
        model_config=HFModelConfig(path=str(args.model), use_remove_padding=False),
        engine_config=RLKVerlMcoreEngineConfig(
            rlk_weight_version=args.version,
            rlk_mhc_backend="rocm_triton",
            rlk_allow_right_padding=True,
            rlk_evidence_dir=str(args.output),
            rlk_require_update_forward_parity=training,
            # Sparse attention backward needs ~13.2 GB at 8,192 queries (1024+7168).
            rlk_sparse_workspace_bytes=16 << 30,
            # One canonical parameter-gradient reduction per microbatch, accumulated by DDP in
            # fixed microbatch order: a step-wide reduction keeps every saved row of a
            # 128 x 8k-token batch on the device (hundreds of GiB).
            rlk_canonical_scope="microbatch",
            # Training only: forward(i) then backward(i) on every PP stage, so stage 0 keeps one
            # microbatch of activations instead of 1F1B's two.
            rlk_pipeline_one_microbatch_in_flight=one_in_flight,
            # sha256 of every original tensor read, checked against the lock when phase checkpoints
            # leave the frozen original tensors out. Passed only then: older RL-Kernel lacks the field.
            **(dict(rlk_record_source_sha256=True) if record_sources else {}),
            tensor_model_parallel_size=1,
            expert_tensor_parallel_size=1,
            pipeline_model_parallel_size=target["pp"],
            expert_model_parallel_size=target["ep"],
            context_parallel_size=1,
            sequence_parallel=False,
            param_offload=False,
            optimizer_offload=False,
            forward_only=not training,
            use_distributed_optimizer=False,
            use_dynamic_bsz=False,
            micro_batch_size_per_gpu=1,
            infer_micro_batch_size_per_gpu=1,
            # Each microbatch keeps its own length. Padding every microbatch to the longest sequence
            # in the rank's shard (verl default) makes most tokens padding and runs stage 0
            # out of memory; pad tokens were also routed to the hash-layer experts.
            pad_bshd_to_minibatch_max=False,
            override_transformer_config=dict(
                gradient_accumulation_fusion=False,
                recompute_granularity=None,
                apply_rope_fusion=False,
                moe_permute_fusion=False,
                moe_shared_expert_overlap=False,
            ),
        ),
        # verl's default schedule decays the LR linearly to 0 over total_training_steps (lr_decay_style "linear",
        # min_lr 0), so an update past that count changes nothing: 3 for the correctness runs, the step count of
        # a performance run.
        optimizer_config=McoreOptimizerConfig(
            lr=1e-4, total_training_steps=args.total_training_steps, weight_decay=0.0, clip_grad=1.0
        ),
        checkpoint_config=CheckpointConfig(save_contents=["optimizer", "extra"], load_contents=["optimizer", "extra"]),
        profiler_config=ProfilerConfig(tool=None, save_path=str(args.output), tool_config={}),
    )
    worker = TrainingWorker(cfg)
    worker.reset()
    from megatron.core import parallel_state as mpu

    identity = dict(
        engine="verl.TrainingWorker.infer_batch",
        weight_version=args.version,
        role="actor",
        rank=dist.get_rank(),
        dp_rank=worker.engine.get_data_parallel_rank(),
        dp_size=worker.engine.get_data_parallel_size(),
        ep_rank=mpu.get_expert_model_parallel_rank(),
        ep_size=mpu.get_expert_model_parallel_world_size(),
        expert_dp_rank=mpu.get_expert_data_parallel_rank(),
        expert_dp_size=mpu.get_expert_data_parallel_world_size(),
        pid=os.getpid(),
        hostname=socket.gethostname(),
        topology=target,
        original_layers=list(worker.engine._rlk_models[0]._rlk_checkpoint_stage.layer_ids),
        communicators=communicator_ranks(worker.engine._rlk_models[0]),
        **hip_device_identity(),
    )
    write(args.output / f"actor-rank-{dist.get_rank()}.json", identity)
    return worker, identity


def actor_score(args):
    import torch.distributed as dist
    from rl_engine.integrations.engines.rollout.vllm.checkpoint_sync import digest

    cases, suite_hash = suite(args.suite)
    worker, identity = build_actor(args)
    if args.version:
        raise ValueError("noninitial scoring must run through restored training phase, not original weights")
    scores, batches = [], []
    for batch_id, batch_cases in groups(cases):
        start = time.monotonic()
        import re
        from contextlib import ExitStack

        with ExitStack() as trace:
            pattern = os.environ.get("RLK_TRACE_AUDIT_PATTERN")
            if pattern and re.fullmatch(pattern, batch_id):
                from examples.operators.dsv4_4l.boundary_trace import capture

                for local, model in enumerate(worker.engine._rlk_models):
                    trace.callback(
                        capture(
                            model,
                            args.output / "traces" / f"actor-rank-{dist.get_rank()}-chunk-{local}-{batch_id}",
                            "actor",
                        )
                    )
            # Every rank receives all scores of the batch in original case order.
            scores.extend(score_batch(worker, batch_cases))
        batches.append(
            dict(batch_id=batch_id, samples=[c["id"] for c in batch_cases], seconds=time.monotonic() - start)
        )
    # Native PP export gathers original names/state; quantized base remains in the pinned source model.
    tensors, _ = worker.engine.get_per_tensor_param(base_sync_done=True)
    weights = {name: tensor.detach().cpu().clone() for name, tensor in tensors}
    manifest = {name: dict(shape=list(t.shape), dtype=str(t.dtype), sha256=digest(t)) for name, t in weights.items()}
    if dist.get_rank() == 0:
        torch.save(dict(weight_version=0, weights=weights, manifest=manifest), args.output / "policy-v0.pt")
        write(args.output / "policy-v0-manifest.json", manifest)
    if is_score_writer(worker):
        save_scores(args.output, cases, scores, identity, suite_hash, args.snapshot_sha256)
        write(args.output / "actor-batches.json", batches)
    dist.barrier()
    dist.destroy_process_group()


def export_policy(worker, destination):
    import torch.distributed as dist
    from rl_engine.integrations.engines.rollout.vllm.checkpoint_sync import digest

    parameters, _ = worker.engine.get_per_tensor_param(base_sync_done=True)
    weights = {name: tensor.detach().cpu().clone() for name, tensor in parameters}
    manifest = {name: dict(shape=list(t.shape), dtype=str(t.dtype), sha256=digest(t)) for name, t in weights.items()}
    if dist.get_rank() == 0:
        torch.save(
            dict(weight_version=worker.engine.rlk_weight_version, weights=weights, manifest=manifest), destination
        )
    dist.barrier()
    return manifest


def actor_update(args):
    import functools

    import numpy as np
    import torch.distributed as dist
    from rl_engine.integrations.common.response_bitwise import compare_fp32_bytes

    from verl.experimental.rl_kernel.phase_checkpoint import load_rank, save_rank
    from verl.trainer.ppo.core_algos import compute_grpo_outcome_advantage
    from verl.utils import tensordict_utils as tu
    from verl.workers.config import ActorConfig
    from verl.workers.utils.losses import ppo_loss

    if not all((args.batch, args.provenance, args.next_checkpoint)):
        raise ValueError("training requires original generated batch, source provenance and complete next checkpoint")
    generated = json.loads(args.batch.read_text())
    if generated["weight_version"] != args.version or generated["generation_source"] != "verl.vLLMHttpServer.generate":
        raise ValueError("training batch came from a stale or different generation path")
    cases = generated["samples"]
    if not cases or any(not c["response_ids"] for c in cases):
        raise ValueError("all generated responses must be nonempty")
    provenance = json.loads(args.provenance.read_text())
    provenance = dict(
        provenance,
        group=json.loads(args.profile.read_text())["id"],
        actor=json.loads(args.profile.read_text())["actor"],
    )
    worker, identity = build_actor(args, training=True)
    if args.version:
        if not args.resume:
            raise ValueError("cannot reset optimizer history when rebuilding a later actor phase")
        receipt = load_rank(worker.engine, args.resume, provenance, model_lock=checkpoint_model_lock(args))
        write(args.output / f"restore-rank-{dist.get_rank()}.json", receipt)
    elif args.resume:
        raise ValueError("initial actor must not load an unrelated update history")
    # Always recompute independently on the actual native actor before PPO.
    began = time.monotonic()
    dp_rank, dp_size, _ = dp_coordinates(worker)
    # Training never pads (a duplicate would add loss); GRPO batches are 4 or 128.
    require_even(len(cases), dp_size)
    # DP-sharded lockstep rounds; every rank ends with all actor scores in case order.
    actor_scores = score_single_rounds(worker, cases)
    if len(actor_scores) != len(cases):
        raise RuntimeError("actor scoring did not cover every training sample")
    comparisons = []
    for index, (case, actor) in enumerate(zip(cases, actor_scores, strict=True)):
        left, right = raw_bytes(actor), raw_bytes(case["rollout_logprobs"])
        if dist.get_rank() == 0:
            (args.output / f"train-{index:04d}-actor.f32").write_bytes(left)
            (args.output / f"train-{index:04d}-rollout.f32").write_bytes(right)
        comparisons.append(compare_fp32_bytes(left, right, len(case["response_ids"])))
    parity = dict(
        expected_tokens=sum(r["expected_tokens"] for r in comparisons),
        compared_tokens=sum(r["compared_tokens"] for r in comparisons),
        mismatch_count=sum(r["mismatch_count"] for r in comparisons),
        rows=comparisons,
        actor_logprob_seconds=time.monotonic() - began,
    )
    write(args.output / f"training-parity-rank-{dist.get_rank()}.json", parity)
    if parity["mismatch_count"]:
        raise RuntimeError("original FP32 training-batch parity failed before backward/update")
    lengths = [len(c["response_ids"]) for c in cases]
    response_mask = torch.zeros(len(cases), max(lengths), dtype=torch.float32)
    rewards = torch.zeros_like(response_mask)
    for i, case in enumerate(cases):
        response_mask[i, : lengths[i]] = 1
        rewards[i, lengths[i] - 1] = case["raw_reward"]
    if not bool(torch.isfinite(rewards).all()):
        raise RuntimeError("native reward contains NaN/Inf")
    advantages, _ = compute_grpo_outcome_advantage(
        rewards, response_mask, np.array([c["group_id"] for c in cases]), norm_adv_by_std_in_grpo=True
    )
    sample_advantages = torch.stack([advantages[i, lengths[i] - 1] for i in range(len(cases))])  # one scalar per sample
    write(
        args.output / f"reward-advantage-rank-{dist.get_rank()}.json",
        dict(
            raw_rewards=[c["raw_reward"] for c in cases],
            group_ids=[c["group_id"] for c in cases],
            nonzero_advantages=int(torch.count_nonzero(advantages)),
            advantage_samples=len(cases),
            advantages=[float(a) for a in sample_advantages],
            advantage_mean_abs=float(sample_advantages.abs().mean()),
            advantage_std=float(sample_advantages.std()) if len(cases) > 1 else 0.0,
            advantage_nonzero_samples=int(torch.count_nonzero(sample_advantages)),
            finite=bool(torch.isfinite(advantages).all()),
            advantage_source="verl.trainer.ppo.core_algos.compute_grpo_outcome_advantage",
        ),
    )
    if not bool(torch.isfinite(advantages).all()) or not bool(torch.count_nonzero(advantages)):
        raise RuntimeError("no effective GRPO update: native advantages are zero or nonfinite")
    # Advantages above are global and identical on every rank; train only on this DP rank's shard.
    mine = shard_indices(len(cases), dp_rank, dp_size)
    local_cases = [cases[i] for i in mine]
    data = make_data(local_cases)
    nested = lambda rows: torch.nested.as_nested_tensor(rows, layout=torch.jagged)
    data["prompts"] = nested([torch.tensor(c["prompt_ids"], dtype=torch.int64) for c in local_cases])
    data["responses"] = nested([torch.tensor(c["response_ids"], dtype=torch.int64) for c in local_cases])
    data["response_mask"] = nested([torch.ones(lengths[i]) for i in mine])
    data["old_log_probs"] = nested([actor_scores[i] for i in mine])
    data["advantages"] = nested([advantages[i, : lengths[i]] for i in mine])
    # batch_num_tokens is the GLOBAL response-token count. forward_backward_batch recomputes the same
    # value by all-reducing the local loss_mask sum over the DP group, so this agrees with it.
    tu.assign_non_tensor(
        data,
        batch_num_tokens=sum(lengths),
        dp_size=dp_size,
        global_batch_size=len(cases),
        update_lr_scheduler=True,
        compute_loss=True,
    )
    loss_config = ActorConfig(
        strategy="megatron",
        rollout_n=generated["request"]["samples_per_prompt"],
        ppo_mini_batch_size=len(cases),
        ppo_micro_batch_size_per_gpu=1,
        use_dynamic_bsz=False,
        use_kl_loss=False,
        entropy_coeff=0.0,
        loss_agg_mode="token-mean",
    )
    worker.set_loss_fn(functools.partial(ppo_loss, config=loss_config))
    torch.cuda.reset_peak_memory_stats()
    began = time.monotonic()
    result = worker.train_batch(data)
    native_train_seconds = time.monotonic() - began
    peak_memory = dict(
        max_memory_allocated_bytes=torch.cuda.max_memory_allocated(),
        max_memory_reserved_bytes=torch.cuda.max_memory_reserved(),
        device_total_bytes=torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory,
    )
    if worker.engine.rlk_weight_version != args.version + 1:
        raise RuntimeError("native optimizer did not advance exactly one weight version")
    # Single writer (DP replica 0's output owner); other DP ranks would race on the same path.
    if result is not None and is_score_writer(worker):
        torch.save(result, args.output / "native-train-output.pt")
    checkpoint = save_rank(worker.engine, args.next_checkpoint, provenance, model_lock=checkpoint_model_lock(args))
    manifest = export_policy(worker, args.output / f"policy-v{args.version + 1}.pt")
    write(
        args.output / f"updated-rank-{dist.get_rank()}.json",
        dict(
            identity,
            weight_version=worker.engine.rlk_weight_version,
            actor_train_seconds=native_train_seconds,
            actor_train_peak_memory=peak_memory,
            checkpoint_and_export_seconds=time.monotonic() - began - native_train_seconds,
            actor_train_and_checkpoint_seconds=time.monotonic() - began,
            checkpoint=checkpoint,
            exported_tensors=len(manifest),
            native_loss="verl.workers.utils.losses.ppo_loss",
            scope="actual update receipt; post-update rollout and independent verification are still required",
        ),
    )
    dist.destroy_process_group()


def actor_audit(args):
    import torch.distributed as dist

    from verl.experimental.rl_kernel.phase_checkpoint import load_rank, state_digest

    if not args.resume or not args.provenance:
        raise ValueError("post-update audit must restore complete actor state")
    provenance = dict(
        json.loads(args.provenance.read_text()),
        group=json.loads(args.profile.read_text())["id"],
        actor=json.loads(args.profile.read_text())["actor"],
    )
    worker, identity = build_actor(args, training=True)
    receipt = load_rank(worker.engine, args.resume, provenance, model_lock=checkpoint_model_lock(args))
    write(args.output / f"restore-rank-{dist.get_rank()}.json", receipt)
    before = state_digest(worker.engine.optimizer.state_dict())
    cases, suite_hash = suite(args.suite)
    if args.batch:
        generated = json.loads(args.batch.read_text())
        if generated["weight_version"] != args.version:
            raise ValueError("fresh audit batch is stale")
        cases = generated["samples"]
        suite_path = args.batch.parent / "generated-suite.json"
        expected_cases, suite_hash = suite(suite_path)
        if [c["id"] for c in cases] != [c["id"] for c in expected_cases]:
            raise ValueError("fresh generation and logical suite differ")
    scores = []
    for batch_id, batch_cases in groups(cases):
        import re
        from contextlib import ExitStack

        # Optional diagnostic capture; unset env var means no behaviour change.
        with ExitStack() as trace:
            pattern = os.environ.get("RLK_TRACE_AUDIT_PATTERN")
            if pattern and re.fullmatch(pattern, batch_id):
                from examples.operators.dsv4_4l.boundary_trace import capture

                for local, model in enumerate(worker.engine._rlk_models):
                    trace.callback(
                        capture(
                            model,
                            args.output / "traces" / f"actor-rank-{dist.get_rank()}-chunk-{local}-{batch_id}",
                            "actor",
                        )
                    )
            scores.extend(score_batch(worker, batch_cases))
    if is_score_writer(worker):
        save_scores(args.output, cases, scores, identity, suite_hash, args.snapshot_sha256)
    if state_digest(worker.engine.optimizer.state_dict()) != before:
        raise RuntimeError("audit changed optimizer history")
    dist.barrier()
    dist.destroy_process_group()


# A rollout engine split across nodes (recipes M4-4) runs one container per node: the leader (node rank 0)
# serves and drives the engine, the others run vLLM headless. They meet through the shared engine output
# directory: the leader publishes its torch.distributed / data-parallel RPC address before starting the
# engine, and records its outcome before shutting the engine down. A follower exits with that outcome;
# if the leader dies without one, the executor stops the follower's container.
LEADER_ADDRESS = "rollout-leader-address.json"
LEADER_DONE = "rollout-leader-done.json"


def engine_nodes(profile, engine):
    """(nnodes, GPUs per node) of rollout engine `engine`; (1, tp) without rollout_engine_rank_map.

    rollout_engine_rank_map[e][r] = [node, GPU] of TP rank r of engine e (recipes topology-matrix m4-4.json
    rollout.engine_rank_map). vLLM's multiprocessing executor gives node rank k the TP ranks
    [k * local, (k + 1) * local), so the map must list each node's GPUs as one contiguous, equal block.
    """
    tp = profile["rollout"]["tp"]
    rank_map = profile.get("rollout_engine_rank_map")
    if rank_map is None:
        return 1, tp
    pairs = rank_map[engine]
    nodes = list(dict.fromkeys(node for node, _ in pairs))
    local = len(pairs) // len(nodes)
    blocks = [n for n in nodes for _ in range(local)]
    if len(pairs) != tp or local * len(nodes) != tp or [n for n, _ in pairs] != blocks:
        raise ValueError("rollout_engine_rank_map must give each node one contiguous, equal block of TP ranks")
    return len(nodes), local


async def follow_rollout(server, output):
    """Node rank > 0 of a split engine: run vLLM headless until the leader records its outcome."""
    address = output / LEADER_ADDRESS
    while not address.exists():
        await asyncio.sleep(1)
    leader = json.loads(address.read_text())
    await server.launch_server(leader["master_address"], leader["master_port"], leader["dp_rpc_port"])
    done = output / LEADER_DONE
    while not done.exists():
        await asyncio.sleep(1)
    os._exit(0 if json.loads(done.read_text())["status"] == "PASS" else 1)


# vLLM's share of each GPU's memory (weights, activations and KV cache) unless the profile's rollout sets
# gpu_memory_utilization; a TP4 engine of the 43-layer model needs more than this for its KV cache.
ROLLOUT_GPU_MEMORY_UTILIZATION = 0.30


def rollout_memory_utilization(target):
    value = target.get("gpu_memory_utilization", ROLLOUT_GPU_MEMORY_UTILIZATION)
    if type(value) is not float or not 0 < value <= 1:
        raise ValueError(f"rollout gpu_memory_utilization must be a float in (0, 1], got {value!r}")
    return value


async def rollout_phase(args):
    import ray

    from verl.experimental.rl_kernel.trainer_rollout import RLKTrainerVLLMServer
    from verl.workers.config import HFModelConfig, RolloutConfig
    from verl.workers.rollout.replica import RolloutMode
    from verl.workers.rollout.vllm_rollout.vllm_async_server import vLLMHttpServer

    class PhaseServer(vLLMHttpServer):
        rlk_score_sequences = RLKTrainerVLLMServer.rlk_score_sequences

        def _preprocess_engine_kwargs(self, engine_kwargs):
            super()._preprocess_engine_kwargs(engine_kwargs)
            engine_kwargs["worker_cls"] = "verl.experimental.rl_kernel.rollout_worker.RLKVerlDSV4Worker"
            engine_kwargs["distributed_executor_backend"] = "mp"
            engine_kwargs["pipeline_parallel_size"] = 1

        async def run_headless(self, server_args):
            """verl's headless thread, without its os._exit(1) when the engine ends.

            The leader's engine shutdown ends this thread on a follower too, so its end says nothing about
            the outcome; follow_rollout exits with the leader's recorded status instead.
            """
            from vllm.entrypoints.cli.serve import run_headless

            from verl.workers.rollout.vllm_rollout.vllm_async_server import SuppressSignalInThread

            server_args.api_server_count = 0

            def headless():
                with SuppressSignalInThread():
                    run_headless(server_args)

            self.task = asyncio.create_task(asyncio.to_thread(headless))

    cases, suite_hash = suite(args.suite)
    request = json.loads(args.batch.read_text()) if args.action == "rollout-generate" and args.batch else None
    profile = json.loads(args.profile.read_text())
    target = profile["rollout"]
    if target["pp"] != 1 or target["ep"] != 1 or target["instances"] < 1:
        raise ValueError("revised rollout requires native PP1/EP1 instances")
    # Each instance is its own engine process on its own GPUs. Generation splits the
    # prompts by prompt index modulo the instance count (all samples of a prompt stay on
    # one engine); fixed-suite scoring runs the complete suite on every engine.
    engines, engine = target["instances"], args.engine_index
    if not 0 <= engine < engines:
        raise ValueError(f"engine index {engine} outside {engines} rollout instances")
    nnodes, gpus_per_node = engine_nodes(profile, engine)
    node_rank = args.rollout_node_rank
    if not 0 <= node_rank < nnodes:
        raise ValueError(f"rollout node rank {node_rank} outside the engine's {nnodes} nodes")
    topology = dict(target, engine_index=engine)
    memory_utilization = rollout_memory_utilization(target)
    if not args.policy:
        raise ValueError("rollout must receive and read back the actual actor policy")
    os.environ["RLK_PHASE_BOOTSTRAP_POLICY"] = str(args.policy)
    os.environ.pop("VLLM_PP_LAYER_PARTITION", None)
    os.environ["RLK_VERL_MHC_BACKEND"] = "rocm_triton"
    os.environ["RLK_VERL_SPARSE_WORKSPACE_BYTES"] = str(4 << 30)
    os.environ["VLLM_ROCM_USE_AITER"] = "1"
    ray.init(
        address="local",
        num_cpus=4,
        num_gpus=0,
        include_dashboard=False,
        namespace="dsv4-phase-" + uuid4().hex,
        _temp_dir="/tmp/rv4/" + uuid4().hex[:8],
    )
    config = RolloutConfig(
        name="vllm",
        tensor_model_parallel_size=target["tp"],
        pipeline_model_parallel_size=1,
        expert_parallel_size=1,
        data_parallel_size=1,
        enforce_eager=True,
        enable_sleep_mode=False,
        enable_prefix_caching=False,
        calculate_log_probs=True,
        logprobs_mode="raw_logprobs",
        temperature=1,
        top_p=1,
        top_k=-1,
        max_model_len=8193,
        max_num_seqs=128,
        max_num_batched_tokens=16384,
        gpu_memory_utilization=memory_utilization,
        load_format="safetensors",
        engine_kwargs=dict(vllm=dict(compilation_config=dict(cudagraph_mode="NONE"))),
    )
    server = PhaseServer(
        config=config,
        model_config=HFModelConfig(path=str(args.model), use_remove_padding=False),
        rollout_mode=RolloutMode.STANDALONE,
        workers=[],
        replica_rank=0,
        node_rank=node_rank,
        gpus_per_node=gpus_per_node,
        nnodes=nnodes,
        cuda_visible_devices=os.environ["HIP_VISIBLE_DEVICES"],
    )
    if node_rank > 0:
        await follow_rollout(server, args.output)
    if nnodes > 1:
        master_address, master_port, dp_rpc_port = server.get_master_address()
        write(
            args.output / LEADER_ADDRESS,
            dict(master_address=master_address, master_port=master_port, dp_rpc_port=dp_rpc_port),
        )
    try:
        launch_began = time.monotonic()
        await server.launch_server()
        # Engine start: process spawn, original checkpoint load and the actor policy bootstrap.
        engine_start_seconds = time.monotonic() - launch_began
        readback_began = time.monotonic()
        server.global_steps = args.version
        placement = await server.collective_rpc("rlk_placement")
        write(args.output / "rollout-ranks.json", placement)
        acknowledgments = await server.collective_rpc("rlk_phase_bootstrap_ack")
        if len(acknowledgments) != target["gpus"] or {row["tensor_parallel_rank"] for row in acknowledgments} != set(
            range(target["tp"])
        ):
            raise RuntimeError("actual rollout TP rank coverage differs")
        if any(row["weight_version"] != args.version for row in acknowledgments):
            raise RuntimeError("rollout bootstrap acknowledged a stale policy")
        write(args.output / "policy-readback.json", acknowledgments)
        raw_readbacks = await server.collective_rpc(
            "rlk_phase_readback_dump", args=(str(args.policy), str(args.output / "readback"))
        )
        write(args.output / "policy-raw-readback.json", raw_readbacks)
        # Placement record, bootstrap acknowledgement and raw readback dump of the loaded policy.
        policy_readback_seconds = time.monotonic() - readback_began
        if args.action == "rollout-generate":
            if request is None:
                raise ValueError("native generation needs a locked prompt/reward request")
            from examples.operators.dsv4_4l.copy_task import compute_score as copy_score
            from examples.operators.dsv4_4l.long_context_copy import compute_score as lcc_score

            from verl.utils.reward_score import default_compute_score

            cap, count = request["max_tokens"], request["samples_per_prompt"]
            if count <= 1 or cap <= 0 or cap > 7168:
                raise ValueError("invalid GRPO response count or cap")
            expanded = [(p, i) for p in request["prompts"] for i in range(count)]
            if any(not p["prompt_ids"] or len(p["prompt_ids"]) > 1024 for p, _ in expanded):
                raise ValueError("original prompt exceeds the requested 1024-token cap")
            # Global sample index j is kept, so ids match the single-engine layout.
            local = [j for j in range(len(expanded)) if (j // count) % engines == engine]
            began = time.monotonic()
            outputs = await asyncio.gather(
                *[
                    server.generate(
                        prompt_ids=p["prompt_ids"],
                        request_id=f"phase-{args.version}-{j}-{uuid4().hex}",
                        sampling_params=dict(temperature=1.0, top_p=1.0, top_k=-1, max_tokens=cap, logprobs=True, seed=j),
                    )
                    for j, (p, _) in ((j, expanded[j]) for j in local)
                ]
            )
            elapsed = time.monotonic() - began
            generated = []
            for j, output in zip(local, outputs, strict=True):
                prompt, replicate = expanded[j]
                response = list(output.token_ids)
                if not response or len(response) > cap:
                    raise RuntimeError("empty or over-limit response; do not skip failed samples")
                values = output.log_probs.tolist() if isinstance(output.log_probs, torch.Tensor) else output.log_probs
                raw_bytes(values)  # Check exact original FP32 serialization, with no rounding.
                if len(values) != len(response):
                    raise RuntimeError("native sampled logprob count differs from response")
                text = server.model_config.tokenizer.decode(response, skip_special_tokens=True)
                if prompt["data_source"] == "rlk/exact-copy":
                    scoring = copy_score
                elif prompt["data_source"] == "rlk/long-context-copy":
                    scoring = lcc_score
                else:
                    scoring = default_compute_score
                source = prompt["data_source"]
                if source.startswith("BytedTsinghua-SIA/"):
                    source = "math_dapo"
                extra_info = prompt.get("extra_info", {})
                if source == "rlk/long-context-copy":
                    # Token-level reward: score the actual generated ids (target_ids/eos_token_id are in the request).
                    extra_info = dict(extra_info, response_ids=response, max_tokens=cap)
                reward = scoring(
                    data_source=source,
                    solution_str=text,
                    ground_truth=prompt["ground_truth"],
                    extra_info=extra_info,
                )
                score = reward["score"] if isinstance(reward, dict) else reward
                generated.append(
                    dict(
                        id=f"fresh-{args.version}-{j}",
                        batch_id=f"fresh-single-{j}",
                        group_id=prompt["group_id"],
                        prompt_ids=prompt["prompt_ids"],
                        response_ids=response,
                        rollout_logprobs=values,
                        raw_reward=float(score),
                        reward_evidence=reward,
                        reward_source=scoring.__module__ + "." + scoring.__name__,
                        reward_source_file=inspect.getfile(scoring),
                        reward_source_sha256=hashlib.sha256(Path(inspect.getfile(scoring)).read_bytes()).hexdigest(),
                        position_ids=list(range(len(prompt["prompt_ids"]) + len(response))),
                        mask="full-causal-unpadded-all-response-tokens",
                    )
                )
            generated_suite = dict(
                samples=generated, scope="actual native verl generated samples at this policy version"
            )
            suite_path = args.output / "generated-suite.json"
            write(suite_path, generated_suite)
            _, generated_hash = suite(suite_path)
            save_scores(
                args.output,
                generated,
                [c["rollout_logprobs"] for c in generated],
                dict(
                    engine="verl.vLLMHttpServer.generate",
                    weight_version=args.version,
                    role="rollout",
                    pid=os.getpid(),
                    topology=topology,
                ),
                generated_hash,
                args.snapshot_sha256,
            )
            write(
                args.output / "generated-batch.json",
                dict(
                    weight_version=args.version,
                    engine_index=engine,
                    engines=engines,
                    sample_indices=local,
                    generation_source="verl.vLLMHttpServer.generate",
                    samples=generated,
                    request=request,
                    generation_seconds=elapsed,
                    engine_start_seconds=engine_start_seconds,
                    policy_readback_seconds=policy_readback_seconds,
                    response_tokens=sum(len(c["response_ids"]) for c in generated),
                ),
            )
        else:
            scores, batches = [], []
            for batch_id, batch_cases in groups(cases):
                result = await server.rlk_score_sequences(batch_cases, batch_id)
                scores.extend(result["scores"])
                batches.append(result)
            save_scores(
                args.output,
                cases,
                scores,
                dict(
                    engine="verl.vLLMHttpServer.generate",
                    weight_version=args.version,
                    role="rollout",
                    pid=os.getpid(),
                    topology=topology,
                ),
                suite_hash,
                args.snapshot_sha256,
            )
            write(args.output / "rollout-batches.json", batches)
        await server.abort_all_requests(reset_prefix_cache=True, reject_request=True)
        if nnodes > 1:
            write(args.output / LEADER_DONE, dict(status="PASS"))
    except BaseException as error:
        if nnodes > 1:
            write(args.output / LEADER_DONE, dict(status="FAIL", error=str(error)))
        raise
    finally:
        if hasattr(server, "engine"):
            result = server.engine.shutdown()
            if inspect.isawaitable(result):
                await result
        task = getattr(server, "_server_task", None)
        if task is not None:
            task.cancel()
        ray.shutdown()


def process_name(args):
    """Result file name of a process without RANK: the rollout leader is the driver, followers by node rank."""
    return "driver" if args.rollout_node_rank == 0 else f"node-{args.rollout_node_rank}"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "action", choices=["actor-score", "rollout-score", "actor-update", "actor-audit", "rollout-generate"]
    )
    ap.add_argument("--profile", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--suite", type=Path, required=True)
    ap.add_argument("--snapshot-sha256", required=True)
    ap.add_argument("--version", type=int, default=0)
    ap.add_argument("--policy", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--next-checkpoint", type=Path)
    ap.add_argument(
        "--total-training-steps",
        type=int,
        default=3,
        help="optimizer updates the LR schedule spans (3 for the correctness runs)",
    )
    ap.add_argument("--batch", type=Path)
    ap.add_argument("--provenance", type=Path)
    ap.add_argument(
        "--model-lock",
        type=Path,
        help="original checkpoint lock; actor-update/actor-audit with actor_checkpoint_omit_frozen only",
    )
    ap.add_argument("--engine-index", type=int, default=0, help="rollout instance served by this process")
    ap.add_argument(
        "--rollout-node-rank",
        type=int,
        default=0,
        help="this container's node rank within a rollout engine split across nodes (rollout_engine_rank_map)",
    )
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    began = time.monotonic()
    try:
        if args.action == "actor-score":
            actor_score(args)
        elif args.action == "actor-update":
            actor_update(args)
        elif args.action == "actor-audit":
            actor_audit(args)
        else:
            asyncio.run(rollout_phase(args))
        write(
            args.output / ("phase-" + os.environ.get("RANK", process_name(args)) + ".json"),
            dict(
                status="SCORES_SAVED",
                action=args.action,
                elapsed=time.monotonic() - began,
                pid=os.getpid(),
                optimizer_updates=1 if args.action == "actor-update" else 0,
            ),
        )
    except BaseException as e:
        write(
            args.output / ("error-" + os.environ.get("RANK", process_name(args)) + ".json"),
            dict(status="FAIL", action=args.action, error=str(e), traceback=traceback.format_exc(), pid=os.getpid()),
        )
        raise


if __name__ == "__main__":
    main()
