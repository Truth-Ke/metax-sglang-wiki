---
id: mechanism.parallelism.pp
type: mechanism
domain: parallelism
family: pipeline-parallel
title: Pipeline Parallelism
aliases: [PP, Pipeline Parallelism, 流水线并行]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-capacity, network, synchronization]
scope: [layer, rank-group, engine]
model_patterns: [dense, moe, hybrid]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: The model does not fit in the aggregate HBM of one node's TP×DP replicas, or the deployment must cross nodes where TP collectives are too slow.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Pipeline Parallelism

## 1. Problem

The model does not fit in the aggregate HBM of one node's TP×DP replicas, or
the deployment must cross nodes where TP collectives are too slow. PP assigns
contiguous transformer layers to stages so each GPU holds `L/pp_size` layers.
The operator sees a model that fits only when `pp_size > 1`, at the cost of
pipeline bubbles and stage hand-off latency.

## 2. First Principles

Layers are a serial dependency chain. With `S` stages and `M` microbatches, the
fill/drain bubble is `(S-1)` stage slots out of `S + M - 1`; utilization is
`M / (M + S - 1)` for a synchronous 1F1B schedule. Each boundary moves the
stage output activations plus per-step request metadata: bytes per step
`2 * num_tokens * hidden * dtype_bytes` (send + receive), plus a fixed latency
per hop. PP therefore trades compute utilization for weight capacity and for
cheaper links than TP: adjacent stages can use P2P over NVLink, PCIe, or RDMA.

A second cost is weight imbalance: embeddings on the first stage and the LM
head/norm on the last mean equal layer counts are not equal compute. Both
frameworks allow an explicit partition list to compensate.

## 3. Mechanism

Keep the token batch flowing through stages in order; each stage runs its layer
slice, sends the intermediate hidden state to the next stage, and (except the
last stage) receives the previous stage's output. Only the last stage owns the
final norm, LM head, and sampler. The sampled token ids must return to every
stage that will embed them on the next step, either by broadcasting the sampled
tokens or by having each stage sample redundantly.

The invariant idea is spatial partition of layers with a pipelined schedule of
microbatches; synchronization is per-boundary, not per-layer. Overlap comes from
running stage `s` on microbatch `i` while stage `s+1` runs microbatch `i-1`.

## 4. Algorithm / Dataflow

1. Partition layers: contiguous `[start_layer, end_layer)` per PP rank, with
   optional explicit partition sizes.
2. First stage embeds tokens and runs its layers.
3. Every non-last stage sends `IntermediateTensors` (hidden states plus any
   relayed auxiliary tensors) to the next rank and receives from the previous.
4. Last stage runs its layers, final norm, LM head, and sampler.
5. Sampled tokens (and optional draft tokens, rejection counts) are broadcast
   from the last stage to all stages so non-last stages can build the next
   step's input. This broadcast is the pipeline's backward edge.
6. Scheduler advances one microbatch per stage slot; `pp_async_batch_depth`
   (SGLang) or the PP broadcast ring (vLLM) controls how far a stage runs ahead
   (`python/sglang/srt/arg_groups/fields/parallel.py:63-75`;
   `vllm/v1/worker/gpu/pp_utils.py:57-130`).

## 5. Data Structures / Tensor Layout

- Stage slice: `start_layer`, `end_layer`, and `num_effective_layers` per rank
  (`python/sglang/srt/model_executor/model_runner_components/layer_setup.py:129-185`).
- Intermediate payload: a name→tensor dict (`IntermediateTensors` in vLLM,
  `PPProxyTensors` in SGLang) carrying hidden states, positions, aux hidden
  states, routed-expert ids, and residual/MoE proxies
  (`python/sglang/srt/model_executor/forward_batch_info.py:2479-2500`).
- Sampled-token ring: vLLM keeps a FIFO of `pp_size` pending receives so step
  `T`'s broadcast is consumed at step `T + pp_size`
  (`vllm/v1/worker/gpu/pp_utils.py:57-130`).
- Microbatch state: SGLang keeps `running_mbs`, `last_mbs`, and per-microbatch
  metadata indexed by `mb_id` in the PP event loop
  (`python/sglang/srt/managers/scheduler_pp_mixin.py:703-780`).

## 6. Cost Model

- Compute: each stage runs `1/S` of the layers; utilization `M/(M+S-1)` under
  synchronous 1F1B, better with async depth.
- Memory: weights `1/S`; KV cache is owned by the stage(s) holding each layer,
  so total KV capacity is the sum over stages, not divided.
- Communication: one hidden-state send/recv per boundary per microbatch plus a
  sampled-token broadcast of `num_reqs * sample_len` per step.
- When it helps: model too large for one node; inter-node links much slower than
  intra-node; enough concurrent requests to fill the pipeline.
- When it does not: low concurrency (bubble dominates); few layers per stage;
  latency-sensitive single-stream decode where every hop adds TPOT; stages
  imbalanced by embedding/LM-head work.

## 7. When It Helps / When It Does Not

PP pays when the deployment crosses a node boundary and TP would otherwise span
that boundary, or when the model needs more HBM than TP×DP provides. It does
not pay for a single short request on a fast NVLink node, nor when the scheduler
cannot keep `M >= S` microbatches in flight. MoE models add a second constraint:
routed-expert metadata must cross stages, and EP groups usually must not span PP
stages.

## 8. vLLM Implementation

- PP groups are built from the rank layout `ExternalDP x DP x PP x PCP x TP`;
  the PP group is the axis transposed to last
  (`vllm/distributed/parallel_state.py:2201-2210`, `:2364-2385`), introduced
  with PP support by
  [c5832d2a](https://github.com/vllm-project/vllm/commit/c5832d2ae9431a1672d547c232ec46b1a9051ff0).
- Layer partition: `get_pp_indices` divides layers evenly, gives the remainder
  to middle stages (not the last, which carries the norm/head), and honors
  `VLLM_PP_LAYER_PARTITION` (`vllm/distributed/utils.py:211-260`);
  `make_layers` inserts `PPMissingLayer` placeholders for layers outside the
  local stage (`vllm/model_executor/models/utils.py:975-1008`).
- The model runner keeps `is_first_pp_rank` / `is_last_pp_rank`; a non-last
  stage returns `IntermediateTensors` instead of hidden states and sends
  positions along with them
  (`vllm/v1/worker/gpu/model_runner.py:258-266`, `:2258-2302`).
- `PPHandler` broadcasts sampled tokens from the last rank on a side CUDA
  stream and a sibling NCCL communicator, so it does not serialize with
  inter-stage P2P; the receive is deferred `pp_size` steps
  (`vllm/v1/worker/gpu/pp_utils.py:57-130`, `:274-349`).
- A non-last stage receives the broadcast in `sample_tokens` and updates
  `num_computed_tokens` locally
  (`vllm/v1/worker/gpu/model_runner.py:2290-2320`).
- ModelRunnerV2 added the PPHandler slot ring (one slot per receive, consumed
  `pp_size` steps later) plus a `current_step + pp_size` decode throttle,
  removing pipeline bubbles
  [e15f2025](https://github.com/vllm-project/vllm/commit/e15f20258b4448999eee5c133577bf86bf1693a2)
  (`vllm/v1/worker/gpu/pp_utils.py:57-130`, `vllm/v1/core/sched/async_scheduler.py:14-55`).
- Copy-engine PP transport is the default (`VLLM_PP_TRANSPORT=auto`) for the
  stage hand-off where all PP GPUs are NVLink peers and covers TP>1, PCP>1, and
  multi-node NVLink; `auto` keeps NCCL when copy engines are unavailable or on
  ROCm, and `VLLM_PP_TRANSPORT=nccl` forces that fallback
  (`vllm/distributed/pp_transport/__init__.py:59-102`,
  `vllm/distributed/pp_transport/copy_engine.py:1-35`, `vllm/envs.py:135`),
  introduced by
  [ce896d69](https://github.com/vllm-project/vllm/commit/ce896d69cc80bfd8393d457629cfbc3a9427979d)
  and [d92a7652](https://github.com/vllm-project/vllm/commit/d92a765211e4b898c2b0c605926a02f4bee5b3de).
- Every PP transport must match the intermediate tensor names and shapes
  exactly; the check was tightened by
  [1e88e384](https://github.com/vllm-project/vllm/commit/1e88e384a2a67c03c7bfb66f37b732bfa1181589).
- Speculative draft models run as a single PP stage via `single_pp_stage`,
  introduced by
  [663daccf](https://github.com/vllm-project/vllm/commit/663daccfb9e1f39f9f9f93034bf87bc709d91c06)
  `vllm/distributed/parallel_state.py:1665-1696`.

## 9. SGLang Implementation

- PP layer range uses `get_pp_indices`; unlike vLLM it gives the remainder to
  the last partitions and honors `SGLANG_PP_LAYER_PARTITION`
  (`python/sglang/srt/distributed/utils.py:110-155`), and the slice is stored as
  `ModelLayerInfo.start_layer/end_layer`
  (`python/sglang/srt/model_executor/model_runner_components/layer_setup.py:129-185`).
- PP is driven by a scheduler event loop, not by a model-runner step loop:
  `SchedulerPPMixin.event_loop_pp` iterates `pp_loop_size` microbatches, receives
  requests/proxies from the previous stage, runs its batch, processes the
  previous microbatch's result, and sends requests/proxies to the next stage
  (`python/sglang/srt/managers/scheduler_pp_mixin.py:142-286`), introduced by
  [11383cec](https://github.com/sgl-project/sglang/commit/11383cec3c08e7912c4398838e33eafe529e1732).
- The loop uses async send and sync recv; `--pp-async-batch-depth` buffers
  outputs on the last stage to overlap GPU compute with CPU postprocess
  (`python/sglang/srt/managers/scheduler_pp_mixin.py:160-185`;
  `python/sglang/srt/arg_groups/fields/parallel.py:63-75`).
- `PPSyncSendWindow` bounds the PP-sync gloo channel to `pp_size +
  pp_async_batch_depth` rounds instead of draining every round, removing a
  cross-stage serialization point
  (`python/sglang/srt/distributed/pp_sync_window.py:13-46`).
- PP was refactored to the async event loop by
  [c01b2ee0](https://github.com/sgl-project/sglang/commit/c01b2ee0940a6395f929523d0eadbaee60800e92);
  PD disaggregation has separate prefill/decode PP loops
  (`python/sglang/srt/managers/scheduler_pp_mixin.py:286-628`).
- Routed-expert ids are relayed through PP stages so a later stage can build
  consistent MoE metadata
  (`python/sglang/srt/managers/scheduler_pp_mixin.py:1024-1190`).
- Stage tensors use `PPProxyTensors` and `send_tensor_dict`/`recv_tensor_dict`;
  proxy tensors carry residual and MoE state, not just hidden states
  (`python/sglang/srt/managers/scheduler_pp_mixin.py:1087-1190`,
  `python/sglang/srt/model_executor/forward_batch_info.py:2479-2500`).

## 10. Comparison

- vLLM pipelines inside the model runner per engine step; SGLang pipelines
  inside the scheduler event loop, interleaving request routing and results.
- vLLM moves `IntermediateTensors` plus a sampled-token broadcast; SGLang also
  moves scheduler-level requests and proxy tensors.
- vLLM defaults to the NVLink-only copy-engine transport, with NCCL as the
  fallback; SGLang uses `send_tensor_dict`/`recv_tensor_dict` plus a gloo sync
  channel.
- Remainder layers go to middle stages in vLLM, last stages in SGLang.

## 11. Configuration / Compatibility

- vLLM: `--pipeline-parallel-size` (`vllm/config/parallel.py:252`),
  `VLLM_PP_LAYER_PARTITION`, and `VLLM_PP_TRANSPORT {auto,nccl,copy_engine}`
  (`vllm/envs.py:135`). PP composes with
  TP/PCP/DCP/DP; each EP group is one PP stage's TP×PCP×DP block
  (`vllm/distributed/parallel_state.py:2410-2428`).
- SGLang: `--pp-size`, `--pp-max-micro-batch-size`,
  `--pp-async-batch-depth`, `SGLANG_PP_LAYER_PARTITION`
  (`python/sglang/srt/arg_groups/fields/parallel.py:63-75`).
- Constraints: PP requires the model to expose per-layer modules and to accept
  `PPProxyTensors`; multimodal encoders and MTP drafts need explicit PP support;
  PP should not be combined with a MoE DP width greater than one in SGLang
  (`python/sglang/srt/arg_groups/parallel_hook.py:150-166`).

## 12. Failure Modes / Diagnostics

- Symptom: hang at the first step. Cause: mismatched send/recv sequence or one
  stage skipped `send_tensor_dict`. Check that every stage uses the same tags.
- Symptom: last stage starves. Cause: `M < S` or prefill chunks too small.
  Check microbatch count vs `pp_size` and `pp_max_micro_batch_size`.
- Symptom: non-last stages diverge. Cause: sampled-token broadcast ring offset
  or a request freed between receive and consume.
- Symptom: copy-engine error. Cause: PP ranks are not all NVLink peers. Read
  the `CopyEngineUnavailable` reason and fall back to NCCL.
- Symptom: one stage OOM. Cause: embedding/LM-head imbalance; pin a partition.

## 13. Performance Evidence

- Bubble/utilization and 提交口径 numbers for named GPU/dtype/shape: 待验证; no
  pinned benchmark artifact carries the required
  `gpu/dtype/shape/metric/value/source` tuple.

## 14. Related Mechanisms

- part_of: `parallelism-composition.md`; alternative_to: `tensor-parallelism.md`
  when the model must cross nodes.
- uses: `mechanisms/communication/communication-primitives.md` (not yet written).
- conflicts_with: `expert-parallelism.md` if the EP group would span stages.
- interacts_with: `prefill-context-parallelism.md`,
  `decode-context-parallelism.md`.
- measured_by: pipeline bubble and stage hand-off metrics (not yet written).

## 15. Sources

- vLLM: `vllm/distributed/parallel_state.py`, `vllm/distributed/utils.py`,
  `vllm/model_executor/models/utils.py`, `vllm/v1/worker/gpu/pp_utils.py`,
  `vllm/v1/worker/gpu/model_runner.py`, `vllm/distributed/pp_transport/`,
  `vllm/config/parallel.py`.
- SGLang: `python/sglang/srt/managers/scheduler_pp_mixin.py`,
  `python/sglang/srt/distributed/utils.py`, `.../pp_sync_window.py`,
  `python/sglang/srt/model_executor/model_runner_components/layer_setup.py`,
  `python/sglang/srt/model_executor/forward_batch_info.py`,
  `python/sglang/srt/arg_groups/fields/parallel.py`.
- Commits are inline above; line numbers are from the pins in frontmatter.
