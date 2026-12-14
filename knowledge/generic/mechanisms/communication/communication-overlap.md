---
id: mechanism.communication.overlap
type: mechanism
domain: communication
family: communication-overlap
title: Communication/Compute Overlap
aliases: [DBO, TBO, SBO, dual batch overlap, two batch overlap, single batch overlap]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [network, synchronization, kernel-launch]
scope: [gpu, rank-group, engine]
model_patterns: [dense, moe, mla]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A step costs `compute + communication` when the collective is on the critical path, and `max(compute, communication)` when it is not.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Communication/Compute Overlap

## 1. Problem

A step costs `compute + communication` when the collective is on the critical
path, and `max(compute, communication)` when it is not. The operator symptom is
a step time that equals the sum of kernel time and NCCL time in a profile, or a
decode loop whose GPU is idle while all-reduce/all-to-all is in flight. Async
submission alone is not overlap: the test is whether communication has left the
critical path and whether it slowed compute by competing for SMs or HBM.

## 2. First Principles

For a step with compute `C` and communication `K`:

- No overlap: `T = C + K`.
- Perfect overlap: `T = max(C, K)`, bounded by the slower side.
- Real overlap: `T = max(C · (1 + c_sm), K) + ε`, where `c_sm` is the slowdown
  from sharing SMs/links and `ε` is the hand-off latency.

Overlap pays only when `C` and `K` are comparable. If `K ≫ C`, communication is
still the critical path and the right lever is bytes or algorithm, not overlap.
If `C ≫ K`, the communication is already cheap; overlap saves little. The
hand-off itself costs an event record plus a stream wait, which matters at
decode-step granularity.

## 3. Mechanism

Split one scheduling step into at least two independent work units (microbatches)
or split the model into layers, then run unit A's communication while unit B
computes. The invariant is that the two units must not share mutable state:
separate KV regions, separate activation buffers, separate sampler state, and a
consistent ordering when they rejoin. The implementation is a pair of CUDA
streams (compute and communication) plus events, driven by two CPU threads that
hand off at every collective.

A second, orthogonal form is **intra-unit** overlap: the communication for layer
`l` is issued asynchronously and consumed at layer `l+1`, or fused into a kernel
at the layer boundary. A third form is **background transfer with a gate**:
bulk KV/H2D copies run in chunks that can be paused at a chunk boundary so a
latency-critical op is not stuck behind them.

## 4. Algorithm / Dataflow

Two-microbatch (DBO/TBO):

1. Split the scheduled batch into two microbatches by token count.
2. Microbatch A enters compute stream A; at its first collective, thread A
   records a compute-done event and yields.
3. Microbatch B enters compute stream B; its collective launches on the
   communication stream, which waits on A's event.
4. Thread A resumes when its communication-done event fires, continuing A's
   compute while B's communication runs.
5. Repeat at every collective; rejoin before sampling/output.

Intra-unit (SBO / layer boundary):

1. Issue dispatch asynchronously (`dispatch_a`), do local work, then wait
   (`dispatch_b`); expert GEMM; issue combine asynchronously (`combine_a`), do
   the next layer's independent work, then wait (`combine_b`).
2. Or fuse the collective with the epilogue at the layer boundary so the
   reduced tensor is consumed without a second HBM pass.

## 5. Data Structures / Tensor Layout

- vLLM `UBatchContext`: `id`, `comm_stream`, `compute_stream`, `forward_context`,
  `ready_barrier`, CPU events, GPU `comm_done`/`compute_done` events, token
  offset. `vllm/v1/worker/ubatching.py:21-52`
- vLLM config: `enable_dbo`, `ubatch_size`, `dbo_decode_token_threshold` (32),
  `dbo_prefill_token_threshold` (512), `dbo_schedule`.
  `vllm/config/parallel.py:399-420`
- SGLang TBO splits by `tbo_token_distribution_threshold` (default 0.48) and
  can fall back to two-chunk overlap. `python/sglang/srt/arg_groups/fields/exec_.py:1248-1262`
- SGLang gated transfer: one pause word per link in pinned, device-mapped host
  memory; chunks alternate between two streams and wait on an event of the
  previous chunk. `python/sglang/srt/distributed/device_communicators/gated_transfer.py:1-60`

## 6. Cost Model

- Compute: unchanged work, but SMs are shared with communication kernels if the
  collective is SM-based (custom all-reduce, DeepEP kernels).
- Memory: two microbatches double activation/workspace residency; the KV pool
  must hold both.
- Communication: same bytes, but spread over the step; the per-step
  synchronization becomes two events instead of one collective wait.
- When it helps: `K/C ∈ [0.5, 2]` and the collective is not SM-saturating.
- When it does not: `K ≫ C`, a single-request decode batch too small to split,
  or a collective that already uses all SMs and starves compute.

## 7. When It Helps / When It Does Not

- Helps: MoE decode/prefill where dispatch/combine is comparable to expert
  GEMM; PP where a copy-engine hand-off runs on a side stream; TP all-reduce in
  pure-TP decode once the batch is large enough to split.
- Does not help: batch below the split threshold (vLLM requires at least one
  token per microbatch; SGLang requires a non-degenerate split); groups whose
  collective is much slower than compute.

## 8. vLLM Implementation

- DBO introduces two microbatches, each with a compute stream and a shared comm
  stream, hand-off at every collective.
  [567939953b7](https://github.com/vllm-project/vllm/commit/567939953b7a9cb0ded6bf0bb21a76917b8fed97)
  `vllm/v1/worker/ubatching.py:21-160`
- The TP all-reduce is the hand-off point: launch on the comm stream, yield the
  compute thread, resume on a compute event.
  `vllm/distributed/parallel_state.py:753-771`
- DBO is opt-in (`--enable-dbo` default false). When enabled, the schedule
  defaults to `all-reduce-overlap` for pure TP (TP > 1, DP = 1, EP off) and to
  `dispatch-combine-overlap` everywhere else.
  [5e51c0ca104](https://github.com/vllm-project/vllm/commit/5e51c0ca1041168de7aa9e096982aebaeebabd38)
  `vllm/config/parallel.py:399-420`, `:1404-1418`
- DBO was extended to speculative decoding and DCP; both change what state must
  be private per microbatch.
  [cdd2750cd5e](https://github.com/vllm-project/vllm/commit/cdd2750cd5e7d90849282a16bc46c21bbc58bcbd)
  `vllm/v1/worker/gpu/ubatch_utils.py:1-60`
- DeepEP high-throughput buffers must stay alive across DBO streams; the fix is
  a correctness prerequisite for overlapping dispatch/combine.
  [36e0ae2df28](https://github.com/vllm-project/vllm/commit/36e0ae2df2882de8027bb484da9179c10646ccee)
  `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ht.py:30-80`
- PP transport defaults to `VLLM_PP_TRANSPORT=auto`, which selects the CUDA
  copy-engine transport when every rank can (NCCL otherwise; ROCm keeps NCCL):
  sender packs, peer-copies, writes `full=N`; receiver waits `full>=N` and
  copies into persistent tensors. Neither SMs nor the CPU wait on the transfer.
  [ce896d69cc8](https://github.com/vllm-project/vllm/commit/ce896d69cc80bfd8393d457629cfbc3a9427979d)
  `vllm/distributed/pp_transport/copy_engine.py:1-45`,
  `vllm/envs.py:1262-1270`
- KV transfers are polled between model steps rather than blocking a step, so
  a finished remote load is picked up at the next scheduling point.
  [9fe4317d5d3](https://github.com/vllm-project/vllm/commit/9fe4317d5d3392f0d3a0bb214e571a28aa5a1bcd)
  `vllm/v1/worker/gpu/kv_connector.py:255-303`

## 9. SGLang Implementation

- TBO launches two batches and overlaps one batch's communication with the
  other's compute; the split falls back to two chunks when the token
  distribution is too skewed. TBO and SBO are both opt-in
  (`--enable-two-batch-overlap`, `--enable-single-batch-overlap` default false).
  [0d477880257](https://github.com/sgl-project/sglang/commit/0d4778802576cb81add26aa4c8787a589e0d0076)
  `python/sglang/srt/arg_groups/fields/exec_.py:1248-1262`
- SBO overlaps communication and compute inside one batch, starting with MoE
  dispatch/combine; it is the within-batch hook path, while TBO remains the
  two-batch path.
  [20aad5b5abc](https://github.com/sgl-project/sglang/commit/20aad5b5abcad8179563161aedefcdb152c4b70a)
  `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:367-437`
- SBO overlaps shared experts with DeepEP in two forms: on non-Blackwell the
  dispatch runs in one stream beside shared-expert compute
  (`enable_dispatch_shared_one_stream_overlap`), and on Blackwell shared experts
  run in the pre-combine hook under a two-stream combine overlap
  (`enable_combine_shared_two_stream_overlap`).
  [6ea491e4392](https://github.com/sgl-project/sglang/commit/6ea491e4392d8cb4bcf38c21430eef594ed62eb6)
  `python/sglang/srt/batch_overlap/single_batch_overlap.py:42-59`,
  `python/sglang/srt/models/deepseek_v2.py:1722-1758`
- Layer boundaries fuse TP all-reduce with residual add and RMSNorm on the push
  plane, removing a full read/write of the reduced tensor.
  [d558ac2f3e7](https://github.com/sgl-project/sglang/commit/d558ac2f3e7a59a876bbce4687fa49334de777fa)
  `python/sglang/srt/layers/layer_boundary/fusions/custom_all_reduce_fusion.py:1-8`
- Gated background transfers chunk a bulk copy and pause at chunk boundaries so
  a latency-critical op is not queued behind it; the pause word is written with
  `cuStreamWriteValue32` in the bracketed op's stream order.
  [3de594d86fc](https://github.com/sgl-project/sglang/commit/3de594d86fcbdca523f4ce345ab53087c422f5b1)
  `python/sglang/srt/distributed/device_communicators/gated_transfer.py:1-60`,
  `:235-242`
- Disaggregated prefill runs KV sending on a transfer worker while the next
  prefill chunk computes; the transfer queue is polled per scheduler step.
  `python/sglang/srt/disaggregation/prefill.py:1513-1673`

## 10. Comparison

vLLM's DBO is a generic two-microbatch mechanism driven by a schedule enum
(`all-reduce-overlap` vs `dispatch-combine-overlap`) and two CPU threads; SGLang
has both TBO (two batches) and SBO (within one batch), with SBO implemented in
the MoE dispatcher's `_a`/`_b` split and in layer-boundary fusion. vLLM's PP
transport defaults to `VLLM_PP_TRANSPORT=auto` (copy engine when every rank
supports it, otherwise NCCL; ROCm stays NCCL)
`vllm/envs.py:1262-1270` `vllm/distributed/pp_transport/__init__.py:59-96`;
SGLang uses gated background transfers for bulk copies and a two-stream chunk
alternation. Both must keep per-microbatch
state private, which is why speculative decoding and hybrid state interact.

## 11. Configuration / Compatibility

- vLLM: `--enable-dbo`, `--ubatch-size`, `--dbo-decode-token-threshold`,
  `--dbo-prefill-token-threshold`, `--dbo-schedule`.
  `vllm/config/parallel.py:399-420`
- vLLM: `all-reduce-overlap` requires TP > 1, DP = 1, and EP off; otherwise
  validation rejects the schedule.
  `vllm/config/parallel.py:1404-1418`
- SGLang: `--enable-two-batch-overlap`, `--enable-single-batch-overlap`,
  `--tbo-token-distribution-threshold`.
  `python/sglang/srt/arg_groups/fields/exec_.py:1248-1262`
- SGLang: `SGLANG_GATED_TRANSFER_WATCHDOG_MS` bounds a paused transfer.
  `python/sglang/srt/environ.py:952`
- Constraint: vLLM requires at least one token per microbatch, so min decode
  and prefill thresholds must be ≥ the microbatch count.
  `vllm/config/parallel.py:1392-1400`

## 12. Failure Modes / Diagnostics

- Step time equals compute plus collective: check that the collective actually
  launched on the comm stream and that the compute thread yielded, not merely
  that the call was async. `vllm/v1/worker/ubatching.py:157-205`
- Correctness drift after enabling DBO: check per-microbatch KV/state privacy;
  speculative decoding and DCP changed this contract.
  [cdd2750cd5e](https://github.com/vllm-project/vllm/commit/cdd2750cd5e7d90849282a16bc46c21bbc58bcbd)
- SBO crash or wrong expert rows after a platform/config change: confirm which
  overlap variant is active — one-stream dispatch on non-Blackwell, two-stream
  combine on Blackwell — and whether
  `SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO` moved shared-expert
  compute out of SBO.
  [6ea491e4392](https://github.com/sgl-project/sglang/commit/6ea491e4392d8cb4bcf38c21430eef594ed62eb6)
  `python/sglang/srt/batch_overlap/single_batch_overlap.py:42-59`
- Background transfer starves a latency-critical op: check that the gate is
  armed for the right link and that chunks are small enough for the pause to
  land. `python/sglang/srt/distributed/device_communicators/gated_transfer.py:1-30`

## 13. Performance Evidence

- vLLM's DBO commit states no measured speedup. gpu/dtype/shape: 未注明;
  metric/value: 待验证; source:
  [567939953b7](https://github.com/vllm-project/vllm/commit/567939953b7a9cb0ded6bf0bb21a76917b8fed97)
  （提交口径）。
- SGLang's TBO/SBO commits likewise state no measured number; SGLang docs only
  claim overlap exists. gpu: 未注明; dtype: 未注明; shape: 未注明; metric:
  待验证; value: 待验证; source:
  `python/sglang/srt/arg_groups/fields/exec_.py:1248-1262`。
- 端到端收益：待验证（本次未运行 benchmark；需要 profile 证明通信离开关键路径）。

## 14. Related Mechanisms

- requires: [Collective Algorithms](collective-algorithms.md),
  [Interconnect and Network](interconnect-network.md)
- extends: [Microbatch and Overlap](../scheduling/microbatch-overlap.md)
- alternative_to: [Chunked Prefill](../scheduling/chunked-prefill.md)
  （切分请求 vs 切分批次以获得重叠窗口）
- measured_by: [Communication Metrics](../observability/communication-metrics.md)
- failure_mode: [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)

## 15. Sources

- vLLM: `vllm/v1/worker/ubatching.py`, `vllm/config/parallel.py`,
  `vllm/distributed/parallel_state.py`, `vllm/distributed/pp_transport/copy_engine.py`.
- SGLang: `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`,
  `python/sglang/srt/distributed/device_communicators/gated_transfer.py`,
  `python/sglang/srt/layers/layer_boundary/boundary.py`. Commits inline.
