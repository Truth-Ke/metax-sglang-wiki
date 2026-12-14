---
id: mechanism.scheduling.microbatch
type: mechanism
domain: scheduling
family: microbatch
title: Microbatch and Overlap
aliases: [async scheduling, dual batch overlap, DBO, TBO, SBO, overlap scheduler, 微批重叠]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [cpu, kernel-launch, network, synchronization]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A synchronous engine alternates: the CPU schedules, the GPU executes, the CPU processes the result, then schedules again.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Microbatch and Overlap
## 1. Problem

A synchronous engine alternates: the CPU schedules, the GPU executes, the CPU
processes the result, then schedules again. At low batch size the GPU goes idle
during host work, and at high TP/EP degree the all-to-all wait leaves compute
idle inside a step. The operator sees a gap between kernel durations in a
profiler trace and a step rate below what the kernels imply.

This page covers two distinct overlaps: **scheduler/GPU overlap** (host runs
ahead while the GPU executes step N) and **microbatch overlap** (one batch is
split so communication of one half overlaps compute of the other).
## 2. First Principles

For a step with host time `T_cpu` and device time `T_gpu`:

```text
sync step rate     = 1 / (T_cpu + T_gpu)
overlapped rate    = 1 / max(T_cpu, T_gpu)
```

The gain is bounded by `T_cpu / T_gpu`; overlap cannot help a GPU-bound step.
For microbatches, if communication `T_comm` and compute `T_comp` can be issued
concurrently, two halves give `max(T_comm, T_comp)` instead of `T_comm + T_comp`,
provided the halves are independent and the collectives are ordered.
## 3. Mechanism
- **Host/GPU overlap**: the scheduler predicts step `N+1` before step `N`'s
  sampled tokens return, using placeholders for the not-yet-known outputs. The
  worker splits forward and sampling so the CPU can proceed after the forward.
- **Microbatch overlap**: split one batch into two sub-batches; run one while
  the other's communication is in flight, synchronizing at declared yield
  points. In MoE this overlaps dispatch/combine with expert compute; in TP it
  overlaps all-reduce with compute.

Both need a consistency rule: in-flight placeholders or microbatch state must
be reconciled before the next scheduling decision.
## 4. Algorithm / Dataflow

Host overlap: schedule step N -> launch forward -> (GPU runs) -> CPU processes
step N-1 result -> schedule N+1 -> sample N -> reconcile. The scheduler adds
one placeholder per expected output token, then decrements it when the real
token arrives.

Microbatch: split the batch (by token midpoint or request boundary) -> build
per-half attention metadata -> run half A until a yield point -> run half B ->
swap at each yield -> join and merge outputs.
## 5. Data Structures / Tensor Layout
- vLLM: `Request.num_output_placeholders` tracks in-flight tokens;
  `AsyncScheduler` sets `spec_token_ids = [-1] * n` as placeholders; the V2
  runner keeps `execute_model_state` between `execute_model` and
  `sample_tokens`.
- SGLang: the overlap loop keeps a `result_queue` of `(batch.copy(), result)`
  pairs, a `FutureMap` for relayed tensors, and TBO splits sequences into two
  children with their own masks and token counts.
## 6. Cost Model
- **Compute**: overlap does not reduce FLOPs; it removes idle gaps.
- **Memory**: placeholders reserve KV/slots for outputs not yet known; deeper
  async depth increases in-flight state.
- **Communication**: microbatch overlap needs twice the collective concurrency
  but the same bytes; it can increase congestion if the fabric is saturated.
- **When it helps**: small decode batches (host-bound), long host output
  processing, MoE/TP collectives larger than the compute between them.
- **When it does not**: GPU-bound large batches, or a fabric already saturated
  so concurrent collectives serialize.
## 7. When It Helps / When It Does Not

Host overlap pays when `T_cpu` is a significant fraction of `T_gpu`: low batch
decode, speculative decoding with many draft tokens, structured output, and
multi-node collectives. It is disabled or loses when host work is already
small. Microbatch overlap pays when communication and compute are comparable;
with a fast fabric and small MoE it adds synchronization overhead. Both are
sensitive to CUDA graphs: a split batch needs a captured graph per half or runs
eager.
## 8. vLLM Implementation
- Async scheduling is selected when `async_scheduling` is true; the default is
  auto-enabled unless the executor, pooling model, or ROCm DeepEP DBO path is
  incompatible (`vllm/config/scheduler.py:275-286`,
  `vllm/config/scheduler.py:305-310`,
  `vllm/config/vllm.py:1794-1841`). It was introduced in
  [d4d3094](https://github.com/vllm-project/vllm/commit/d4d309409f2396e68e4b5a67ede194913502388b).
- `AsyncScheduler._update_after_schedule` adds one placeholder per sampled token
  plus one per draft token, and sets `next_decode_eligible_step` by the PP
  stagger (`vllm/v1/core/sched/async_scheduler.py:10-62`). Depth is
  configurable through `async_scheduling_depth` (default 2)
  (`vllm/config/scheduler.py:280-286`;
  [949de05](https://github.com/vllm-project/vllm/commit/949de0581ae886c12dfc9b10910f4123b60847d5)).
- The model runner splits the step: `execute_model` runs the forward and stores
  state, `sample_tokens` finishes sampling and returns an async output
  (`vllm/v1/worker/gpu/model_runner.py:1865-1885`,
  `vllm/v1/worker/gpu/model_runner.py:2279-2300`).
- The scheduler subtracts placeholders from the frontier before scheduling the
  next step and reconciles them in `_update_request_with_output` (called from
  `update_from_output` at `vllm/v1/core/sched/scheduler.py:2566`)
  (`vllm/v1/core/sched/scheduler.py:840-862`,
  `vllm/v1/core/sched/scheduler.py:3040-3052`).
- PP microbatching caps the prefill budget at
  `uncached_backlog / pp_size` (at least `pp_microbatch_min_tokens`) plus
  running decode tokens, so a light prefill load fills every stage
  (`vllm/v1/core/sched/pp_utils.py:14-73`,
  `vllm/v1/core/sched/scheduler.py:768-769`,
  `vllm/config/scheduler.py:118-122`;
  [249e652](https://github.com/vllm-project/vllm/commit/249e652909228b61bba2c409ca5ae6c84d236783)).
- DBO splits a batch into two ubatches and ping-pongs at MoE yield points or TP
  all-reduces. `--dbo-schedule` defaults to `dispatch-combine-overlap`, or
  `all-reduce-overlap` when tensor parallelism runs on one DP rank without
  expert parallelism (`vllm/config/parallel.py:415-419`). Config:
  `--enable-dbo`, `--dbo-schedule`,
  `--dbo-decode-token-threshold` (32), `--dbo-prefill-token-threshold` (512)
  (`vllm/config/parallel.py:399-415`; design in
  [c50901f](https://github.com/vllm-project/vllm/commit/c50901f3b96418c600d4dc20188360cd7a7b1145); introduced in
  [5679399](https://github.com/vllm-project/vllm/commit/567939953b7a9cb0ded6bf0bb21a76917b8fed97)).
- DBO splits at the midpoint of the DP-padded token count, runs one UBatch
  thread per half, and merges outputs; `UBatchContext.dbo_yield` swaps threads
  at declared boundaries (`vllm/v1/worker/gpu/ubatch_utils.py:308-520`,
  `vllm/v1/worker/ubatching.py:21-221`;
  [3f41d10](https://github.com/vllm-project/vllm/commit/3f41d102c5b8636f7206a5fd5949dd8ae0b30a0d)).
- DBO restrictions: no LoRA, PP, PCP, multimodal (except all-reduce-overlap),
  encoder-decoder or hybrid models; CUDA graphs must be Full or disabled
  ([aac1b2a](https://github.com/vllm-project/vllm/commit/aac1b2a4f36e742c1f55bcb34ca9aaa5e6e02592)).
  `vllm/config/parallel.py:399-415` only defines the DBO switches and
  thresholds, not these restrictions. Async scheduling is rejected with ROCm DeepEP
  high-throughput DBO (`vllm/config/vllm.py:1801-1816`).
## 9. SGLang Implementation
- The overlap loop launches a forward, records `(batch.copy(), future_result)`
  in `result_queue`, and processes the previous batch's result while the GPU
  runs (`python/sglang/srt/managers/scheduler.py:2316-2387`). The design dates
  to [9116b28](https://github.com/sgl-project/sglang/commit/9116b2896fb9b6ae8510f48ce5f12f012b64483f).
- Before the next forward, `record_batch_in_overlap` pins the batch and a field
  snapshot for two iterations so GPU tensors survive the caching allocator
  (`python/sglang/srt/managers/scheduler.py:5497-5517`).
- `_forward_isolation` snapshots `ScheduleBatch` fields and substitutes
  `sampling_info`, then restores them after the forward so overlap-side
  mutations do not reach the scheduler
  (`python/sglang/srt/managers/scheduler.py:5519-5575`).
- A write-after-read barrier fences result processing behind the forward's
  shared reads (`python/sglang/srt/managers/scheduler.py:2255-2266`;
  [163b970](https://github.com/sgl-project/sglang/commit/163b97012707d712e141e7ee486b72e2b0d8e60d),
  [106d293](https://github.com/sgl-project/sglang/commit/106d2930a6c57fb2ad8960c149a4f256f822f3f9)).
- The D2H result copy can be issued asynchronously and overlapped with the next
  forward ([8e1988b](https://github.com/sgl-project/sglang/commit/8e1988b746f7ee3072ea2b0199efb01d8273c2eb)).
- Overlap is controlled by `--disable-overlap-schedule`
  (`python/sglang/srt/arg_groups/fields/schedule.py:230-235`).
- TBO splits a batch into two microbatches so DeepEP dispatch/combine of one
  overlaps expert compute of the other. Entry points are
  `TboForwardBatchPreparer.prepare_raw` and `model_forward_stages`
  (`python/sglang/srt/batch_overlap/two_batch_overlap.py:504-600`,
  `python/sglang/srt/batch_overlap/two_batch_overlap.py:954-1017`); the DeepEP
  dispatcher is `MaybeTboDeepEPDispatcher` at
  `python/sglang/srt/batch_overlap/two_batch_overlap.py:1162-1214`.
  Config: `--enable-two-batch-overlap`, `--tbo-token-distribution-threshold`
  (`python/sglang/srt/arg_groups/fields/exec_.py:1248-1258`).
- TBO split layout is chosen once and layers run on declared boundaries
  ([9cd6616](https://github.com/sgl-project/sglang/commit/9cd6616c24c41a6e7b28d1d50be7363a5b0b330f),
  [deaa7f1](https://github.com/sgl-project/sglang/commit/deaa7f14634e66800ae6949acd46a3c51415918f));
  a residual-merge bug was fixed in
  [b2402cc](https://github.com/sgl-project/sglang/commit/b2402ccad63a2f5313f770d46156676ff20ae30e).
- SBO (`--enable-single-batch-overlap`) overlaps communication with compute
  inside one microbatch: `SboFlags` and `compute_overlap_args` select
  combine/down-GEMM streams and shared-expert overlap
  (`python/sglang/srt/batch_overlap/single_batch_overlap.py:28-81`,
  `python/sglang/srt/arg_groups/fields/exec_.py:1252-1254`).
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| Host/GPU overlap | async scheduler + execute/sample split, default on | overlap scheduler, default on |
| In-flight state | output placeholders per request | `result_queue` + `FutureMap` |
| PP microbatch | token-budget cap per stage (`vllm/v1/core/sched/pp_utils.py:14-73`) | PP event loop microbatches per stage (`python/sglang/srt/managers/scheduler_pp_mixin.py:160`) |
| MoE communication overlap | DBO (two ubatches) | TBO (two microbatches) + SBO |
| Split point | DP-padded token midpoint or request boundary | token distribution threshold, extend-seq split |
| CUDA graph | Full graph or eager for DBO ([aac1b2a](https://github.com/vllm-project/vllm/commit/aac1b2a4f36e742c1f55bcb34ca9aaa5e6e02592)) | TBO-aware decode graph runner (`python/sglang/srt/model_executor/runner/decode_cuda_graph_runner.py:363`) |
## 11. Configuration / Compatibility
- vLLM: `--async-scheduling`, `--async-scheduling-depth`,
  `--pp-microbatch-min-tokens`, `--enable-dbo`, `--dbo-schedule`,
  `--dbo-decode-token-threshold`, `--dbo-prefill-token-threshold`
  (`vllm/config/scheduler.py:275-286`, `vllm/config/scheduler.py:118-122`,
  `vllm/config/parallel.py:399-415`).
- SGLang: `--disable-overlap-schedule`, `--enable-two-batch-overlap`,
  `--enable-single-batch-overlap`,
  `--tbo-token-distribution-threshold`
  (`python/sglang/srt/arg_groups/fields/schedule.py:230-243`,
  `python/sglang/srt/arg_groups/fields/exec_.py:1248-1258`).
- Both require scheduler/worker state consistency; enabling overlap with
  speculative decoding, structured output, or KV connectors has additional
  reconciliation paths.
## 12. Failure Modes / Diagnostics
- **No gain from overlap** -> the step is GPU-bound; compare `T_cpu` and
  `T_gpu` from a trace.
- **Incorrect tokens after enabling async** -> placeholder reconciliation bug;
  check spec/structured-output paths.
- **DBO accuracy corruption** -> unsupported combination (LoRA, PP, multimodal,
  ROCm DeepEP DBO).
- **Overlap loop stalls** -> result queue or WAR barrier; check `result_queue`
  depth and forward stream events.
- **TBO hang or wrong residual** -> split boundary mismatch; compare per-half
  sequence metadata.
## 13. Performance Evidence

No measured overlap gain exists in either pinned repository with
gpu/dtype/shape. vLLM's async+spec commit claims +1.5% throughput
([711edaf](https://github.com/vllm-project/vllm/commit/711edaf0d089a15df5fa2b99248c516e53929bd2)),
which is 提交口径. All other overlap claims, including DBO/TBO, are 待验证.
## 14. Related Mechanisms
- `extends` [Continuous Batching](./continuous-batching.md) — overlap changes
  when the next batch is decided, not how it is formed.
- `requires` [CUDA Graph](../graph-compile/cuda-graph.md) for a graph-replayed
  split batch; otherwise each half runs eager.
- `uses` [Communication/Compute Overlap](../communication/communication-overlap.md)
  — DBO/TBO are MoE-specific instances.
- `conflicts_with` [Chunked Prefill](./chunked-prefill.md) in async paths:
  placeholders and chunk frontiers must be reconciled.
- `measured_by` [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md)
  — iteration elapsed time and kernel gaps show whether overlap works.
## 15. Sources
- vLLM: `vllm/v1/core/sched/async_scheduler.py`,
  `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/sched/pp_utils.py`,
  `vllm/v1/worker/gpu/model_runner.py`, `vllm/v1/worker/ubatching.py`,
  `vllm/config/scheduler.py`, `vllm/config/parallel.py`.
- SGLang: `python/sglang/srt/managers/scheduler.py`,
  `python/sglang/srt/batch_overlap/two_batch_overlap.py`,
  `python/sglang/srt/batch_overlap/single_batch_overlap.py`.
- Commits: vLLM
  [d4d3094](https://github.com/vllm-project/vllm/commit/d4d309409f2396e68e4b5a67ede194913502388b),
  [949de05](https://github.com/vllm-project/vllm/commit/949de0581ae886c12dfc9b10910f4123b60847d5),
  [249e652](https://github.com/vllm-project/vllm/commit/249e652909228b61bba2c409ca5ae6c84d236783),
  [5679399](https://github.com/vllm-project/vllm/commit/567939953b7a9cb0ded6bf0bb21a76917b8fed97);
  SGLang
  [9116b28](https://github.com/sgl-project/sglang/commit/9116b2896fb9b6ae8510f48ce5f12f012b64483f),
  [163b970](https://github.com/sgl-project/sglang/commit/163b97012707d712e141e7ee486b72e2b0d8e60d),
  [9cd6616](https://github.com/sgl-project/sglang/commit/9cd6616c24c41a6e7b28d1d50be7363a5b0b330f),
  [b2402cc](https://github.com/sgl-project/sglang/commit/b2402ccad63a2f5313f770d46156676ff20ae30e).
