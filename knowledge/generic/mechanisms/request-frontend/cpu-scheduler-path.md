---
id: mechanism.request-frontend.cpu-path
type: mechanism
domain: request-frontend
family: cpu-path
title: CPU Scheduler Critical Path
aliases: [scheduler overhead, async scheduling, overlap scheduling, CPU-bound serving]
frameworks: [vllm, sglang]
phases: [decode, cross-phase, frontend]
bottlenecks: [cpu, kernel-launch, synchronization, queueing]
scope: [frontend, engine, gpu]
model_patterns: [dense, moe, hybrid]
priority: P1
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An operator sees GPU utilization below 100% on a small model, TPOT jitter that tracks batch composition rather than context length, and throughput that does not improve when adding GPUs.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# CPU Scheduler Critical Path

## 1. Problem

An operator sees GPU utilization below 100% on a small model, TPOT jitter that tracks batch composition rather than context length, and throughput that does not improve when adding GPUs. The GPU is waiting for the CPU: the scheduler builds a batch, launches kernels, waits for results, detokenizes, and repeats. On a fast GPU the Python scheduler and per-step metadata can cost more than the model forward, especially at TP>1, where every rank must schedule in lockstep.

## 2. First Principles

Per decode step, the engine has a CPU budget and a GPU budget:

```
t_step = max(t_cpu_schedule + t_cpu_launch, t_gpu_forward) + t_sync
```

If `t_cpu > t_gpu`, the GPU idles between steps and throughput is CPU-bound. The CPU path includes:

- scheduler policy: queue scan, prefix lookup, KV allocation;
- batch metadata construction: token indices, seq lens, slot mappings;
- IPC: serialize request/output objects between frontend, scheduler, worker;
- sampling setup, stop checks, detokenizer hand-off;
- Python interpreter and GIL contention with tokenizer/HTTP threads.

The key invariant for overlap: the scheduler may prepare step `N+1` while the GPU executes step `N`, but it must not read step `N`'s sampled tokens. Any field that depends on those tokens is a **placeholder** until the worker fills it.

## 3. Mechanism

The invariant idea is to **decouple scheduling cadence from GPU cadence** and to **move non-scheduling work off the loop**:

- Async/overlap scheduling: schedule ahead by `k` steps, using placeholders for unknown outputs; reconcile when results arrive.
- Process separation: tokenization and detokenization run in their own processes/threads, so the scheduler loop does only batch planning.
- Batch queue: keep a queue of in-flight `(scheduler_output, future)` pairs so the engine can launch the next step before consuming the previous result.
- Reduce per-step Python work: precomputed metadata, flat arrays, cached properties, and graph replay for the launch-heavy part.

The mechanism fails if the scheduler's speculative state diverges from the worker's actual state (a placeholder is consumed as a real token) or if the overlap adds a synchronization point that costs more than it hides.

## 4. Algorithm / Dataflow

1. Drain new requests from the input queue (non-blocking or bounded wait).
2. Poll finished KV transfers and request aborts.
3. Build the next batch from running + waiting requests, using the state as of the last **completed** step; allocate KV and assign placeholders for in-flight outputs.
4. Launch the model forward on the GPU stream; enqueue the result future.
5. If a batch queue is enabled, immediately loop to step 1 for the next iteration while the GPU runs.
6. When a result future completes, update request state, free/preempt as needed, sample, detokenize, and emit outputs.
7. Repeat until the engine is idle; then block on the input queue.

Synchronization points: the result-future wait, the KV-transfer completion, and the barrier before reusing a block still read by an in-flight step.

## 5. Data Structures / Tensor Layout

- vLLM `AsyncScheduler` extends `Scheduler`; it records `num_output_placeholders` and `num_output_placeholder_steps` per request and inserts draft-token placeholders for the next step. `vllm/v1/core/sched/async_scheduler.py:10-60`
- vLLM `EngineCore.batch_queue` is a `deque` with `maxlen = max_concurrent_batches`; entries are `(future, scheduler_output, exec_future)`. `vllm/v1/engine/core.py:233-245,772-855`
- vLLM `EngineCore.step` chooses `step` or `step_with_batch_queue` at construction. `vllm/v1/engine/core.py:275`
- vLLM `MPClient` runs the engine core in a separate process from the API frontend. `vllm/v1/engine/core_client.py:637`
- SGLang `result_queue` is a `deque[(ScheduleBatch, BatchResult)]` in `event_loop_overlap`; results from the previous batch are processed while the next batch is scheduled. `python/sglang/srt/managers/scheduler.py:2316-2380`
- SGLang `FutureMap` holds per-batch output token buffers and resolves overlap futures. `python/sglang/srt/managers/overlap_utils.py:309`
- SGLang `SchedulerInputBlocker` manages block/unblock barriers so the scheduler can pause input processing without spinning. `python/sglang/srt/managers/scheduler_input_blocker.py:25-133`

## 6. Cost Model

- CPU per step: `O(running_reqs + scheduled_prefill_tokens)` policy work plus `O(batch_size)` tensor construction plus IPC serialization.
- GPU per step: `max(weight_read, KV_read, compute)`; for decode it is often bandwidth-bound and roughly independent of batch until KV saturates.
- Overlap benefit: `min(t_cpu, t_gpu)` hidden per step, capped by the number of in-flight steps and by dependencies (sampled tokens, KV completion).
- When it helps: small models, short step time, TP/EP with many ranks, and high request rates where frontend CPU is the limit.
- When it does not: large models with long GPU steps, or when the overlap depth is 1 and the dependency chain is strict.

## 7. When It Helps / When It Does Not

CPU-path optimization matters when `t_cpu` approaches `t_gpu`: a 1B–8B model, decode at small context, or a GPU with a very fast forward. It matters less for a 70B+ model at long context, where the GPU step dominates. It also matters for multi-rank TP, because the slowest rank's scheduler determines the step; rank-synchronous admission and collectives can amplify CPU jitter.

## 8. vLLM Implementation

- `AsyncScheduler._update_after_schedule` reserves output placeholders and draft-token placeholders for each scheduled request; the worker fills the real ids later. `vllm/v1/core/sched/async_scheduler.py:20-60`
- `EngineCore.step_with_batch_queue` appends `(future, scheduler_output, exec_future)` to a bounded queue and pops/awaits the oldest result, letting the CPU schedule ahead while the GPU runs. `vllm/v1/engine/core.py:772-855`
- The queue length is `max_concurrent_batches`, so overlap depth is explicit and bounded; a depth of 1 degenerates to the synchronous path. `vllm/v1/engine/core.py:233-245`
- `EngineCore.step` is the synchronous path; `_process_engine_step` runs one schedule/execute/sample iteration when the queue is not used. `vllm/v1/engine/core.py:710,1928`
- The API frontend and engine core can be separate processes (`MPClient`), so tokenization/HTTP work does not share the scheduler loop. `vllm/v1/engine/core_client.py:637`
- Async scheduling depth became configurable for Model Runner V2, allowing the engine to trade memory for more CPU/GPU overlap. [949de058](https://github.com/vllm-project/vllm/commit/949de0581ae886c12dfc9b10910f4123b60847d5)
- Offline DP ranks keep their collectives aligned with async scheduling, so a rank that schedules ahead does not enter a collective at the wrong step. [4c38b653](https://github.com/vllm-project/vllm/commit/4c38b653af940bdd8e70e1e92d9ce7b114facb02)
- A resumable-request handoff race under async scheduling was fixed by reconciling request state at the handoff boundary. [2f4a9759](https://github.com/vllm-project/vllm/commit/2f4a9759014e9294b4402aeae0fc25c11b47fc7d)
- Out-of-window KV blocks are freed on the processed-token basis under async scheduling, preventing a block from being freed while an in-flight step still reads it. [cd0de48d](https://github.com/vllm-project/vllm/commit/cd0de48d0883ecb8e1ef350a99baa0c158f58e82)

## 9. SGLang Implementation

- `event_loop_overlap` keeps `last_batch` and a `result_queue`; it processes the previous batch's result after launching the current batch, hiding CPU work under the GPU forward. `python/sglang/srt/managers/scheduler.py:2316-2380`
- `should_process_last_batch_early` and `_apply_war_barrier` decide when it is safe to process results relative to the forward's shared reads. `python/sglang/srt/managers/scheduler.py:2330-2380`
- `run_batch` launches the forward; `process_batch_result` updates request state, sampling, and output after the result is available. `python/sglang/srt/managers/scheduler.py:5618,6117`
- `ingest_requests` drains the ZMQ input queue; the tokenizer manager sends tokenized requests over a PUSH socket, so tokenization is off the loop. `python/sglang/srt/managers/scheduler.py:2424`, `python/sglang/srt/managers/tokenizer_manager.py:882-895,2373`
- `FutureMap` holds the output token buffer and resolves overlap futures; the next batch's `input_ids` come from this buffer rather than a host sync. `python/sglang/srt/managers/overlap_utils.py:128-175,309`
- `SchedulerInputBlocker` provides block/unblock barriers for input processing without busy-waiting. `python/sglang/srt/managers/scheduler_input_blocker.py:25-133`
- The scheduler runs on the forward stream when it does not run ahead of forwards, removing a host-side hand-off from the critical path. [b0d8a036](https://github.com/sgl-project/sglang/commit/b0d8a0361b76ffb9f3c79f817d2ce50913f345f3)
- Decode KV destinations are published without host syncs under overlap, removing a per-step D2H/H2D round trip. [d51a1e5d](https://github.com/sgl-project/sglang/commit/d51a1e5d971892d2406441bbdd3d78a9f1c100e6)
- Scheduler stage wall time is labeled by whether the forward overlapped it, making CPU/GPU overlap measurable. [4a4dad1c](https://github.com/sgl-project/sglang/commit/4a4dad1cf119ba48627419d0689afbf1378d260d)
- Sampling masks are supported with overlap scheduling, keeping a CPU-heavy sampling feature from forcing a synchronous path. [fd7743e0](https://github.com/sgl-project/sglang/commit/fd7743e0e1725f9f24844e6f3446fcf0f9ade815)

## 10. Comparison

vLLM expresses overlap as an async scheduler plus a bounded batch queue in `EngineCore`; the scheduler inserts placeholders and the output processor reconciles them. SGLang's default is `event_loop_overlap`, with a result queue and a `FutureMap` for output tokens; `event_loop_normal` is the `--disable-overlap-schedule` fallback. vLLM's frontend/core split is optional (`InprocClient` vs `MPClient`); SGLang always separates tokenizer, scheduler, and detokenizer processes. Both must solve the same hazards: KV blocks read by in-flight steps, placeholder tokens consumed as real, and rank-synchronous collectives under schedule-ahead.

## 11. Configuration / Compatibility

- vLLM: `async_scheduling` resolves on by default; pooling models, executors without support, and the ROCm DeepEP high-throughput DBO combination disable it. `async_scheduling_depth` defaults to 2, `max_concurrent_batches` follows from them, and `stream_interval` defaults to 1. `vllm/config/scheduler.py:275-289`, `vllm/config/vllm.py:655,1813-1841`
- SGLang: overlap scheduling is on unless `--disable-overlap-schedule` is set; `--stream-interval` controls output batching; `--tokenizer-worker-num` controls tokenizer parallelism. `python/sglang/srt/arg_groups/fields/schedule.py:230`, `python/sglang/srt/arg_groups/fields/serving.py:50,258`
- Graph capture requires stable addresses; a scheduler that changes tensor addresses per step breaks CUDA graph replay and forces eager fallback.
- Speculative decoding and structured output add per-step CPU work; overlap depth must account for their placeholders.

## 12. Failure Modes / Diagnostics

- **GPU utilization gaps between steps** → CPU schedule time exceeds GPU forward; profile the scheduler and compare `t_cpu` to `t_gpu`.
- **TPOT jitter tracks request mix** → scheduler work scales with requests; check queue scan, prefix lookup, and per-request metadata.
- **Wrong output after enabling overlap** → a placeholder was consumed as a real token or a KV block was reused while in flight.
- **Collective hang at high TP** → one rank scheduled a different number of steps; check rank-synchronous admission and DP alignment.
- **Overlap makes latency worse** → the added queue depth increased KV pressure and caused preemption; reduce depth.

## 13. Performance Evidence

No measured CPU/GPU step-time split is asserted at these pins; concrete values are 待验证. Report `gpu`, model size, TP, batch, context, `t_cpu_schedule`, `t_gpu_forward`, and the overlap ratio. A claim that overlap "hides the CPU" must show GPU idle time decreasing, not just wall-clock throughput rising.

## 14. Related Mechanisms

- requires: [inference-request-lifecycle](../../concepts/inference-request-lifecycle.md)
- uses: [continuous-batching](../scheduling/continuous-batching.md)
- uses: [microbatch-overlap](../scheduling/microbatch-overlap.md)
- constrains: [cuda-graph](../graph-compile/cuda-graph.md)
- measured_by: [gpu-kernel-metrics](../observability/gpu-kernel-metrics.md)
- failure_mode: [distributed-scheduling](../scheduling/distributed-scheduling.md)

## 15. Sources

- vLLM: `vllm/v1/core/sched/async_scheduler.py`, `vllm/v1/core/sched/scheduler.py`, `vllm/v1/engine/core.py`, `vllm/v1/engine/core_client.py`, `vllm/config/scheduler.py`, `vllm/config/vllm.py`.
- SGLang: `python/sglang/srt/managers/scheduler.py`, `python/sglang/srt/managers/overlap_utils.py`, `python/sglang/srt/managers/scheduler_input_blocker.py`, `python/sglang/srt/managers/tokenizer_manager.py`, `python/sglang/srt/managers/detokenizer_manager.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
