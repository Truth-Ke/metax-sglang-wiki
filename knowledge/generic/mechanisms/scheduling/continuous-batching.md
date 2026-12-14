---
id: mechanism.scheduling.continuous-batching
type: mechanism
domain: scheduling
family: continuous-batching
title: Continuous Batching
aliases: [in-flight batching, 连续批处理, iteration-level scheduling]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [queueing, hbm-capacity, kernel-launch]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A static batch runs until its longest sequence finishes.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Continuous Batching

## 1. Problem

A static batch runs until its longest sequence finishes. Short sequences then
hold finished KV and GPU slots while no new request enters, so
`num_running_reqs` decays between batch boundaries, `num_queue_reqs` grows, and
GPU utilization oscillates. Decode is weight-read bound, so an idle slot loses
amortization of the weight read, not just an SM.

The symptom is not "batch size is small" alone: a scheduler that keeps the
batch full but admits in the wrong order produces the same TTFT and tail-ITL
pattern. Continuous batching decouples batch membership from request lifetime.

## 2. First Principles

For one decode step with `B` sequences:

```text
T_step ~= (W_bytes + sum_i KV_i_bytes) / HBM_BW + compute_time(B)
throughput ~= B * accepted_tokens_per_seq / T_step
```

`W_bytes` is read once per step regardless of `B`, so tokens/s rises almost
linearly until the KV pool (`sum_i KV_i <= KV_capacity`) or compute saturates.
Queueing adds directly to latency: `TTFT = queue_time + prefill_time`, and ITL
includes the step time of every other request in the batch.

## 3. Mechanism

The engine schedules one iteration at a time. Each step removes finished
requests and frees their KV; forms a batch from running requests plus newly
admissible waiting requests; assigns each selected request a token count; runs
one forward; and returns unfinished requests to the running set. A request
joins and leaves at token granularity, not prompt granularity, so prefill and
decode can share a step and a partial prefill remains schedulable.

## 4. Algorithm / Dataflow
- **vLLM**: schedule RUNNING first, then WAITING, and skip the waiting pass on
  a step that preempted a running request. A partially prefilled request is
  promoted into `running`.
- **SGLang**: merge the previous prefill result into the running batch, filter
  finished requests, build a prefill batch, and run prefill first; decode runs
  only when no prefill batch was formed.

Both loops have one scheduler decision per engine step. Overlap or async
scheduling is the separate mechanism that lets the scheduler run ahead of the
GPU ([microbatch-overlap](./microbatch-overlap.md)).

## 5. Data Structures / Tensor Layout

vLLM keeps `self.running: list[Request]` and three waiting queues (plain,
KV-holding, async-KV); the plan is `num_scheduled_tokens: dict[str, int]` in
`SchedulerOutput`, and the KV manager allocates blocks per request from it.
SGLang keeps a `ScheduleBatch` with per-request rows (`reqs`, `extend_lens`,
`seq_lens`) plus `batch_is_full`; the waiting queue is reordered by policy and
the in-flight chunk is held as `chunked_reqs`. Neither materializes a fixed
`[B, T]` batch tensor in the scheduler.

## 6. Cost Model
- **Compute**: one forward over `sum(num_scheduled_tokens)` rows; decode rows
  are GEMV-like, prefill rows GEMM-like.
- **Memory**: KV for every admitted request must fit the pool; admission is
  bin packing, not a free choice of `B`.
- **Communication**: larger batches amortize TP/EP collectives per token but
  increase per-step all-to-all payloads.
- **When it helps**: heterogeneous lengths, bursty arrival, decode-heavy load
  with spare KV.
- **When it does not**: identical lengths arriving together, or KV capacity
  binding so the running set cannot grow.

## 7. When It Helps / When It Does Not

Helps while `max_num_seqs` and KV capacity are not binding. Once the KV pool
saturates, admission and eviction set throughput, not batching (see
[preemption](./preemption.md) and
[paged-kv-allocation](../kv-cache-state/paged-kv-allocation.md)). It also does
not remove head-of-line blocking inside a step: a long prefill can consume the
whole token budget unless chunking or a long-prefill cap is enabled
([chunked-prefill](./chunked-prefill.md)).

## 8. vLLM Implementation
- The scheduler is iteration-level by construction: there is no prefill/decode
  phase, only `num_computed_tokens` catching up to `num_tokens_with_spec`
  (`vllm/v1/core/sched/scheduler.py:739-746`; V1 interface introduced in
  [0c6f502](https://github.com/vllm-project/vllm/commit/0c6f5023c390075e842bb7c70bb8f5aa433c584c)).
- RUNNING is scheduled first (`vllm/v1/core/sched/scheduler.py:813-1070`);
  WAITING is admitted only when no request was preempted that step
  (`vllm/v1/core/sched/scheduler.py:1072-1073`). A partial prefill is appended
  to `running` and marked `is_prefill_chunk`
  (`vllm/v1/core/sched/scheduler.py:1658-1670`,
  `vllm/v1/core/sched/scheduler.py:1941-1951`).
- Capacity is split across `max_num_seqs` for runner sizing,
  `max_num_active_seqs` for RUNNING admission, and `max_num_scheduled_tokens`
  for issued tokens (`vllm/config/scheduler.py:47-75`,
  `vllm/v1/core/sched/scheduler.py:149-162`).
- Queue policy is FCFS or priority (`vllm/config/scheduler.py:20`,
  `vllm/config/scheduler.py:200`). FCFS is a `deque`; priority is a heap
  ordered by `(priority, arrival_time, request_id)`
  (`vllm/v1/core/sched/request_queue.py:76-199`,
  `vllm/v1/request.py:415-425`); priority scheduling was added in
  [4a0f788](https://github.com/vllm-project/vllm/commit/4a0f7888a3f0de1d460d90f43b8f3e1826b68dbb).
- Cache-aware admission reorders only the head of the FCFS waiting queue by
  deepest cached prefix above a KV threshold; it never moves blocked or
  partially computed requests (`vllm/v1/core/sched/scheduler.py:436-445`,
  `vllm/v1/core/sched/scheduler.py:2934-2972`; introduced in
  [2a777ce](https://github.com/vllm-project/vllm/commit/2a777ce26e8315fa503ac5e88b595235d1c2b928)).
- Skipped requests go to `deferred_waiting` and are re-prepended ahead of older
  skipped items, so one blocked request cannot reorder the rest of the queue
  (`vllm/v1/core/sched/scheduler.py:1078-1100`,
  `vllm/v1/core/sched/scheduler.py:268`; reworked in
  [42dbe45](https://github.com/vllm-project/vllm/commit/42dbe4578c7bbeceadc28bd8c6a3826949163f5c)).
- Iteration metrics can carry `ScheduledWorkload` / `QueuedWorkload` snapshots
  (prefill/decode context sums and variances), making batch composition
  observable per step (`vllm/v1/metrics/iteration_workload.py:17-53`,
  `vllm/v1/core/sched/scheduler.py:3599-3618`;
  [8b847d4](https://github.com/vllm-project/vllm/commit/8b847d4a22182c8b5b3cbc9576126e0e71dcad92)).

## 9. SGLang Implementation
- The normal loop receives requests, calls `get_next_batch_to_run`, runs the
  batch, and processes the result serially
  (`python/sglang/srt/managers/scheduler.py:2279-2314`); the overlap loop keeps
  the same decision but queues results one iteration behind
  (`python/sglang/srt/managers/scheduler.py:2316-2387`).
- `get_next_batch_to_run` merges the previous prefill batch, filters finished
  rows, and chooses prefill first
  (`python/sglang/srt/managers/scheduler.py:4492-4616`), with the explicit
  "Run prefill first if possible" branch at
  `python/sglang/srt/managers/scheduler.py:4602-4610`. This is the opposite
  priority order from vLLM's running-first pass.
- The waiting queue is reordered once per prefill pass by the active policy
  (`python/sglang/srt/managers/scheduler.py:4831-4842`); the prefill adder
  admits in that order
  (`python/sglang/srt/managers/schedule_policy.py:281-418`).
- Running-batch maintenance filters rows that finished in flight, checks decode
  memory, retracts if needed, and prepares decode tensors
  (`python/sglang/srt/managers/scheduler.py:5406-5502`); retraction is covered
  in [preemption](./preemption.md).
- Capacity comes from `max_running_requests`, `max_queued_requests`, and the
  running-batch row count; `batch_is_full` suppresses new prefill without
  stopping decode (`python/sglang/srt/arg_groups/fields/schedule.py:32-45`,
  `python/sglang/srt/managers/schedule_batch.py:415`,
  `python/sglang/srt/managers/scheduler.py:4808-4827`).
- Under DP attention the prefill/decode choice is synchronized across ranks by
  `maybe_prepare_mlp_sync_batch`
  (`python/sglang/srt/managers/scheduler.py:4588-4619`).
- `ScheduleBatch.filter_batch` and `merge_batch` implement request eviction and
  the prefill-to-running merge without rebuilding the batch
  (`python/sglang/srt/managers/schedule_batch.py:1790-1910`).

## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| Order per step | RUNNING first, then WAITING | Prefill first, decode only if no prefill |
| Partial prefill | promoted into `running` | held as `chunked_reqs` |
| Default queue policy | FCFS | FCFS (plus cache- and tail-aware policies) |
| Admission reorder | cache-aware head window, FCFS only | full queue reorder by selected policy |
| Capacity knobs | `max_num_seqs`, `max_num_active_seqs`, `max_num_scheduled_tokens` | `max_running_requests`, `max_queued_requests`, row budget |

vLLM protects decode ITL and admits new prefills later; SGLang protects TTFT
and lets decode wait behind a prefill batch unless `--prefill-decode-interval`
or the prefill delayer holds prefill back.

## 11. Configuration / Compatibility
- vLLM: `--max-num-seqs`, `--max-num-batched-tokens`, `--max-num-active-seqs`,
  `--max-num-queued-reqs`, `--max-num-queued-tokens`,
  `--scheduling-policy {fcfs,priority}` (`vllm/config/scheduler.py:47-75`,
  `vllm/config/scheduler.py:123-164`, `vllm/config/scheduler.py:200`).
- SGLang: `--max-running-requests`, `--max-queued-requests`,
  `--schedule-policy`, `--max-prefill-tokens`, `--chunked-prefill-size`
  (`python/sglang/srt/arg_groups/fields/schedule.py:32-64`,
  `python/sglang/srt/arg_groups/fields/schedule.py:96-114`).
- Both require KV for all running requests. Neither schedules by deadline, so
  SLO admission is separate ([slo-aware-scheduling](./slo-aware-scheduling.md)).

## 12. Failure Modes / Diagnostics
- **Running batch collapses while waiting grows** -> KV capacity or
  `max_num_seqs` binding; check `kv_cache_usage` / `token_usage`, then
  preemption counters.
- **Queue grows but KV usage is low** -> row slots, LoRA budget, encoder cache,
  or a deferred request; inspect `num_requests_waiting_by_reason` (vLLM) or the
  priority queue breakdown (SGLang).
- **New requests starve behind a long prompt** -> chunked prefill or
  long-prefill cap disabled, or a longest-prefix/longest-output policy.
- **Throughput drops after enabling priority** -> inversion at the preemption
  threshold; see [scheduling-policies](./scheduling-policies.md).

## 13. Performance Evidence

No measured throughput or latency number for continuous batching is recorded
in either pinned repository; all quantitative claims here are 待验证. The
workload-snapshot feature is observability-only
([8b847d4](https://github.com/vllm-project/vllm/commit/8b847d4a22182c8b5b3cbc9576126e0e71dcad92)).
vLLM async scheduling claims +1.5% throughput in its commit message
([711edaf](https://github.com/vllm-project/vllm/commit/711edaf0d089a15df5fa2b99248c516e53929bd2));
that is 提交口径, has no gpu/dtype/shape, and is not used as evidence here.

## 14. Related Mechanisms
- `uses` [Scheduling Policies](./scheduling-policies.md) — queue order decides
  which waiting requests fill the batch.
- `requires` [Paged KV Allocation](../kv-cache-state/paged-kv-allocation.md) —
  admission needs a per-request block allocator.
- `uses` [Chunked Prefill](./chunked-prefill.md) — stops one long prompt from
  consuming a whole step.
- `failure_mode` [Preemption](./preemption.md) — KV pressure evicts running
  requests and re-forms the batch.
- `measured_by` [End-to-end Metrics](../observability/end-to-end-metrics.md) —
  running/waiting counts and queue time show whether batching works.
- `alternative_to` static batching (baseline, no separate page).

## 15. Sources
- vLLM: `vllm/v1/core/sched/scheduler.py`,
  `vllm/v1/core/sched/request_queue.py`, `vllm/config/scheduler.py`,
  `vllm/v1/metrics/iteration_workload.py`.
- SGLang: `python/sglang/srt/managers/scheduler.py`,
  `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/managers/schedule_batch.py`,
  `python/sglang/srt/arg_groups/fields/schedule.py`.
- Commits: vLLM
  [0c6f502](https://github.com/vllm-project/vllm/commit/0c6f5023c390075e842bb7c70bb8f5aa433c584c),
  [4a0f788](https://github.com/vllm-project/vllm/commit/4a0f7888a3f0de1d460d90f43b8f3e1826b68dbb),
  [42dbe45](https://github.com/vllm-project/vllm/commit/42dbe4578c7bbeceadc28bd8c6a3826949163f5c),
  [2a777ce](https://github.com/vllm-project/vllm/commit/2a777ce26e8315fa503ac5e88b595235d1c2b928),
  [8b847d4](https://github.com/vllm-project/vllm/commit/8b847d4a22182c8b5b3cbc9576126e0e71dcad92).