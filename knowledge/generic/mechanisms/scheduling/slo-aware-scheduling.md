---
id: mechanism.scheduling.slo
type: mechanism
domain: scheduling
family: slo
title: SLO-aware Scheduling
aliases: [priority scheduling, deadline scheduling, 服务等级目标调度, 优先级调度]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [queueing, hbm-capacity]
scope: [engine, cluster]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A deployment has latency targets: interactive TTFT under a few hundred milliseconds, batch jobs allowed minutes.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# SLO-aware Scheduling
## 1. Problem

A deployment has latency targets: interactive TTFT under a few hundred
milliseconds, batch jobs allowed minutes. FCFS serves both from one queue, so a
batch prompt at the head inflates interactive TTFT; serving them with equal
share also wastes capacity because the batch class can absorb delay. The
operator sees the p95 TTFT of the interactive class track the arrival rate of
the batch class, and queue time, not prefill time, dominates the miss.
## 2. First Principles

For a class with target `S` and current wait `W`, slack is `S - W - E[service]`.
A scheduler that knows slack can admit the request only if its predicted
completion fits, and can preempt a running request whose deadline is far away
for one whose deadline is near. Without deadlines, priority is the static
approximation: each class gets a fixed rank, and capacity is partitioned by
that rank.

```text
admit if   queue_wait + predicted_prefill + predicted_decode <= S
priority ~ 1 / slack          (deadline-aware)
```
## 3. Mechanism

Three building blocks, in increasing information:

1. **Priority classes**: a request carries an integer; the scheduler orders by
   it and preempts lower classes when needed.
2. **Admission/backpressure**: cap queued requests or queued prompt tokens so
   the wait of the admitted set stays inside the target.
3. **Cadence control**: delay or coalesce prefill so decode and prefill do not
   interfere at a rate that violates the target.

Deadline-aware ordering (explicit EDF) is not present in either engine at the
pins; what exists is priority plus admission plus cadence.
## 4. Algorithm / Dataflow

Priority: request enters with `priority` -> waiting queue ordered by priority
then arrival -> admission in that order -> preemption of the lowest running
priority if the pool is full.

Admission: before enqueue, compare current queued requests/tokens against a
limit; reject with a retryable error if exceeded; count the rejection by reason.

Cadence: on each step, decide whether prefill is allowed; if held, only decode
runs, so interactive ITL is protected while long prompts wait.
## 5. Data Structures / Tensor Layout
- vLLM: `Request.priority` integer; priority queue heap; `SchedulerConfig`
  fields `max_num_queued_reqs`, `max_num_queued_tokens`,
  `prefill_schedule_interval`.
- SGLang: `Req.priority`, `schedule_low_priority_values_first` sign,
  `priority_scheduling_preemption_threshold`, per-priority queue counts
  (`QueueCount.by_priority`), and the `PrefillDelayer` state machine.
## 6. Cost Model
- **Compute**: priority does not reduce work; it reorders it.
- **Memory**: admission caps bound the queue, not KV; KV admission is separate.
- **Communication**: class-aware routing can pin classes to replicas, trading
  balance for isolation.
- **When it helps**: two classes with different latency tolerance, or a TTFT
  target that can be translated into a queue-depth cap.
- **When it does not**: one class, or a target that is below the service time
  even at zero queue (then only more capacity helps).
## 7. When It Helps / When It Does Not

Priority helps when classes are stable and externally defined; it does not
adapt to a request that is about to miss. Admission caps help when the target
is expressible as `target_TTFT * prefill_throughput`; they reject work early
instead of letting every request miss. Cadence control helps decode-heavy
interactive service; it hurts prefill-heavy batch throughput.
## 8. vLLM Implementation
- Priority is a request field with lower integer = earlier handling
  (`vllm/entrypoints/openai/chat_completion/protocol.py:428-438`,
  `vllm/v1/request.py:77-90`). The scheduler policy must be `priority` or a
  non-zero priority raises an error.
- The priority header is parsed into the request in
  [2217035](https://github.com/vllm-project/vllm/commit/22170354d83a8a9a845a3f50348301e007b9d81a);
  the Rust frontend honors `X-Vllm-Priority` in
  [bb94a48](https://github.com/vllm-project/vllm/commit/bb94a485b28a493a7691155be4c23a083b643688).
- Priority preemption evicts the lowest-priority running request when a
  higher-priority arrival needs blocks
  (`vllm/v1/core/sched/scheduler.py:938-944`); a self-preemption does not stop
  scheduling the higher-priority requests after it
  (`vllm/v1/core/sched/scheduler.py:1005-1017`,
  [ceb01b6](https://github.com/vllm-project/vllm/commit/ceb01b6ddf6e19510ba138f810d38dd70e665f52)).
- TTFT admission is implemented as `max_num_queued_reqs` and
  `max_num_queued_tokens`; the latter is documented as
  `target_TTFT * prefill_throughput` and counts full prompt length until the
  request leaves prefill (`vllm/config/scheduler.py:123-164`).
- The limits are enforced in the async front-end before enqueue and counted by
  reason (`vllm/v1/engine/async_llm.py:390-412`,
  `vllm/v1/metrics/loggers.py:855-870`; added in
  [dafbef1](https://github.com/vllm-project/vllm/commit/dafbef15a1c879c64ebb99427917e4ca8d5bca1e),
  rejection metric in
  [99b44c7](https://github.com/vllm-project/vllm/commit/99b44c7a4282e903edc0c4703f50d3a72f4d419b)).
- `prefill_schedule_interval` lets decode run alone for N-1 of every N steps,
  protecting interactive ITL at the cost of N-times-longer prefill
  (`vllm/config/scheduler.py:244-250`;
  [d8d9599](https://github.com/vllm-project/vllm/commit/d8d95998dcb261229369eaae28c4413268ea803d)).
- The long-prefill cap protects the token budget from one request starving
  others; its adaptive form floors the cap at a fair share
  (`vllm/config/scheduler.py:104-116`,
  `vllm/v1/core/sched/scheduler.py:797-812`;
  [6697a7d](https://github.com/vllm-project/vllm/commit/6697a7dd30ceebbe69a9d37e4012d11d40f79685)).
- There is no deadline/EDF scheduler at this pin: a search for
  `deadline`/`slo` in `vllm/v1/core/sched/` finds no request-deadline field.
  This is `unknown` as a capability, not a hidden flag.
## 9. SGLang Implementation
- Priority is enabled by `--enable-priority-scheduling`; higher integer values
  are scheduled first by default, and
  `--schedule-low-priority-values-first` flips the sign
  (`python/sglang/srt/arg_groups/fields/schedule.py:140-170`,
  `python/sglang/srt/managers/schedule_policy.py:901-911`).
- The priority threshold for preempting a running request defaults to 10: an
  arrival must exceed a victim by that difference before eviction
  (`python/sglang/srt/arg_groups/fields/schedule.py:159-162`,
  `python/sglang/srt/managers/schedule_policy.py:2510-2587`;
  [14fdd52](https://github.com/sgl-project/sglang/commit/14fdd52740fb19056ebecaf20863c0885f5ad26b)).
- `--retraction-policy priority` makes decode retraction victim order follow
  priority instead of the default length key
  (`python/sglang/srt/arg_groups/fields/schedule.py:161-177`,
  `python/sglang/srt/managers/schedule_batch.py:1521-1551`;
  [32c8973](https://github.com/sgl-project/sglang/commit/32c8973ce8a17ad6a84f2baedacaa4f8f25b3607)).
- Tail-latency policies are the non-priority route: shortest-prefill-first (with
  optional aging) and UniBoost are the pin's recommended tail controls
  (`python/sglang/srt/managers/schedule_policy.py:687-760`,
  `python/sglang/srt/managers/schedule_policy.py:963-1023`;
  `docs/docs/advanced_features/hyperparameter_tuning.mdx:95-100`;
  `docs/cookbook/autoregressive/DeepSeek/DeepSeek-V4_1.mdx:358-371`); HRRN is
  the token-aged alternative
  (`python/sglang/srt/managers/schedule_policy.py:835-868`).
- The prefill delayer is the cadence control: it delays prefill by up to
  `--prefill-delayer-max-delay-passes` (30) or
  `--prefill-delayer-max-delay-ms` (5000 fallback), with an optional queue
  trigger `--prefill-delayer-queue-min-ratio`
  (`python/sglang/srt/arg_groups/fields/schedule.py:274-341`,
  `python/sglang/srt/managers/prefill_delayer.py:185-230`;
  refactored in
  [2337b1b](https://github.com/sgl-project/sglang/commit/2337b1bbb0886ab3d106b309d82953c1ed484b82)).
  `--prefill-delayer-mode` defaults to `legacy` (slot/queue triggers inside the
  prefill adder) and offers `coalesce` for DP attention
  (`python/sglang/srt/arg_groups/fields/schedule.py:311-325`).
- In `coalesce` mode the delayer also serves as a rank coalescer: it holds
  prefill until every rank has work or a stall/TTFT/KV-pressure release fires
  (`python/sglang/srt/arg_groups/fields/schedule.py:311-341`;
  [d0dc5dd](https://github.com/sgl-project/sglang/commit/d0dc5dd17e24f42ea0b0b0136be3e4deaf3b6700)).
- `sglang:max_running_requests_under_SLO` is exported as a gauge, but the
  scheduler field has no setter at this pin, so `sglang:utilization` stays 0
  when that path is the only input. The code marks this as a known regression
  (`python/sglang/srt/observability/metrics_collector.py:1410-1425`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py:1297-1305`,
  `python/sglang/srt/managers/scheduler.py:1403-1404`). Do not use that gauge as
  an SLO signal.
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| Priority direction | lower integer earlier | higher integer earlier (separate switch) |
| Preemption on priority | yes, lowest running victim | yes, above threshold, disable flag |
| TTFT admission | queued requests/tokens caps in front-end | queue limit and prefill delayer |
| Cadence control | `prefill_schedule_interval` | prefill delayer (`legacy` default; `coalesce` for DP attention) |
| Deadline/EDF | absent | absent |
| Tail policies | none | HRRN, SPF, UniBoost |

vLLM expresses SLOs as admission caps plus priority; SGLang adds prefill
cadence and tail-aware ordering, but neither implements deadline scheduling.
## 11. Configuration / Compatibility
- vLLM: `--scheduling-policy priority`, `--max-num-queued-reqs`,
  `--max-num-queued-tokens`, `--prefill-schedule-interval`,
  `--long-prefill-token-threshold`
  (`vllm/config/scheduler.py:123-164`,
  `vllm/config/scheduler.py:200`,
  `vllm/config/scheduler.py:244-250`).
- SGLang: `--enable-priority-scheduling`,
  `--priority-scheduling-preemption-threshold`,
  `--disable-priority-preemption`, `--retraction-policy priority`,
  `--enable-prefill-delayer` and its `--prefill-delayer-*` knobs
  (`python/sglang/srt/arg_groups/fields/schedule.py:140-177`,
  `python/sglang/srt/arg_groups/fields/schedule.py:274-341`).
- Priority preemption is disabled under SGLang unified memory at this pin
  (`python/sglang/srt/managers/scheduler.py:1645-1653`).
## 12. Failure Modes / Diagnostics
- **Interactive p95 tracks batch arrivals** -> no priority or no admission;
  check per-priority queue counts and queue-time histograms.
- **High-priority request waits anyway** -> preemption disabled, threshold too
  high, or victim selection blocked by KV-holding requests.
- **Admission rejects too early** -> token cap counts full prompt length until
  prefill exits; lower the target or raise the cap.
- **Throughput drops after enabling priority** -> classes are not stable and
  the scheduler thrashes; add admission or reduce preemption.
- **SLO gauge reads zero** -> SGLang's `max_running_requests_under_SLO` dead
  chain; use queue time and retraction instead.
## 13. Performance Evidence

No measured SLO attainment or priority gain exists in either pinned repository;
all claims here are 待验证. SGLang priority preemption
([14fdd52](https://github.com/sgl-project/sglang/commit/14fdd52740fb19056ebecaf20863c0885f5ad26b))
and the prefill delayer refactor
([2337b1b](https://github.com/sgl-project/sglang/commit/2337b1bbb0886ab3d106b309d82953c1ed484b82))
carry no measurement. vLLM admission caps have no published latency result in
the pinned tree.
## 14. Related Mechanisms
- `extends` [Scheduling Policies](./scheduling-policies.md) — priority is one
  policy; SLO adds admission and cadence.
- `uses` [Preemption](./preemption.md) — class protection needs victim
  selection.
- `uses` [Chunked Prefill](./chunked-prefill.md) — chunk size bounds the
  prefill interference that cadence control manages.
- `alternative_to` [Admission and Backpressure](../reliability-capacity/admission-backpressure.md)
  — both reject work, at different layers.
- `measured_by` [End-to-end Metrics](../observability/end-to-end-metrics.md) —
  queue time and TTFT quantiles are the SLO evidence.
## 15. Sources
- vLLM: `vllm/config/scheduler.py`, `vllm/v1/core/sched/scheduler.py`,
  `vllm/v1/engine/async_llm.py`, `vllm/v1/metrics/loggers.py`,
  `vllm/entrypoints/openai/chat_completion/protocol.py`.
- SGLang: `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/managers/prefill_delayer.py`,
  `python/sglang/srt/arg_groups/fields/schedule.py`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py`.
- Commits: vLLM
  [2217035](https://github.com/vllm-project/vllm/commit/22170354d83a8a9a845a3f50348301e007b9d81a),
  [bb94a48](https://github.com/vllm-project/vllm/commit/bb94a485b28a493a7691155be4c23a083b643688),
  [dafbef1](https://github.com/vllm-project/vllm/commit/dafbef15a1c879c64ebb99427917e4ca8d5bca1e),
  [d8d9599](https://github.com/vllm-project/vllm/commit/d8d95998dcb261229369eaae28c4413268ea803d);
  SGLang
  [14fdd52](https://github.com/sgl-project/sglang/commit/14fdd52740fb19056ebecaf20863c0885f5ad26b),
  [32c8973](https://github.com/sgl-project/sglang/commit/32c8973ce8a17ad6a84f2baedacaa4f8f25b3607),
  [2337b1b](https://github.com/sgl-project/sglang/commit/2337b1bbb0886ab3d106b309d82953c1ed484b82),
  [d0dc5dd](https://github.com/sgl-project/sglang/commit/d0dc5dd17e24f42ea0b0b0136be3e4deaf3b6700).
