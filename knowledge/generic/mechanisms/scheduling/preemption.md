---
id: mechanism.scheduling.preemption
type: mechanism
domain: scheduling
family: preemption
title: Preemption
aliases: [request retraction, recompute preemption, 抢占, 请求驱逐]
frameworks: [vllm, sglang]
phases: [decode, cross-phase]
bottlenecks: [hbm-capacity, queueing]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: The KV pool fills before the running set can finish.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Preemption
## 1. Problem

The KV pool fills before the running set can finish. A new admission or the
next decode step fails to allocate a block. Without preemption the engine must
either reject the request or abort a running one, losing all its work. The
operator sees `kv_cache_usage` pinned near 1.0, `num_preemptions` (vLLM) or
`num_retracted_reqs` (SGLang) rising, and p99 latency inflated by recompute.

Preemption is the controlled version: evict a running request, free its KV,
and resume it later. The cost is recomputed prefill tokens or a KV restore.
## 2. First Principles

Preemption trades memory for compute. Evicting a request of `L` computed tokens
frees `L * kv_bytes` and costs one of:

```text
recompute: L_prefill tokens of prefill work on resume
restore:   L * kv_bytes read from host/remote on resume
```

Evicting the request with the least remaining work minimizes wasted compute;
evicting the request with the largest KV footprint frees memory fastest. A
scheduler cannot optimize both, so victim order is a policy.
## 3. Mechanism

When allocation fails, select one or more running victims, release their KV
(and any held state), record that they were preempted, and put them back at the
head of the waiting queue. A preempted request restarts from a safe frontier:
zero (full recompute) or a checkpointed prefix (partial reuse). The scheduler
must guarantee that a step makes progress after preemption; otherwise repeated
preemption of the same request livelocks.
## 4. Algorithm / Dataflow

1. Allocation of the next step (or of a new request) returns no blocks.
2. Choose a victim by policy: lowest priority, newest arrival, longest output,
   or shortest remaining work.
3. Free blocks (immediately or after a fence), reset/cap the request frontier,
   mark status `PREEMPTED`, and prepend to waiting.
4. Retry allocation; stop when the victim is the requester itself or no victim
   can free blocks.
5. On resume, allocate again and recompute or restore the prefix.
## 5. Data Structures / Tensor Layout
- vLLM: `Request.num_computed_tokens` is reset to 0; `num_preemptions` and
  `num_output_placeholders` are bookkeeping fields; `RequestStatus.PREEMPTED`
  controls admission. No CPU KV copy is kept in V1.
- SGLang: `Req.kv.holds_kv` / `holds_mamba` track ownership; `release_req`
  frees through the radix cache; in PD decode a host backup can make the
  request resumable without recompute (`python/sglang/srt/managers/scheduler_components/request_retirer.py:117-139`).
## 6. Cost Model
- **Compute**: recompute cost is the evicted request's prefix length; repeated
  preemption multiplies it.
- **Memory**: freed blocks are immediately reusable (vLLM) or returned after
  the in-flight step's fence.
- **Communication**: PD decode restore reads KV over the network; local
  recompute reads weights instead.
- **When it helps**: KV oversubscription with heterogeneous request lengths.
- **When it does not**: every request is long and equally valuable; admission
  control or a larger pool is cheaper than thrashing.
## 7. When It Helps / When It Does Not

Preemption is a safety valve, not a throughput mechanism. It helps when a small
number of short requests can finish if a long request yields; it hurts when the
victim is repeatedly the same request, because each resume recomputes the same
prefix. A KV watermark or admission cap is the preventive alternative.
## 8. vLLM Implementation
- The allocation retry loop preempts on `allocate_slots` returning None
  (`vllm/v1/core/sched/scheduler.py:928-984`). Under FCFS the victim is
  `self.running[-1]`; under priority it is
  `max(running, key=(priority, arrival_time))`
  (`vllm/v1/core/sched/scheduler.py:938-944`).
- `_preempt_request` frees blocks and encoder cache, sets
  `RequestStatus.PREEMPTED`, resets `num_computed_tokens = 0`, increments
  `num_preemptions`, and prepends the request to waiting
  (`vllm/v1/core/sched/scheduler.py:1877-1923`). This is recompute-only: a
  search for `swap` under `vllm/v1/core/` finds no swap-out path at the pin.
- `num_output_placeholders` is reset on preemption so async scheduling cannot
  underflow the frontier
  (`vllm/v1/core/sched/scheduler.py:1914-1916`;
  [a0c092e](https://github.com/vllm-project/vllm/commit/a0c092ee72c0dcefbb3b3e74f97ac62d842e5f4b)).
- A request that preempts itself stops the loop, and a priority self-preemption
  keeps scheduling the higher-priority requests after it
  (`vllm/v1/core/sched/scheduler.py:1005-1017`;
  [ceb01b6](https://github.com/vllm-project/vllm/commit/ceb01b6ddf6e19510ba138f810d38dd70e665f52)).
- A step that cannot free blocks because their freeing is deferred by an async
  KV connector stops rather than preempting in a zero-progress cascade
  (`vllm/v1/core/sched/scheduler.py:954-958`,
  `vllm/v1/core/sched/scheduler.py:3362-3390`;
  [84030bb](https://github.com/vllm-project/vllm/commit/84030bbe3d74d99bad477a3d2e37a973ccd8865c)).
- The KV watermark reserves a fraction of blocks for waiting/preempted
  admissions only, so a running request does not immediately re-trigger
  preemption; it defaults to 0.0 (disabled), so it is an opt-in preventive
  control (`vllm/config/scheduler.py:237-242`,
  `vllm/v1/core/kv_cache_manager.py:566-573`,
  `vllm/v1/core/kv_cache_manager.py:635-638`;
  [4085ff7](https://github.com/vllm-project/vllm/commit/4085ff7cb43d03bbfd05707238ea58a1561f87c2)).
- Preemptions are counted in the scheduler, not on resume
  (`vllm/v1/core/sched/scheduler.py:1917-1919`,
  `vllm/v1/core/sched/scheduler.py:3598-3606`;
  [2be71b1](https://github.com/vllm-project/vllm/commit/2be71b1831385115258a3158103ae0a711e3e037)).
  `vllm:num_preemptions` and the per-request
  `vllm:request_num_preemptions` histogram are defined at
  `vllm/v1/metrics/loggers.py:753-760` and
  `vllm/v1/metrics/loggers.py:1025-1034`
  ([923949e](https://github.com/vllm-project/vllm/commit/923949e6e3b6ff5ed2b842c5206de3e973fd5eb0)).
## 9. SGLang Implementation
- Decode memory is checked before each decode step; on failure
  `retract_decode` evicts until the batch fits
  (`python/sglang/srt/managers/scheduler.py:5424-5478`,
  `python/sglang/srt/managers/schedule_batch.py:1401-1422`).
- The default victim order keeps long-output, short-input requests: the sort
  key is `(len(output_ids), -len(origin_input_ids))`, and the loop pops the
  least-preferred (`python/sglang/srt/managers/schedule_batch.py:1521-1551`).
  `--retraction-policy priority` switches to the priority key
  (`python/sglang/srt/arg_groups/fields/schedule.py:161-177`;
  [32c8973](https://github.com/sgl-project/sglang/commit/32c8973ce8a17ad6a84f2baedacaa4f8f25b3607)).
- At least one request is kept; if even the last request cannot fit, it is
  aborted with an OOM reason instead of crashing the scheduler
  (`python/sglang/srt/managers/schedule_batch.py:1437-1439`,
  `python/sglang/srt/managers/schedule_batch.py:1487-1511`).
- `release_req` frees through `RequestRetirer.retract`; outside PD the request
  is resumable by re-prefill, while PD decode can back KV up to host
  (`python/sglang/srt/managers/schedule_batch.py:1561-1574`,
  `python/sglang/srt/managers/scheduler_components/request_retirer.py:117-139`;
  [2e7c85d](https://github.com/sgl-project/sglang/commit/2e7c85da68a6c4729754f4efe12fa32aab573d24)).
- Priority preemption is the proactive path: an incoming request whose priority
  difference exceeds `--priority-scheduling-preemption-threshold` (default 10)
  evicts running requests until its tokens fit
  (`python/sglang/srt/managers/schedule_policy.py:2510-2587`,
  `python/sglang/srt/managers/scheduler.py:1645-1653`,
  `python/sglang/srt/arg_groups/fields/schedule.py:159-162`;
  [14fdd52](https://github.com/sgl-project/sglang/commit/14fdd52740fb19056ebecaf20863c0885f5ad26b)).
- Retracted requests are re-added to the waiting queue and counted; the gauges
  and counters are `sglang:num_retracted_reqs` and
  `sglang:num_retracted_requests_total`
  (`python/sglang/srt/managers/scheduler.py:5452-5468`,
  `python/sglang/srt/observability/metrics_collector.py:602-623`;
  [3586b4c](https://github.com/sgl-project/sglang/commit/3586b4cef232d829491fa47631d3522900f8ff35)).
- Priority preemption is disabled under unified memory at this pin, because the
  unified pool prices demands and preemption does not yet ask admission
  (`python/sglang/srt/managers/scheduler.py:1645-1653`).
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| Trigger | allocation failure during scheduling | decode memory check before step; priority admission |
| Victim order | FCFS: newest; priority: lowest priority | length key, or priority key |
| Resume | full recompute (`num_computed_tokens=0`) | re-prefill, or host KV backup in PD decode |
| Preventive control | KV watermark | `--schedule-conservativeness`, retraction policy |
| Metrics | `num_preemptions`, per-request histogram | `num_retracted_reqs`, retracted token counters |

vLLM's preemption is reactive and recompute-only. SGLang separates reactive
decode retraction from proactive priority preemption and can avoid recompute in
PD decode via a host backup.
## 11. Configuration / Compatibility
- vLLM: `--watermark` fraction (`vllm/config/scheduler.py:237-242`);
  preemption is not separately switchable.
- SGLang: `--disable-priority-preemption`,
  `--priority-scheduling-preemption-threshold`, `--retraction-policy
  {length,priority}`, `--schedule-conservativeness`
  (`python/sglang/srt/arg_groups/fields/schedule.py:159-177`).
- Preemption interacts with async scheduling, chunked prefill, KV connectors,
  and Mamba state; all reset the frontier to a safe boundary rather than a
  mid-step position.
## 12. Failure Modes / Diagnostics
- **Repeated preemption of the same request** -> victim policy is adversarial
  (longest request always chosen); lower the KV watermark effect by reducing
  admission, or switch victim policy.
- **Preemption storm after a connector step** -> deferred block frees; check
  `defer_block_free` and connector completion.
- **Latency cliff after enabling priority** -> threshold too low; too many
  running requests are preemptible.
- **Request never resumes** -> no memory freed or all victims are protected;
  check blocked-waiting and KV-holding queues.
- **PD decode aborts on retraction** -> no host backup configured and rebootstrap
  is unavailable.
## 13. Performance Evidence

No measured preemption rate or recompute cost exists in either pinned
repository; all numbers are 待验证. The vLLM watermark commit claims it reduces
preemptions without a measurement
([4085ff7](https://github.com/vllm-project/vllm/commit/4085ff7cb43d03bbfd05707238ea58a1561f87c2));
that is 提交口径. SGLang's priority preemption commit carries no number
([14fdd52](https://github.com/sgl-project/sglang/commit/14fdd52740fb19056ebecaf20863c0885f5ad26b)).
## 14. Related Mechanisms
- `failure_mode` [Continuous Batching](./continuous-batching.md) — preemption
  is the recovery path when the running set exceeds KV.
- `uses` [Paged KV Allocation](../kv-cache-state/paged-kv-allocation.md) —
  victims are freed block by block.
- `requires` [Prefix Cache](../kv-cache-state/prefix-cache.md) for partial
  reuse on resume in SGLang; vLLM recomputes from zero.
- `extends` [Scheduling Policies](./scheduling-policies.md) — priority order
  also defines the victim order.
- `measured_by` [Cache and State Metrics](../observability/cache-state-metrics.md)
  — preemption/retraction counters and KV usage.
- `alternative_to` KV offload/tiering (prevents rather than recovers).
## 15. Sources
- vLLM: `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/kv_cache_manager.py`,
  `vllm/config/scheduler.py`, `vllm/v1/metrics/loggers.py`.
- SGLang: `python/sglang/srt/managers/scheduler.py`,
  `python/sglang/srt/managers/schedule_batch.py`,
  `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/managers/scheduler_components/request_retirer.py`.
- Commits: vLLM
  [4085ff7](https://github.com/vllm-project/vllm/commit/4085ff7cb43d03bbfd05707238ea58a1561f87c2),
  [ceb01b6](https://github.com/vllm-project/vllm/commit/ceb01b6ddf6e19510ba138f810d38dd70e665f52),
  [84030bb](https://github.com/vllm-project/vllm/commit/84030bbe3d74d99bad477a3d2e37a973ccd8865c),
  [2be71b1](https://github.com/vllm-project/vllm/commit/2be71b1831385115258a3158103ae0a711e3e037),
  [923949e](https://github.com/vllm-project/vllm/commit/923949e6e3b6ff5ed2b842c5206de3e973fd5eb0);
  SGLang
  [14fdd52](https://github.com/sgl-project/sglang/commit/14fdd52740fb19056ebecaf20863c0885f5ad26b),
  [32c8973](https://github.com/sgl-project/sglang/commit/32c8973ce8a17ad6a84f2baedacaa4f8f25b3607),
  [2e7c85d](https://github.com/sgl-project/sglang/commit/2e7c85da68a6c4729754f4efe12fa32aab573d24),
  [3586b4c](https://github.com/sgl-project/sglang/commit/3586b4cef232d829491fa47631d3522900f8ff35).
