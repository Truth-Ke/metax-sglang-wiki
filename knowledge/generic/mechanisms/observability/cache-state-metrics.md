---
id: mechanism.observability.cache-state
type: mechanism
domain: observability
family: metrics
title: Cache and State Metrics
aliases: [KV cache metrics, prefix cache hit rate, 缓存指标, KV 利用率, retraction metrics, window token usage]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [hbm-capacity, cache-miss, hbm-bandwidth]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Two things look like "the cache is working": a high prefix-cache hit rate and a low KV usage.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Cache and State Metrics
## 1. Problem

Two things look like "the cache is working": a high prefix-cache hit rate and a
low KV usage. They are different measurements and can move in opposite
directions. A workload can hit the prefix cache 90% yet still evict live blocks;
a run can use 60% of KV and preempt because the free space is fragmented across
groups. The operator needs per-pool occupancy, hit attribution, eviction and
retraction counters, and tier breakdown to tell these apart.
## 2. First Principles

```text
hit_rate      = cached_tokens / queried_tokens
kv_usage      = used_blocks / total_blocks
free_blocks   = total - used - evictable
preempt_rate  = preemptions / scheduled_requests
```

Hit rate is a ratio of token counts, not requests; a single 10k-token hit can
dominate many small misses. Usage must be reported per pool when the model has
full, sliding-window, and state pools, because the maximum across pools is what
binds admission. Retraction and preemption are the failure signal of a pool
that is too small or too fragmented.
## 3. Mechanism

The KV manager records a query whenever a request looks up a prefix, and a hit
whenever blocks are adopted, attributing the hit to the tier that supplied it.
The allocator exposes used/free/evictable counts per pool. Eviction and
preemption counters count events, and optional sampled residency histograms
measure block lifetime and idle time.
## 4. Algorithm / Dataflow

1. On admission, query the prefix cache and the external connector.
2. Record `(queried_tokens, hit_tokens, source)`; a preempted request is
   recorded separately so a re-query after preemption does not inflate the hit
   rate.
3. After allocation, read pool counters and publish used/available/evictable.
4. On eviction/preemption, increment the event counters and, if sampling is
   enabled, record the block's lifetime and idle time.
## 5. Data Structures / Tensor Layout
- vLLM: `PrefixCacheStats {requests, queries, hits, preempted_*}`;
  `KVCacheEvictionEvent {lifetime_seconds, idle_seconds, reuse_gaps_seconds}`;
  `SchedulerStats.kv_cache_usage`, `prefix_cache_stats`,
  `connector_prefix_cache_stats`, `kv_cache_eviction_events`.
- SGLang: `SchedulerStats` per-pool ratios (`token_usage`, the max across
  pools, whose name is retained for API compatibility; `full_token_usage`; and
  `mamba_usage`), a per-window `window_token_usage` map with a `window` label
  (`swa_token_usage` is the compatibility scalar for the target's own window),
  and absolute counts (`kv_available_tokens`, `kv_evictable_tokens`,
  `kv_used_tokens`). `num_retracted_reqs` is the live retraction count;
  `num_paused_reqs` is a legacy field that the reporter only resets to 0 at
  this pin. `QueueCount` is used for the running and waiting queues.
  `python/sglang/srt/observability/metrics_collector.py:76-170,408-450`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py:889-891`
## 6. Cost Model
- **Compute**: prefix lookup is a tree walk per request; cache-aware scheduling
  multiplies this by the waiting queue.
- **Memory**: the metric itself is metadata; residency sampling stores a small
  bounded history per sampled block.
- **When it helps**: tuning prefix caching, pool sizing, and eviction policy.
- **When it does not**: a pure hit-rate chart without query volume or pool
  usage cannot explain a latency change.
## 7. When It Helps / When It Does Not

Hit-rate metrics help when traffic has repeated prefixes and the operator can
change routing or cache capacity. Per-pool usage helps hybrid models where full
attention, sliding window, and Mamba state compete for one memory budget.
Residency histograms help size the cache tier, not debug a live latency spike;
they are sampled and delayed.
## 8. vLLM Implementation
- Prefix-cache queries and hits are counters in token units
  (`vllm/v1/metrics/loggers.py:675-693`). External connector hits are separate
  counters (`vllm/v1/metrics/loggers.py:699-721`), and local hits are excluded
  from connector queries
  ([2abd975](https://github.com/vllm-project/vllm/commit/2abd97592f947c041ba70329532f0cf62dd8971f)).
- Cached prompt tokens are counted per request and attributed by tier
  (`vllm/v1/metrics/loggers.py:787-810`,
  `vllm/v1/metrics/cache_hit_source.py:10-24`). Connector hit-rate stats were
  added in
  [88afa11](https://github.com/vllm-project/vllm/commit/88afa1101069305974cf9c50319965ecc9107e76).
- `vllm:kv_cache_usage_perc` is a gauge of used blocks over total
  (`vllm/v1/metrics/loggers.py:634-643`); the scheduler fills it from
  `kv_cache_manager.usage` in `make_stats`
  (`vllm/v1/core/sched/scheduler.py:3568-3618`).
- Preemptions are a counter and a per-request histogram
  (`vllm/v1/metrics/loggers.py:753-760`,
  `vllm/v1/metrics/loggers.py:1025-1034`); `vllm:request_num_preemptions`
  exposes the distribution, not just the total.
- Residency metrics are opt-in (`--kv-cache-metrics`, default sample 1%) and
  measure block lifetime, idle-before-evict, and reuse gaps
  (`vllm/config/observability.py:64-70`,
  `vllm/v1/metrics/loggers.py:1045-1090`,
  `vllm/v1/core/kv_cache_metrics.py:16-93`;
  [cabc77c](https://github.com/vllm-project/vllm/commit/cabc77cc86586206134a19e3e70aa401ec30b71f)).
- Adapter/cache configuration is exported as `vllm:cache_config_info`
  (`vllm/v1/metrics/loggers.py:1134-1145`), and admission rejections are
  counted by reason (`vllm/v1/metrics/loggers.py:855-870`).
- A KV watermark (scheduler config) reserves blocks for waiting/preempted
  admission; its effect is visible as fewer preemptions at the same usage
  (`vllm/config/scheduler.py:237-242`,
  `vllm/v1/core/kv_cache_manager.py:566-573`).
## 9. SGLang Implementation
- Per-pool usage ratios are `sglang:token_usage`, `full_token_usage`, the
  per-window `window_token_usage` (`window` label), its compatibility
  `swa_token_usage` scalar, and `mamba_usage`; `token_usage` is the maximum
  across pools and is what admission binds on
  (`python/sglang/srt/observability/metrics_collector.py:86-106`,
  `python/sglang/srt/observability/metrics_collector.py:424-450`).
- Absolute counts are `kv_available_tokens`, `kv_evictable_tokens`, and
  `kv_used_tokens`; their sum is bounded by the startup constant
  `sglang:max_total_num_tokens`
  (`python/sglang/srt/observability/metrics_collector.py:108-133`,
  `python/sglang/srt/observability/metrics_collector.py:1372-1400`).
- `SchedulerPoolStatsObserver.update_scheduler_stats` maps the pool state onto
  those fields every report
  (`python/sglang/srt/managers/scheduler_components/pool_stats_observer.py:175-199`).
- The cache hit rate is `effective_hit_tokens / (effective_input + effective_hit)`
  per report, with a sliding window for the externally visible value
  (`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:840-882`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py:86-104`;
  [526af15](https://github.com/sgl-project/sglang/commit/526af158452c7b9323a14b7fa5016aeb51b49efd)).
- `sglang:prefill_effective_tokens_total` splits input, device hit, host hit,
  and storage hit so the hit rate can be recomputed per tier and retracted
  requests do not double count
  (`python/sglang/srt/observability/metrics_collector.py:1125-1138`;
  [106bcc1](https://github.com/sgl-project/sglang/commit/106bcc12935569d32a3f2a241f4f17cf76fe8a30)).
- HiCache adds host used/total tokens and host Mamba states when the
  hierarchical cache is enabled
  (`python/sglang/srt/observability/metrics_collector.py:853-880`).
- Retraction is exposed as a gauge, a total counter, and input/output token
  counters (`python/sglang/srt/observability/metrics_collector.py:602-623`);
  the scheduler increments them after `retract_decode`
  (`python/sglang/srt/managers/scheduler.py:5452-5468`;
  [3586b4c](https://github.com/sgl-project/sglang/commit/3586b4cef232d829491fa47631d3522900f8ff35),
  [b12b40d](https://github.com/sgl-project/sglang/commit/b12b40dea4bc3e64da304c747947d4f3457a782f)).
- KV events expose `gpu_prefix_cache_hit_rate` from the same stats, for
  routers that consume KV events
  (`python/sglang/srt/managers/scheduler_components/kv_events_publisher.py:85`).
- L3/storage prefetch lifecycle metrics attribute hits and unfulfilled
  prefetches by reason
  ([a480f38](https://github.com/sgl-project/sglang/commit/a480f388b2acbeead991936213b8dfb82c053d66)).
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| Hit ratio | two counters; compute rate in query | gauge computed per report + window |
| Tier attribution | `prompt_tokens_cached_by_source` | `prefill_effective_tokens_total` modes |
| Pool usage | one `kv_cache_usage_perc` | per pool + max `token_usage` |
| Eviction detail | sampled lifetime/idle/reuse histograms | retraction counters; HiCache host gauges |
| Preemption | counter + per-request histogram | gauge + counters + retracted tokens |
| Watermark | `--watermark` | `--schedule-conservativeness` |

vLLM exposes more per-block residency detail; SGLang exposes more per-tier and
per-pool occupancy, which matters for hybrid attention/state models.
## 11. Configuration / Compatibility
- vLLM: `--kv-cache-metrics`, `--kv-cache-metrics-sample`,
  `--watermark`, `--custom-histogram-buckets kv_cache_residency`
  (`vllm/config/observability.py:64-70`,
  `vllm/config/scheduler.py:237-242`).
- SGLang: `--enable-metrics`, `--enable-hierarchical-cache` (HiCache gauges),
  `--enable-priority-scheduling` (priority queue labels), and the bucket flags
  (`python/sglang/srt/observability/metrics_collector.py:1450-1480`).
- Hybrid models must read per-pool metrics; a single `token_usage` hides which
  pool is full.
## 12. Failure Modes / Diagnostics
- **Hit rate high but latency rising** -> hit is real but pool is fragmented or
  evictions/preemptions are rising; check evictable/free and retraction.
- **Hit rate low with repeated prefixes** -> cache disabled, prefix routing
  sends requests elsewhere, or block size mismatch.
- **`token_usage` low but admission fails** -> a non-full pool (window/Mamba)
  or state slots is binding; inspect per-pool gauges.
- **Retraction rate spikes** -> pool too small or `schedule_conservativeness`
  too low; see [preemption](../scheduling/preemption.md).
- **Residency histograms empty** -> `--kv-cache-metrics` off or sampling missed.
- **`num_paused_reqs` stuck at 0** -> legacy field with no writer; read
  `num_retracted_reqs` / `num_retracted_requests_total`.
## 13. Performance Evidence

No measured cache-hit or pool-size effect exists in either pinned repository;
all claims are 待验证. Residency metrics are sampled for overhead reasons and
carry no accuracy/overhead measurement in the commit
([cabc77c](https://github.com/vllm-project/vllm/commit/cabc77cc86586206134a19e3e70aa401ec30b71f)).
## 14. Related Mechanisms
- `measured_by` [Prefix Cache](../kv-cache-state/prefix-cache.md) — hit/miss
  counters are its evidence.
- `measured_by` [Paged KV Allocation](../kv-cache-state/paged-kv-allocation.md) —
  used/free/evictable counters.
- `failure_mode` [Preemption](../scheduling/preemption.md) — retraction counters
  are the pressure signal.
- `uses` [KV Transfer Connector](../kv-cache-state/kv-transfer-connector.md) —
  external hit counters and transfer stats.
- `uses` [End-to-end Metrics](./end-to-end-metrics.md) — queue time and TTFT
  explain the latency impact.
## 15. Sources
- vLLM: `vllm/v1/metrics/loggers.py`, `vllm/v1/metrics/stats.py`,
  `vllm/v1/core/kv_cache_metrics.py`, `vllm/config/observability.py`,
  `vllm/config/scheduler.py`.
- SGLang: `python/sglang/srt/observability/metrics_collector.py`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py`,
  `python/sglang/srt/managers/scheduler_components/pool_stats_observer.py`.
- Commits: vLLM
  [41c5dd4](https://github.com/vllm-project/vllm/commit/41c5dd45b98d5a6facad328a1ce534b9a94763a2),
  [88afa11](https://github.com/vllm-project/vllm/commit/88afa1101069305974cf9c50319965ecc9107e76),
  [cabc77c](https://github.com/vllm-project/vllm/commit/cabc77cc86586206134a19e3e70aa401ec30b71f);
  SGLang
  [526af15](https://github.com/sgl-project/sglang/commit/526af158452c7b9323a14b7fa5016aeb51b49efd),
  [106bcc1](https://github.com/sgl-project/sglang/commit/106bcc12935569d32a3f2a241f4f17cf76fe8a30),
  [3586b4c](https://github.com/sgl-project/sglang/commit/3586b4cef232d829491fa47631d3522900f8ff35),
  [a480f38](https://github.com/sgl-project/sglang/commit/a480f388b2acbeead991936213b8dfb82c053d66).
