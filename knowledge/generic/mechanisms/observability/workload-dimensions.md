---
id: mechanism.observability.workload
type: mechanism
domain: observability
family: metrics
title: Workload Dimensions
aliases: [metric labels, workload slicing, 负载维度, 请求分布]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [queueing, compute, hbm-capacity]
scope: [frontend, engine, cluster]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: An aggregate p99 hides the class that is failing.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Workload Dimensions
## 1. Problem

An aggregate p99 hides the class that is failing. Two workloads with the same
average prompt length can have different KV pressure, different cache hit rates,
and different TPOT because one is decode-heavy with short outputs and the other
is prefill-heavy with long prompts. The operator needs to slice metrics by the
dimensions that change the cost model, without creating unbounded label
cardinality.
## 2. First Principles

The cost of a request is a function of:

```text
cost ~= a * prompt_tokens + b * output_tokens
      + c * context_len * output_tokens      (decode attention)
      + d * cached_tokens                    (prefill saved)
      + e * batch_composition                (interference)
```

Useful dimensions are the ones that move `a..e`: input length, output length,
context growth, prefix similarity, model architecture (dense/MoE/MLA/hybrid),
phase mix, and concurrency. Request id and user id move none of them and must
not be labels.
## 3. Mechanism

The engine labels its metrics with a small fixed set (model, engine/rank,
streaming) and exposes distributions of request lengths and per-iteration
workload. Counters split by reason or by cache tier explain why a queue or hit
rate changed. The load snapshot carries the same dimensions to routers.
## 4. Algorithm / Dataflow

1. At admission, classify the request: prompt tokens, max output tokens,
   prefix hit, priority, streaming flag.
2. At each iteration, record scheduled ctx/generation requests and tokens.
3. At finish, observe prompt/generation token histograms and the phase times.
4. At scrape, aggregate by the fixed labels; join with per-rank snapshots for
   placement decisions.
## 5. Data Structures / Tensor Layout
- vLLM: `ScheduledWorkload` (prefill context sum/variance, decode KV sum/
  variance), `QueuedWorkload` (queued prefill/decode counts and token sums),
  `SchedulerIterationDetails` (`num_ctx_*`, `num_generation_*`).
- SGLang: `LoadSnapshot` (running/waiting requests, waiting-uncached tokens,
  used/total tokens, active/prealloc tokens, token usage, throughput, hit
  rate), `QueueCount` (total plus per-priority map).
## 6. Cost Model
- **Cardinality**: every label multiplies series; keep labels to model, engine,
  rank, priority, streaming, reason.
- **Resolution**: length histograms need buckets that span short chat and long
  RAG; default buckets are a compromise.
- **When it helps**: capacity planning, per-class SLOs, cache/routing tuning.
- **When it does not**: per-request debugging; use traces or the request
  exporter, not Prometheus.
## 7. When It Helps / When It Does Not

Length and phase dimensions explain most latency shifts. Concurrency and
arrival rate explain queueing. Prefix similarity explains cache hits and
prefill savings. Architecture (MoE/MLA/hybrid) explains why the same token
count has a different step time. None of them replaces a kernel or collective
trace for a code-level regression.
## 8. vLLM Implementation
- Fixed Prometheus labels are `model_name` and `engine`; per-engine labelvalues
  are built once at logger construction
  (`vllm/v1/metrics/loggers.py:497-520`). There is no request-id label.
- Request input/output length is a histogram pair:
  `vllm:request_prompt_tokens` and `vllm:request_generation_tokens`
  (`vllm/v1/metrics/loggers.py:879-900`); `vllm:iteration_tokens_total`
  measures tokens per engine step
  (`vllm/v1/metrics/loggers.py:902-911`).
- Request parameters `n` and `max_tokens` are separate histograms
  (`vllm/v1/metrics/loggers.py:912-940`), so a long-output class can be
  separated from a long-prompt class.
- Waiting requests are split by reason `capacity` vs `deferred`
  (`vllm/v1/metrics/loggers.py:552-575`); cached prompt tokens are split by
  cache tier (`vllm/v1/metrics/loggers.py:787-810`).
- Per-iteration workload snapshots add prefill/decode context sums and
  variances, not just counts (`vllm/v1/metrics/iteration_workload.py:17-53`;
  [8b847d4](https://github.com/vllm-project/vllm/commit/8b847d4a22182c8b5b3cbc9576126e0e71dcad92)).
- `SchedulerIterationDetails` records ctx/generation request and token counts
  plus optional GPU time, so a step can be classified as prefill-heavy or
  decode-heavy (`vllm/v1/metrics/stats.py:199-213`).
- Queue limits are themselves workload dimensions: `max_num_queued_reqs` and
  `max_num_queued_tokens` bound the admitted set and reject by reason
  (`vllm/config/scheduler.py:123-164`,
  `vllm/v1/engine/async_llm.py:390-412`).
## 9. SGLang Implementation
- Labels are `model_name`, `engine_type`, `tp_rank`, `pp_rank`,
  `moe_ep_rank`, optional `dp_rank`, optional `priority`, plus user-supplied
  extra labels (`python/sglang/srt/observability/metrics_collector.py:1450-1480`).
  The per-rank labels are what make DP imbalance visible.
- Queue gauges carry a priority breakdown when priority scheduling is enabled:
  total under `priority=""`, each class under `priority="<int>"`
  (`python/sglang/srt/observability/metrics_collector.py:57-73`,
  `python/sglang/srt/observability/metrics_collector.py:1508-1520`).
- `sglang:realtime_tokens_total` splits tokens into `prefill_compute`,
  `prefill_cache`, and `decode`
  (`python/sglang/srt/observability/metrics_collector.py:1117-1124`).
- `sglang:prefill_effective_tokens_total` splits input and per-tier cache hits
  (`input`, `device_hit`, `host_hit`, `storage_hit`), which is the correct
  denominator for a cache-hit slice
  (`python/sglang/srt/observability/metrics_collector.py:1125-1138`).
- `sglang:decode_sum_seq_lens` is the total context length in the decode
  batch, the main driver of decode attention cost
  (`python/sglang/srt/observability/metrics_collector.py:414-419`).
- `LoadSnapshot` carries per-DP-rank running/waiting counts,
  `num_waiting_uncached_tokens`, `num_total_tokens`, `num_active_tokens`,
  token usage, throughput, hit rate, and the legacy `utilization` field (dead
  at this pin)
  (`python/sglang/srt/managers/load_snapshot.py:210-240`).
- `sglang:per_stage_req_latency_seconds` slices latency by request stage with
  the same base labels, so front-end vs scheduler time is separable
  (`python/sglang/srt/observability/metrics_collector.py:966-975`).
- The shortest-prefill policy classifies requests by uncached work
  (`prompt - matched_prefix`), and the load-scaled variant uses the queue's
  total uncached backlog as the class boundary
  (`python/sglang/srt/managers/schedule_policy.py:829-834`,
  `python/sglang/srt/managers/schedule_policy.py:713-738`).
- Request-level export (file sink) can carry the full request parameters and
  `meta_info` for offline analysis, outside Prometheus cardinality
  (`python/sglang/srt/observability/request_metrics_exporter.py:25-75`).
## 10. Comparison

| Dimension | vLLM metric | SGLang metric |
|---|---|---|
| Input length | `request_prompt_tokens` | request exporter / per-stage latency |
| Output length | `request_generation_tokens` | TPOT / request exporter |
| Phase mix per step | iteration ctx/generation counts | `realtime_tokens_total` modes |
| Queue class | waiting by reason | queue gauge by priority |
| Cache tier | `prompt_tokens_cached_by_source` | `prefill_effective_tokens_total` modes |
| Context length | `ScheduledWorkload.decode_kv_tokens` | `decode_sum_seq_lens` |
| Rank placement | `engine` label | `dp_rank`, `tp_rank`, `pp_rank`, `moe_ep_rank` |
| Per-request detail | logs/iteration records | file request exporter |

vLLM centers on iteration and request histograms; SGLang centers on per-rank
load snapshots and per-stage labels, reflecting its router/DP design.
## 11. Configuration / Compatibility
- vLLM: `--custom-histogram-buckets` to widen the length/latency ranges;
  `--enable-logging-iteration-details` for workload snapshots
  (`vllm/config/observability.py:72-105`).
- SGLang: `--enable-metrics`, `--enable-metrics-for-all-schedulers`,
  `--extra-metric-labels`, and `--export-metrics-to-file-dir`
  (`python/sglang/srt/observability/metrics_collector.py:1450-1480`,
  `python/sglang/srt/observability/request_metrics_exporter.py:81-105`).
- Do not add request id, user id, or raw prompt as a Prometheus label; use the
  request exporter or traces.
## 12. Failure Modes / Diagnostics
- **Averages look fine, p99 fails** -> slice by input/output length and
  priority; an aggregate hides the tail class.
- **Same token count, different TPOT** -> context length and cache hit differ;
  check decode sum and prefill-effective modes.
- **One DP rank lags** -> per-rank labels or load snapshot.
- **Cache hit rate disagrees with prefill saved** -> tier attribution; local
  hits are not external hits.
- **Series explosion** -> a high-cardinality label was added; remove it before
  it breaks Prometheus.
## 13. Performance Evidence

No measured workload-slicing result exists in either pinned repository; all
claims are 待验证. The workload snapshot feature is observability-only
([8b847d4](https://github.com/vllm-project/vllm/commit/8b847d4a22182c8b5b3cbc9576126e0e71dcad92)).
## 14. Related Mechanisms
- `measured_by` [End-to-end Metrics](./end-to-end-metrics.md) — these labels
  slice its histograms.
- `measured_by` [Cache and State Metrics](./cache-state-metrics.md) — tier and
  pool dimensions.
- `uses` [Scheduling Policies](../scheduling/scheduling-policies.md) — shortest
  prefill and priority use the same dimensions.
- `uses` [Distributed Scheduling](../scheduling/distributed-scheduling.md) —
  per-rank load snapshots drive routing.
- `failure_mode` [Diagnosis Maps](./diagnosis-maps.md) — symptom-first slicing.
## 15. Sources
- vLLM: `vllm/v1/metrics/loggers.py`, `vllm/v1/metrics/stats.py`,
  `vllm/v1/metrics/iteration_workload.py`, `vllm/config/scheduler.py`.
- SGLang: `python/sglang/srt/observability/metrics_collector.py`,
  `python/sglang/srt/managers/load_snapshot.py`,
  `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/observability/request_metrics_exporter.py`.
- Commits: vLLM
  [8b847d4](https://github.com/vllm-project/vllm/commit/8b847d4a22182c8b5b3cbc9576126e0e71dcad92);
  SGLang
  [4ff1296](https://github.com/sgl-project/sglang/commit/4ff1296f5ebfd5fc9fe781481c411dc426c3e9b8),
  [8727d10](https://github.com/sgl-project/sglang/commit/8727d105db67fde93414f9163e503b4e700fee2d),
  [106bcc1](https://github.com/sgl-project/sglang/commit/106bcc12935569d32a3f2a241f4f17cf76fe8a30).
