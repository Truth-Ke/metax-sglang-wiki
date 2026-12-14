---
id: mechanism.observability.end-to-end
type: mechanism
domain: observability
family: metrics
title: End-to-end Metrics
aliases: [TTFT, TPOT, ITL, request latency metrics, 端到端指标]
frameworks: [vllm, sglang]
phases: [frontend, prefill, decode, postprocess]
bottlenecks: [queueing, compute, network, synchronization]
scope: [frontend, engine]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A user reports "the service is slow".
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# End-to-end Metrics
## 1. Problem

A user reports "the service is slow". An aggregate tokens/s counter can look
normal while p99 TTFT has doubled, because throughput and latency measure
different things and a queue can absorb unbounded work at constant throughput.
Without phase timestamps the operator cannot tell whether the time went to the
front-end, the waiting queue, prefill compute, KV transfer, or decode.
## 2. First Principles

Request latency decomposes into intervals that should be measured separately:

```text
e2e   = arrival -> finish
TTFT  = arrival -> first output token
queue = enqueue -> first schedule
prefill = first schedule -> first token
decode = first token -> last token
ITL_i = token_i -> token_{i+1}
TPOT  = (finish - first_token) / (completion_tokens - 1)
```

Counters (`prompt_tokens`, `generation_tokens`, `request_success`) answer "how
much"; histograms answer "how slow"; gauges (`num_running_reqs`,
`kv_cache_usage`) answer "how full". A metric set missing any of the three
cannot distinguish a capacity problem from a scheduling problem.

Quantiles from histograms are approximate and bucket-dependent. Token-weighted
ITL and request-weighted TPOT answer different questions: one reflects the
streaming experience, the other gives every request equal weight.
## 3. Mechanism

The front-end stamps arrival; the scheduler stamps enqueue, first schedule,
first token, and finish; the output processor pairs them into per-request
intervals. Each interval is emitted both as a per-request histogram and, where
useful, folded into an iteration-level record. Labels separate model, engine
(or DP rank), and streaming vs non-streaming.
## 4. Algorithm / Dataflow

1. On request creation, record `arrival_time`.
2. On enqueue, record `queued_ts`.
3. On first schedule, record `scheduled_ts` (ignore later preemptions so the
   queue interval is not reset).
4. On first output token, record `first_token_ts` and compute TTFT.
5. On each subsequent token, emit ITL against `last_token_ts`.
6. On finish, compute e2e, queue, prefill, decode, inference, and TPOT.
7. Observe into labeled histograms/counters; expose through `/metrics`.
## 5. Data Structures / Tensor Layout
- vLLM: `RequestStateStats` holds `arrival_time`, `queued_ts`,
  `scheduled_ts`, `first_token_ts`, `last_token_ts`,
  `num_generation_tokens`; `FinishedRequestStats` holds the derived intervals;
  `SchedulerIterationDetails` holds per-iteration ctx/generation counts and
  `elapsed_ms`.
- SGLang: `APIServerReqTimeStats` holds `created_time`, `tokenize_finish_time`,
  `api_server_dispatch_time`, `first_token_time`, `last_token_time`,
  `finished_time`; `SchedulerStats` holds queue/running counts and pool usage.
## 6. Cost Model
- **Overhead**: one timestamp pair per request plus a histogram observation;
  labels multiply series, and long bucket lists multiply scrape size.
- **Accuracy**: histogram quantiles are bounded by bucket width; ITL sampled
  per token can be dominated by one long step.
- **When it helps**: any latency investigation; it is the entry point for the
  diagnosis maps.
- **When it does not**: high-cardinality per-request labels (request id, user)
  create unbounded series and must stay out of Prometheus.
## 7. When It Helps / When It Does Not

Phase-separated metrics help whenever TTFT or TPOT regresses. They do not
explain a GPU kernel gap or a collective stall by themselves; those need the
kernel and communication pages. Request-level TPOT is the right metric for
per-request SLOs; token-weighted ITL is the right metric for streaming
smoothness.
## 8. vLLM Implementation
- The metric catalogue is emitted by the V1 stat logger; labels are
  `model_name` and `engine` (`vllm/v1/metrics/loggers.py:487-520`).
- TTFT, ITL, per-request TPOT, e2e, queue, prefill, and decode histograms are
  defined at `vllm/v1/metrics/loggers.py:945-1023`; request success and token
  counters at `vllm/v1/metrics/loggers.py:762-878`. TTFT/TPOT histograms were
  added in
  [46fb056](https://github.com/vllm-project/vllm/commit/46fb056749b7d9f5e4ea7a060207ed2eb3ad75e0).
- The timestamp bookkeeping is in `vllm/v1/metrics/stats.py:271-318`; TTFT is
  computed at `vllm/v1/metrics/stats.py:550-552`, the first-token timestamp at
  `vllm/v1/metrics/stats.py:582`, ITL at `vllm/v1/metrics/stats.py:584-587`,
  and queue/scheduled events at `vllm/v1/metrics/stats.py:603-607`.
- The phase intervals are derived at
  `vllm/v1/metrics/stats.py:625-639`: queue = first schedule - enqueue,
  prefill = first token - first schedule, decode = last token - first token,
  inference = last token - first schedule. Per-request metrics are observed in
  `vllm/v1/metrics/loggers.py:1280-1320`.
- Iteration details carry `num_ctx_requests`, `num_ctx_tokens`,
  `num_generation_requests`, `num_generation_tokens`, and optional GPU
  `elapsed_ms` (`vllm/v1/metrics/stats.py:199-213`). GPU timing uses CUDA
  events around `execute_model` and `sample_tokens` and includes host
  submission gaps (`vllm/v1/worker/iteration_timing.py:1-13`,
  `vllm/v1/worker/iteration_timing.py:79-81`;
  [b24eda7](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b)).
- Waiting requests are split by reason: `capacity` vs `deferred`
  (`vllm/v1/metrics/loggers.py:552-575`; added in
  [5c18b96](https://github.com/vllm-project/vllm/commit/5c18b961d692cf45df0a1ecca7d1688f6168ae0f)).
- Cached prompt tokens are labeled by source (`device`, `host`, `disk`, `p2p`,
  `external_unspecified`) at `vllm/v1/metrics/loggers.py:787-810`
  (`vllm/v1/metrics/cache_hit_source.py:10-24`;
  [4403e3e](https://github.com/vllm-project/vllm/commit/4403e3ed4c880365978d1716e5f3a8dbe6a6af31)).
- Histogram bucket families are centralized in
  `vllm/v1/metrics/buckets.py:19-80` and can be overridden with
  `--custom-histogram-buckets`
  (`vllm/config/observability.py:72-85`;
  [37d6174](https://github.com/vllm-project/vllm/commit/37d6174096fd99a8d362c9f5b379f7ec59deedb8)).
## 9. SGLang Implementation
- Metric semantics, including the streaming nuance of TTFT, are documented in
  `docs/docs/references/production_metrics.mdx:1-60`. The collector is enabled
  with `--enable-metrics`.
- TTFT, ITL, per-request TPOT, and e2e histograms are defined at
  `python/sglang/srt/observability/metrics_collector.py:2169-2200`; TTFT has an
  `is_streaming` label and TPOT excludes the first token.
- Observation paths are `observe_time_to_first_token` and
  `observe_inter_token_latency` at
  `python/sglang/srt/observability/metrics_collector.py:2283-2310`; ITL is
  divided by the number of new tokens so multi-token chunks are charged per
  token (`python/sglang/srt/observability/metrics_collector.py:2290-2305`).
- `APIServerReqTimeStats` records `created_time`, `first_token_time`, and
  `finished_time`; `get_first_token_latency`, `get_e2e_latency`, and
  `get_time_per_output_token` implement the formulas
  (`python/sglang/srt/observability/req_time_stats.py:414-515`).
- A TTFT breakdown (`queue_time`, `prefetch_wait`, `forward_entry`,
  `prefill_finished`) is produced for traces and logs
  (`python/sglang/srt/observability/req_time_stats.py:520-550`).
- Queue time has its own histogram, and stage latency has a labeled histogram
  (`python/sglang/srt/observability/metrics_collector.py:920-975`). Scheduler
  stage wall time is exported as
  `sglang:scheduler_stage_seconds_total` labeled by stage and overlap state
  (`python/sglang/srt/observability/metrics_collector.py:1162-1176`;
  [010dc95](https://github.com/sgl-project/sglang/commit/010dc955be76cfb07693d2b988023f6b7d30130e)).
- Per-iteration forward-pass metrics are published over ZMQ for external
  consumers, separate from Prometheus
  (`python/sglang/srt/observability/forward_pass_metrics.py:1-20`;
  [e86fb42](https://github.com/sgl-project/sglang/commit/e86fb427361b2a1269c0e21248a1cc0a6b62d2cc)).
- Labels are built once at collector init: `model_name`, `engine_type`,
  `tp_rank`, `pp_rank`, `moe_ep_rank`, optional `dp_rank`, priority, and
  user-supplied extra labels
  (`python/sglang/srt/observability/metrics_collector.py:1450-1480`).
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| TTFT origin | engine arrival | API-server request creation (streaming caveat) |
| ITL weighting | observed per token as intervals arrive | interval divided by new tokens |
| Phase intervals | queue/prefill/decode/inference per request | queue time + per-stage latency + TTFT breakdown |
| Iteration detail | `SchedulerIterationDetails` incl. GPU `elapsed_ms` | scheduler stage wall time + FPM ZMQ |
| Labels | model, engine | model, engine type, TP/PP/EP/DP rank, priority |
| Bucket control | `--custom-histogram-buckets` | per-metric `--bucket-*` flags |

vLLM measures from the engine boundary and exposes per-request phase intervals;
SGLang measures from the API-server boundary and exposes a richer stage
breakdown, which matters for front-end and detokenization time.
## 11. Configuration / Compatibility
- vLLM: `--disable-log-stats`, `--custom-histogram-buckets`,
  `--enable-logging-iteration-details`
  (`vllm/config/observability.py:72-105`).
- SGLang: `--enable-metrics`, `--enable-metrics-for-all-schedulers`,
  `--bucket-time-to-first-token`, `--bucket-inter-token-latency`,
  `--bucket-e2e-request-latency`
  (`python/sglang/srt/observability/metrics_collector.py:1952-2000`).
- Multi-process scraping needs `prometheus_multiproc_dir` semantics in both;
  the scheduler emits from one logging rank unless all-scheduler metrics are
  enabled.
## 12. Failure Modes / Diagnostics
- **TTFT high but queue time low** -> prefill, encoder, or KV restore; check
  the prefill histogram and TTFT breakdown.
- **TTFT high and queue time high** -> admission/queueing; check waiting
  counts, KV usage, and preemption.
- **TPOT high but ITL normal** -> long tail at the end of requests; TPOT is
  request-weighted, ITL is token-weighted.
- **Counters move but histograms do not** -> metrics disabled on the logging
  rank or histogram buckets too coarse.
- **SGLang TTFT differs from client-observed** -> non-streaming clients see the
  first token at completion; use the `is_streaming` split.
## 13. Performance Evidence

No measured overhead or latency value for the metric path is recorded in either
pinned repository; all claims are 待验证. The GPU iteration-timing feature and
the SGLang scheduler-stage metrics are observability additions with no
performance measurement in their commits
([b24eda7](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b),
[010dc95](https://github.com/sgl-project/sglang/commit/010dc955be76cfb07693d2b988023f6b7d30130e)).
## 14. Related Mechanisms
- `uses` [Workload Dimensions](../observability/workload-dimensions.md) — labels
  and length histograms slice these metrics.
- `measured_by` this page is the measurement surface for
  [Continuous Batching](../scheduling/continuous-batching.md),
  [Chunked Prefill](../scheduling/chunked-prefill.md), and
  [Preemption](../scheduling/preemption.md).
- `failure_mode` [Diagnosis Maps](../observability/diagnosis-maps.md) — symptom
  to first check.
- `uses` [Cache and State Metrics](../observability/cache-state-metrics.md) —
  queue time is explained by KV pressure and cache hits.
- `uses` [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md) — the
  compute share of TTFT/TPOT.
## 15. Sources
- vLLM: `vllm/v1/metrics/loggers.py`, `vllm/v1/metrics/stats.py`,
  `vllm/v1/metrics/buckets.py`, `vllm/v1/worker/iteration_timing.py`.
- SGLang: `python/sglang/srt/observability/metrics_collector.py`,
  `python/sglang/srt/observability/req_time_stats.py`,
  `python/sglang/srt/observability/scheduler_stage_metrics.py`,
  `docs/docs/references/production_metrics.mdx`.
- Commits: vLLM
  [46fb056](https://github.com/vllm-project/vllm/commit/46fb056749b7d9f5e4ea7a060207ed2eb3ad75e0),
  [5c18b96](https://github.com/vllm-project/vllm/commit/5c18b961d692cf45df0a1ecca7d1688f6168ae0f),
  [4403e3e](https://github.com/vllm-project/vllm/commit/4403e3ed4c880365978d1716e5f3a8dbe6a6af31),
  [37d6174](https://github.com/vllm-project/vllm/commit/37d6174096fd99a8d362c9f5b379f7ec59deedb8);
  SGLang
  [010dc95](https://github.com/sgl-project/sglang/commit/010dc955be76cfb07693d2b988023f6b7d30130e),
  [e86fb42](https://github.com/sgl-project/sglang/commit/e86fb427361b2a1269c0e21248a1cc0a6b62d2cc),
  [4a4dad1](https://github.com/sgl-project/sglang/commit/4a4dad1cf119ba48627419d0689afbf1378d260d).
