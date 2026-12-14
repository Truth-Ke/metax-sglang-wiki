---
id: mechanism.observability.diagnosis
type: mechanism
domain: observability
family: diagnosis
title: Diagnosis Maps
aliases: [performance diagnosis, troubleshooting map, 诊断地图, 诊断路径, 性能定位, 排障, TTFT high, TTFT 高, queueing delay, prefix cache miss, KV restore, prefill compute, front-end]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [queueing, compute, hbm-bandwidth, network, synchronization]
scope: [frontend, engine, cluster]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A latency regression produces a list of possible causes: queueing, cache miss, prefill compute, collective, kernel, scheduler overhead.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Diagnosis Maps
## 1. Problem

A latency regression produces a list of possible causes: queueing, cache miss,
prefill compute, collective, kernel, scheduler overhead. Listing them is not
diagnosis. The operator needs the cheapest test that splits the space, and the
order to run tests so each result eliminates a branch.
## 2. First Principles

Every diagnosis is a ratio with a known denominator:

```text
TTFT = queue + prefill + restore + frontend
TPOT = weight_read + kv_read + collective + launch_gap
throughput = tokens_per_step / step_time
```

If a phase metric accounts for the regression, the branch is identified without
a profiler. Only when the phase split is normal does a kernel/collective trace
become the cheapest next test. Tests are ordered by cost: scrape < log <
single-flag toggle < trace < code change.
## 3. Mechanism

The maps are decision trees over existing metrics, not new instrumentation.
Each node compares two measured quantities and names the next check. The
leaves point to a mechanism page with the fix surface.
## 4. Algorithm / Dataflow

1. Confirm the symptom is real and scoped: model, engine/rank, time window.
2. Split end-to-end latency into queue, prefill, decode, restore.
3. Compare the dominant phase against its capacity denominator (KV, batch,
   tokens/s, link bytes).
4. Check the failure counters for that phase (preemption, retraction, transfer
   failure, admission rejection).
5. Only then run a trace on the dominant phase.
## 5. Data Structures / Tensor Layout

The maps consume only existing metrics: request histograms
(`vllm:time_to_first_token_seconds`, `sglang:time_to_first_token_seconds`),
phase histograms (`request_queue_time_seconds`, `request_prefill_time_seconds`,
`request_decode_time_seconds`, `sglang:queue_time_seconds`,
`sglang:per_stage_req_latency_seconds`), gauges (running/waiting, KV usage),
and counters (preemption, retraction, admission rejection, transfer failure).
## 6. Cost Model
- **Scrape**: near-zero; use first.
- **Log/iteration record**: one line or one record per step; low.
- **Single-flag toggle**: requires a restart or a config change; medium.
- **Trace**: high overhead and storage; use on one rank, bounded window.
- **Code change**: highest; only after the above.
## 7. When It Helps / When It Does Not

The maps help when the metric set covers the phase. They do not help when the
regression is below metric resolution (one kernel, one collective) or when the
metric semantics differ from the client's view (non-streaming TTFT). Then go
directly to a trace and use the client's timestamps.
## 8. vLLM Implementation
- **TTFT high**: compare `vllm:request_queue_time_seconds` with TTFT
  (`vllm/v1/metrics/loggers.py:945-953`,
  `vllm/v1/metrics/loggers.py:985-994`). If queue dominates, check
  `vllm:num_requests_waiting` and its `reason` split
  (`vllm/v1/metrics/loggers.py:552-575`), then `vllm:kv_cache_usage_perc`
  (`vllm/v1/metrics/loggers.py:634-643`) and preemptions
  (`vllm/v1/metrics/loggers.py:753-760`). If prefill dominates, check
  `vllm:request_prefill_time_seconds`
  (`vllm/v1/metrics/loggers.py:1005-1014`) and prefix hits
  (`vllm/v1/metrics/loggers.py:675-693`).
- **TTFT high with low queue and low prefill reported** -> front-end,
  tokenization, or KV restore; check `vllm:admission_rejections`
  (`vllm/v1/metrics/loggers.py:855-870`) and the request-success counters
  (`vllm/v1/metrics/loggers.py:823-853`).
- **TPOT/ITL high**: check `vllm:inter_token_latency_seconds` and
  `vllm:request_decode_time_seconds`
  (`vllm/v1/metrics/loggers.py:955-973`,
  `vllm/v1/metrics/loggers.py:1015-1024`). Compare decode KV context from
  `ScheduledWorkload.sum_decode_kv_tokens`
  (`vllm/v1/metrics/iteration_workload.py:36-53`) with the running batch
  (`vllm:num_requests_running`, `vllm/v1/metrics/loggers.py:542-551`).
- **TPOT high with a normal batch** -> collective or host gap. Iteration
  `elapsed_ms` includes host submission gaps
  (`vllm/v1/worker/iteration_timing.py:1-13`); if MFU is low with normal
  kernels, profile the collective
  (`vllm/config/profiler.py:66-110`).
- **Throughput low**: compare `vllm:kv_cache_usage_perc` and preemptions first;
  if usage is low, check `vllm:num_requests_waiting_by_reason=capacity`
  (`vllm/v1/metrics/loggers.py:562-575`) and `max_num_seqs` /
  `max_num_active_seqs` (`vllm/v1/core/sched/scheduler.py:149-162`).
- **Throughput low with full batch** -> MFU/MBU counters. The analytic counters
  are `vllm:estimated_flops_per_gpu_total` and the read/write byte counters
  (`vllm/v1/metrics/perf.py:1765-1795`); a trace confirms the kernel.
- **Errors/timeouts**: admission rejection `reason` and request success by
  finish reason (`vllm/v1/metrics/loggers.py:855-878`), then connector failure
  counters.
## 9. SGLang Implementation
- **TTFT high**: compare `sglang:queue_time_seconds` with TTFT
  (`python/sglang/srt/observability/metrics_collector.py:920-965`,
  `python/sglang/srt/observability/metrics_collector.py:2169-2178`). Queue
  high -> `sglang:num_queue_reqs` (`python/sglang/srt/observability/metrics_collector.py:390-395`), `sglang:token_usage`
  (`python/sglang/srt/observability/metrics_collector.py:424-429`), and `sglang:num_retracted_reqs` (`python/sglang/srt/observability/metrics_collector.py:602-608`).
- **TTFT high, queue low** -> prefill or restore. Check
  `sglang:per_stage_req_latency_seconds`
  (`python/sglang/srt/observability/metrics_collector.py:966-975`), the TTFT
  breakdown (`python/sglang/srt/observability/req_time_stats.py:520-550`), and
  KV transfer latency if PD (`python/sglang/srt/observability/metrics_collector.py:699-705`).
- **Prefix cache suspected**: `sglang:cache_hit_rate`
  (`python/sglang/srt/observability/metrics_collector.py:408-413`) plus
  `sglang:prefill_effective_tokens_total` by tier (`python/sglang/srt/observability/metrics_collector.py:1125-1138`). A high hit
  rate with high prefill time means hit tokens are not the bottleneck.
- **TPOT/ITL high**: check `sglang:decode_sum_seq_lens` for context growth
  (`python/sglang/srt/observability/metrics_collector.py:414-419`) and
  `sglang:fwd_occupancy` / `forward_execution_seconds_total` for GPU busy time
  (`python/sglang/srt/observability/metrics_collector.py:771-777`, `python/sglang/srt/observability/metrics_collector.py:1139-1143`). Low occupancy with high TPOT -> host gap or
  collective; compare `sglang:scheduler_stage_seconds_total`
  (`python/sglang/srt/observability/metrics_collector.py:1162-1176`).
- **Throughput low with full batch** -> MFU counters
  (`python/sglang/srt/observability/metrics_collector.py:1178-1194`) and, for
  MoE, `sglang:eplb_balancedness` (`python/sglang/srt/observability/metrics_collector.py:1110-1115`). Expert imbalance looks like a
  communication stall.
- **Throughput low with low KV usage** -> batch formation: `num_running_reqs`
  (`python/sglang/srt/observability/metrics_collector.py:385-389`), waiting queue, and `max_running_requests`
  (`python/sglang/srt/arg_groups/fields/schedule.py:32-35`).
- **PD transfer suspected**: `sglang:kv_transfer_speed_gb_s`,
  `kv_transfer_latency_ms`, `kv_transfer_bootstrap_ms`, and
  `kv_transfer_alloc_ms` (`python/sglang/srt/observability/metrics_collector.py:693-756`).
- **`sglang:utilization` reads 0**: legacy dead chain (the SLO field has no
  setter at this pin); use `forward_execution_seconds_total` instead
  (`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:1295-1306`).
- **Requests failing**: admission/queue-full frontend metrics
  (`docs/docs/references/production_metrics.mdx:148-152`), transfer failure
  counters (`python/sglang/srt/observability/metrics_collector.py:729-744`), and aborted requests in the request exporter
  (`python/sglang/srt/observability/request_metrics_exporter.py:25-75`).
## 10. Comparison

| Symptom | vLLM first metric | SGLang first metric |
|---|---|---|
| TTFT high | `request_queue_time_seconds` | `queue_time_seconds` |
| Prefill share | `request_prefill_time_seconds` | `per_stage_req_latency_seconds` |
| Decode share | `request_decode_time_seconds` | TPOT + `decode_sum_seq_lens` |
| KV pressure | `kv_cache_usage_perc` | `token_usage` (max pool) |
| Cache miss | prefix queries/hits | `cache_hit_rate` + effective modes |
| Preemption | `num_preemptions` | `num_retracted_reqs` |
| Host gap | iteration `elapsed_ms` vs kernels | scheduler stage seconds vs forward seconds |
| Transfer | NIXL/Mooncake histograms | `kv_transfer_*` histograms |

vLLM's per-request phase histograms make the first split trivial; SGLang's
per-stage and per-pool metrics make the second split (which pool, which stage)
finer.
## 11. Configuration / Compatibility
- vLLM: `--disable-log-stats` must be off; `--enable-logging-iteration-details`
  for iteration records; `--profiler-config` for traces
  (`vllm/config/observability.py:93-105`,
  `vllm/config/profiler.py:66-80`).
- SGLang: `--enable-metrics`; `--enable-metrics-for-all-schedulers` for
  per-rank series; `--enable-mfu-metrics` for efficiency counters
  (`python/sglang/srt/observability/metrics_collector.py:1450-1480`,
  `python/sglang/srt/arg_groups/fields/observability.py:73`).
- The maps assume the client sees the same TTFT definition; for non-streaming
  clients SGLang documents the difference
  (`docs/docs/references/production_metrics.mdx:9-14`).
## 12. Failure Modes / Diagnostics
- **Metric says queue time is low but clients wait** -> front-end/network time
  is outside the engine; check client-side timestamps and gateway metrics.
- **Metric says prefill is high but kernels are idle** -> host submission gap
  inside the timed interval; compare a trace.
- **Cache hit rate high but prefill time high** -> hit tokens are a small share
  of the prompt, or eviction/preemption is rewriting KV.
- **Throughput low but batch full** -> MFU/MBU or collective; do not add
  admission.
- **Diagnosis flips between scrapes** -> metric window too short; use a rate
  window longer than the burst.
## 13. Performance Evidence

No measured diagnosis outcome is recorded in either pinned repository; the maps
are constructed from metric definitions, and all fix claims are 待验证. The
underlying observability commits carry no gpu/dtype/shape measurement
([b24eda7](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b),
[010dc95](https://github.com/sgl-project/sglang/commit/010dc955be76cfb07693d2b988023f6b7d30130e)).
## 14. Related Mechanisms
- `uses` [End-to-end Metrics](./end-to-end-metrics.md) — phase split.
- `uses` [Cache and State Metrics](./cache-state-metrics.md) — KV/cache branch.
- `uses` [GPU and Kernel Metrics](./gpu-kernel-metrics.md) — compute branch.
- `uses` [Communication Metrics](./communication-metrics.md) — collective and
  transfer branch.
- `uses` [Workload Dimensions](./workload-dimensions.md) — slice before
  comparing.
- `failure_mode` [Preemption](../scheduling/preemption.md),
  [Chunked Prefill](../scheduling/chunked-prefill.md),
  [Continuous Batching](../scheduling/continuous-batching.md) — leaves of the
  maps.
## 15. Sources
- vLLM: `vllm/v1/metrics/loggers.py`, `vllm/v1/metrics/stats.py`,
  `vllm/v1/metrics/iteration_workload.py`, `vllm/v1/worker/iteration_timing.py`,
  `vllm/config/profiler.py`.
- SGLang: `python/sglang/srt/observability/metrics_collector.py`,
  `python/sglang/srt/observability/req_time_stats.py`,
  `python/sglang/srt/observability/scheduler_stage_metrics.py`,
  `docs/docs/references/production_metrics.mdx`.
- Commits: vLLM
  [46fb056](https://github.com/vllm-project/vllm/commit/46fb056749b7d9f5e4ea7a060207ed2eb3ad75e0),
  [b24eda7](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b);
  SGLang
  [010dc95](https://github.com/sgl-project/sglang/commit/010dc955be76cfb07693d2b988023f6b7d30130e),
  [f600866](https://github.com/sgl-project/sglang/commit/f600866a44240c29453ac8d3ff559ea34d3bd706).
