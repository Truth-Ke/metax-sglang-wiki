---
id: mechanism.fundamentals.latency-throughput
type: mechanism
domain: fundamentals
family: metrics
title: Latency, Throughput, Goodput
aliases: [TTFT, TPOT, ITL, goodput, SLO attainment]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase, frontend]
bottlenecks: [queueing, compute, hbm-bandwidth, network]
scope: [engine, replica, cluster]
model_patterns: [dense, moe, hybrid, multimodal]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A benchmark reports a higher tokens/s after a tuning change, but users complain that responses start later and stream in bursts.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Latency, Throughput, Goodput

## 1. Problem

A benchmark reports a higher tokens/s after a tuning change, but users complain that responses start later and stream in bursts. The opposite also happens: a change improves mean TPOT while p99 end-to-end latency regresses because queueing moved. Latency, throughput, and goodput are different objectives, and an optimization can improve one while worsening another. This page defines the metrics precisely, gives the queueing relation between them, and shows where each engine computes them.

## 2. First Principles

Per request:

```
TTFT   = t_first_token - t_arrival
E2EL   = t_last_token - t_arrival
TPOT   = (E2EL - TTFT) / (n_out - 1)      # n_out > 1
ITL_i  = t_i - t_{i-1}                    # per streamed chunk or token
```

Aggregates:

```
request_throughput = completed_requests / duration
output_throughput  = sum(n_out) / duration
total_token_throughput = (input_tokens + output_tokens) / duration
goodput            = requests_meeting_all_SLOs / duration
SLO_attainment     = requests_meeting_all_SLOs / requests_sent
```

Queueing relation (Little's law):

```
mean_in_system = arrival_rate * mean_latency
```

At fixed capacity, raising arrival rate raises queueing and therefore TTFT before it raises GPU utilization to 100%. Throughput saturates at `batch_size / step_time`; latency keeps growing past saturation. Goodput is the only aggregate that refuses to count requests that miss their SLOs, so it cannot be gamed by batching into an unacceptable latency.

## 3. Mechanism

The invariant idea is to measure the **distribution** and the **SLO**, not a single mean:

- Report TTFT, TPOT/ITL, and E2EL separately; a mean hides the tail that users feel.
- Report percentiles (p50/p90/p95/p99) with the concurrency and arrival pattern that produced them.
- Define goodput against explicit thresholds on TTFT, TPOT, and/or E2EL; a request counts only if it meets all configured thresholds.
- Compare configurations on the throughput-latency Pareto frontier: a point that is worse on both axes is dominated; a point that trades one for the other requires an SLO to decide.

The mechanism is not a kernel; it is the accounting contract that prevents a false optimization. It also drives scheduling: SLO-aware admission and priority need per-request deadlines, which are derived from the same metrics.

## 4. Algorithm / Dataflow

1. Timestamp request arrival at ingress (before tokenization).
2. Timestamp the first generated token (after prefill and sampling, before detokenization or at the client, depending on the measurement point).
3. Timestamp every subsequent token/chunk; derive ITL.
4. Timestamp completion; derive E2EL and TPOT.
5. Aggregate per interval: counts, sums, histograms, percentiles.
6. Evaluate SLOs per request; count good requests.
7. Emit metrics (Prometheus/log) and, in benchmarks, a result record with throughput, latency percentiles, and goodput.

The critical measurement boundary is arrival-to-first-token: if the benchmark timestamps after the HTTP response starts, it misses queueing and frontend work; if it timestamps at the server, it misses network. State which boundary is used.

## 5. Data Structures / Tensor Layout

- vLLM `IterationStats` accumulates per-iteration generation tokens, `time_to_first_tokens_iter`, and `inter_token_latencies_iter`. `vllm/v1/metrics/stats.py:500-590`
- vLLM `RequestStateStats` holds `arrival_time`, `first_token_latency`, `first_token_ts`, `last_token_ts`, and generation-token count. `vllm/v1/metrics/stats.py:271-300`
- vLLM `SchedulerStats` holds queue/running counts and KV usage, the state that explains latency changes. `vllm/v1/metrics/stats.py:227-270`
- vLLM `BenchmarkMetrics` is the benchmark result record: request/output/total throughput, `request_goodput`, TTFT/TPOT/ITL means and percentiles. `vllm/benchmarks/serve.py:368-390`
- SGLang `GoodputMetrics` is a frozen `msgspec.Struct` with `goodput_slos_ms`, `request_goodput`, `slo_attainment`, and per-metric attainment. `python/sglang/benchmark/goodput.py:12-21`
- SGLang `ReqTimeStatsBase` (with role-specific subclasses such as `SchedulerReqTimeStats`) derives TTFT breakdown, E2EL, and TPOT from request timestamps. `python/sglang/srt/observability/req_time_stats.py:87-130,266,502-540`
- SGLang `SchedulerMetricsCollector` exposes `num_running_reqs`, `gen_throughput`, queue counts, and `per_stage_req_latency_seconds`; the per-request TTFT/ITL/TPOT/E2E histograms live on `TokenizerMetricsCollector`. `python/sglang/srt/observability/metrics_collector.py:384-403,966,1745-1750,2169-2196`

## 6. Cost Model

- Latency: `E2EL = queue + prefill + (n_out-1)*step + postprocess`. At fixed batch, step time grows with context (KV read) and with prefill interference.
- Throughput: `output_tokens/s ~ batch_size * n_out / (n_out * step_time) = batch_size / step_time`; larger batch lowers per-token weight cost but raises step time once KV bandwidth binds.
- Goodput: `goodput = min(throughput, capacity_at_SLO)`. Beyond the SLO knee, more batching adds throughput but not goodput.
- When it helps to optimize latency: interactive chat, short outputs, strict TTFT. When it helps to optimize throughput: offline batch, long outputs, loose SLOs.
- When it does not: optimizing mean latency at the cost of p99 can lower goodput even if throughput rises.

## 7. When It Helps / When It Does Not

Goodput is the right target when an SLO exists: it distinguishes "fast on average" from "fast enough for the requests that matter". It is misleading when the SLO is set after seeing the results, or when the workload mix differs from production. TTFT and TPOT must be reported with the same concurrency and arrival pattern; comparing a closed-loop benchmark to an open-loop production trace is not a valid comparison.

## 8. vLLM Implementation

- `IterationStats.update_from_output` records TTFT on the first output of a prefill and ITL from the timestamp delta between decode outputs. `vllm/v1/metrics/stats.py:537-590`
- `RequestStateStats` stores arrival and first/last token timestamps, the inputs to TTFT/TPOT. `vllm/v1/metrics/stats.py:271-300`
- Prometheus exposes TTFT and ITL histograms from the iteration lists. `vllm/v1/metrics/loggers.py:1298-1301`
- The benchmark computes TPOT as `(latency - ttft)/(output_len - 1)` and treats a single-token response as TPOT 0; goodput uses the same convention. `vllm/benchmarks/serve.py:676-710`
- `request_goodput = good_completed / dur_s`, where a request is good only if every configured SLO (TTFT, TPOT, E2EL) is met. `vllm/benchmarks/serve.py:693-710,803`
- TTFT and TPOT histograms were added to V1 metrics as first-class outputs. [46fb0567](https://github.com/vllm-project/vllm/commit/46fb056749b7d9f5e4ea7a060207ed2eb3ad75e0)
- Workload snapshots were added to iteration metrics so a latency change can be attributed to the batch/context mix. [8b847d4a](https://github.com/vllm-project/vllm/commit/8b847d4a22182c8b5b3cbc9576126e0e71dcad92)
- Optional GPU timing was added to iteration metrics, separating GPU step time from frontend/queue time. [b24eda71](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b)
- Preemptions are counted in the scheduler rather than on resume, so the preemption rate reflects the actual cause of latency. [2be71b18](https://github.com/vllm-project/vllm/commit/2be71b1831385115258a3158103ae0a711e3e037)
- `vllm bench` packaged the serving benchmark (including goodput) as a CLI. [36e0c8f7](https://github.com/vllm-project/vllm/commit/36e0c8f7da96b69abf7e8b19527c0ee953805395)

## 9. SGLang Implementation

- `calculate_goodput` computes TPOT only when `output_len > 1`, checks each configured SLO (`ttft`, `tpot`, `e2el`), and counts a request as good only if all are met. `python/sglang/benchmark/goodput.py:24-49`
- `slo_attainment` is good requests divided by **all sent requests**, so failed requests count against attainment; `request_goodput` divides by benchmark duration. `python/sglang/benchmark/goodput.py:41-48`
- The serving benchmark calls `calculate_goodput` with the parsed SLO map and writes the struct fields into the result file. `python/sglang/benchmark/serving.py:1688-1696,1923-1924`
- `ReqTimeStatsBase` reports an E2E latency and a TPOT derived from completion tokens; `get_ttft_breakdown` separates prefill-finished time from the arrival-to-prefill interval. `python/sglang/srt/observability/req_time_stats.py:87-130,502-540`
- The scheduler metrics collector exposes running requests and generation throughput, which are the state variables behind latency changes. `python/sglang/srt/observability/metrics_collector.py:384-403,1745-1750`
- Goodput and SLO attainment were added to `bench_serving`, making SLO attainment a first-class benchmark output. [3671503e](https://github.com/sgl-project/sglang/commit/3671503e44fa0acbf4f1bba4057e517282a7ccdb)
- A TTFT phase breakdown was added to the response `meta_info`, so a client can see where TTFT went. [571ddad7](https://github.com/sgl-project/sglang/commit/571ddad70fae4cf7a8556e42bd14019c92af7aaf)
- Scheduler timing was sent to the tokenizer as typed reports instead of ad-hoc dicts, making the frontend's latency accounting reliable. [4c14e67c](https://github.com/sgl-project/sglang/commit/4c14e67c5f3429c002fd17a234f5fdc0b2b81922)

## 10. Comparison

vLLM computes metrics in the frontend `OutputProcessor`/`IterationStats` and exposes Prometheus histograms; SGLang computes per-request timing in `ReqTimeStatsBase` and exports gauges/histograms from its scheduler and tokenizer metrics collectors. Both benchmark tools define goodput identically: request counts only when every SLO is met; TPOT is 0 for single-token outputs. SGLang adds an explicit `slo_attainment` denominator of all sent requests, which penalizes failures; vLLM's benchmark reports `request_goodput` and completed/failed counts separately, so attainment must be derived. vLLM records GPU timing per iteration; SGLang records a TTFT phase breakdown, which is more useful for frontend attribution.

## 11. Configuration / Compatibility

- vLLM benchmark: `--goodput ttft:... tpot:... e2el:...` (milliseconds), `--request-rate`, `--num-prompts`, `--percentile-metrics`. `vllm/benchmarks/serve.py:1589-1610,1821,1946`
- SGLang benchmark: `--goodput ttft:... tpot:... e2el:...`, `--dataset-name`, `--request-rate`; the result file includes goodput fields when enabled. `python/sglang/benchmark/goodput.py:12-21`, flags at `python/sglang/benchmark/serving.py:2343,2481,2510`
- Server-side metrics: vLLM Prometheus `/metrics`; SGLang `sglang:num_running_reqs`, `sglang:gen_throughput`, and request latency histograms. `python/sglang/srt/observability/metrics_collector.py:384-403,2169-2196`
- Percentiles require enough samples; a p99 from 100 requests is noise. State the sample count with the percentile.

## 12. Failure Modes / Diagnostics

- **Throughput up, goodput down** → batching pushed latency past the SLO; lower concurrency or raise prefill/decode priority.
- **TTFT high but TPOT normal** → queueing, tokenization, or KV restore; check the TTFT breakdown and the prefill queue.
- **TPOT high but TTFT normal** → per-step path: KV bandwidth, collectives, scheduler, or detokenizer.
- **Mean improves, p99 worsens** → the optimization helped the common case and hurt a tail (long prompt, preemption, cache miss); inspect per-request distributions, not the mean.

## 13. Performance Evidence

No absolute latency or goodput number is asserted at these pins; all concrete values are 待验证. Every reported number must carry `gpu`, `dtype`, `shape` (prompt/output lengths and concurrency), `metric`, `value`, and `source`. A goodput number without its SLO thresholds and arrival pattern is not comparable to another run.

## 14. Related Mechanisms

- measured_by: [end-to-end-metrics](../mechanisms/observability/end-to-end-metrics.md)
- measured_by: [workload-dimensions](../mechanisms/observability/workload-dimensions.md)
- requires: [inference-request-lifecycle](inference-request-lifecycle.md)
- requires: [prefill-vs-decode](prefill-vs-decode.md)
- constrains: [slo-aware-scheduling](../mechanisms/scheduling/slo-aware-scheduling.md)
- failure_mode: [admission-backpressure](../mechanisms/reliability-capacity/admission-backpressure.md)

## 15. Sources

- vLLM: `vllm/v1/metrics/stats.py`, `vllm/v1/metrics/loggers.py`, `vllm/benchmarks/serve.py`.
- SGLang: `python/sglang/benchmark/goodput.py`, `python/sglang/benchmark/serving.py`, `python/sglang/srt/observability/req_time_stats.py`, `python/sglang/srt/observability/metrics_collector.py`.
- Commits are inline in sections 8 and 9; pins in frontmatter.
