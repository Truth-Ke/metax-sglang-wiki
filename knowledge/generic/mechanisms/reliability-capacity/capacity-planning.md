---
id: mechanism.reliability-capacity.capacity
type: mechanism
domain: reliability-capacity
family: capacity-planning
title: Capacity Planning
aliases: [autoscaling, replica sizing, P/D ratio, goodput planning]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [compute, hbm-capacity, queueing, network]
scope: [replica, cluster]
model_patterns: [dense, moe, hybrid]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Capacity planning decides how many replicas, which GPU type, which TP/PP degrees, and (for disaggregated serving) what prefill:decode ratio meet an SLO at peak load.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Capacity Planning

## 1. Problem

Capacity planning decides how many replicas, which GPU type, which TP/PP
degrees, and (for disaggregated serving) what prefill:decode ratio meet an SLO
at peak load. Underprovisioning shows up as queue growth and TTFT/TPOT SLO
misses; overprovisioning shows up as idle GPUs and cost per token above
budget. In P/D deployments the failure is often asymmetric: prefill replicas
idle while decode replicas queue, or KV transfer buffers throttle one side.

## 2. First Principles

Per replica, capacity is bounded by the smallest of several resources:

```
KV token capacity   = B_kv / bytes_per_token          (memory planning)
decode tokens/s     ≈ HBM_BW / bytes_read_per_token    (memory-bound)
prefill tokens/s    ≈ FLOPS_util / (2N + attention)    (compute-bound)
request rate        ≈ concurrency / mean_latency        (Little's law)
goodput             = min(arrival, service rate within SLO)
```

For P/D, prefill must produce KV at the rate decode consumes it:

```
λ · prompt_tokens ≤ prefill_tokens_per_s · prefill_replicas
λ                  ≤ decode_requests_per_s · decode_replicas
P:D ratio          ≈ prompt_tokens / (decode_tokens_per_s · mean_output_tokens)
```

plus a transfer-bandwidth check: `λ · KV_bytes_per_prompt` must fit the
interconnect between pools. Cost is `replicas × GPU_hours`; the planning
objective is minimum cost at the target goodput, not maximum raw throughput.

## 3. Mechanism

Characterize the workload, measure each candidate configuration's service rate
and latency, derive memory-feasible concurrency, then choose the replica count
and parallelism that meet the SLO with headroom. Feed the result back into
admission caps and autoscaling signals. The invariant is that service rate is
measured on the deployment configuration, not inferred from peak FLOPS, and
that the chosen admission cap matches the planned capacity.

## 4. Algorithm / Dataflow

1. Characterize prompt/output length distributions, arrival process, prefix-cache hit rate, and tenant mix.
2. Enumerate feasible configurations: GPU type, TP/PP/EP, quantization, max context.
3. For each configuration, measure TTFT/TPOT and tokens/s across batch sizes; record the KV capacity and the concurrency at which the SLO breaks.
4. Compute prefill and decode service rates; for P/D, solve the ratio and check transfer bandwidth.
5. Add headroom for failover, burst, and weight-load time on scale-out.
6. Set admission caps and autoscaling signals (queue depth, KV usage, prefill busy time).
7. Validate by replaying production traces at peak; adjust.

## 5. Data Structures / Tensor Layout

- **Capacity envelope**: per-configuration `(TTFT, TPOT, tokens/s, KV tokens, max concurrency)`.
- **Workload profile**: prompt/output histograms, arrival rate, cache hit rate.
- **Pool descriptor**: role (prefill/decode/aggregate), replica count, parallelism, endpoint.
- **Scaling signal**: queue depth, KV usage fraction, running count, prefill busy time.
- **Cost model**: GPU-hours per replica and cost per million tokens.

## 6. Cost Model

- **Compute**: decode is usually HBM-bandwidth-bound; prefill is compute-bound; both improve with larger batch until the SLO breaks.
- **Memory**: KV capacity per replica caps concurrency at long context; quantization changes bytes per token linearly.
- **Communication**: TP/EP collectives and P/D KV transfer consume interconnect bandwidth that must be planned separately.
- **When it helps**: stable workloads with measured traces, long-context services, and P/D deployments where pool imbalance is expensive.
- **When it does not**: highly bursty or unpredictable traffic where overprovisioning for peak is cheaper than autoscaling latency; very short requests where launch overhead dominates.

## 7. When It Helps / When It Does Not

- **Long context** makes KV capacity, not FLOPS, the binding resource; plan from memory first.
- **High prefix-cache hit rate** raises effective prefill capacity; planning without it overprovisions prefill.
- **Speculative decoding** changes the decode token rate and acceptance; measure the deployed draft configuration.
- **P/D disaggregation** helps when prefill and decode have different optimal parallelism, but adds transfer bandwidth and a ratio to manage.
- **Scale-to-zero** is rarely viable for large models because weight load dominates cold start; see `../weight-memory/weight-loading.md`.

## 8. vLLM Implementation

- Per-replica capacity inputs are the KV block count from memory planning, `max_num_seqs`, `max_num_batched_tokens`, and `max_model_len`; all are visible in config. `vllm/config/cache.py:220-271` `vllm/config/scheduler.py:47-76`
- Auto-fit can shorten `max_model_len` to the KV that fits (`vllm/v1/core/kv_cache_planning.py:1146`), which changes the capacity envelope and must be recorded.
- The extensible KV cache is the default sizing path and lets the pool take all memory left after the measured non-KV footprint, increasing tokens per replica but making capacity depend on the profile; keep `gpu_memory_utilization` unset, because a lower value takes capacity away from the KV cache. `vllm/config/cache.py:230-238` `vllm/config/cache.py:382-400` [860da3dafd](https://github.com/vllm-project/vllm/commit/860da3dafdbb1e24a6aef821b4ca7bceeb9b87d8)
- A persisted profiling result makes the capacity number reproducible across boots when hardware/workload are unchanged. `vllm/v1/worker/gpu_worker.py:757` `vllm/v1/worker/startup_plan.py:142-185` [e97c3cb303](https://github.com/vllm-project/vllm/commit/e97c3cb303f9ba54ed1c73b14f880760cfdfd344)
- CUDA graph memory is subtracted from KV capacity, so capture sizes are a capacity parameter, not only a latency parameter. `vllm/v1/worker/gpu_worker.py:847-851` [ebb9cc5f2b](https://github.com/vllm-project/vllm/commit/ebb9cc5f2b26d73222c08e42b32fcf59e831386c)
- Queue-based scaling signals are exported as `vllm:num_requests_waiting`, `num_requests_waiting_by_reason`, `num_requests_running`, and `kv_cache_usage_perc`. `vllm/v1/metrics/loggers.py:541-572` `vllm/v1/metrics/loggers.py:633-641`
- Admission caps are the operational form of the capacity plan: request and token limits should be sized from measured service rate, not left unbounded. `vllm/config/scheduler.py:123-160` [dafbef15a1](https://github.com/vllm-project/vllm/commit/dafbef15a1c879c64ebb99427917e4ca8d5bca1e)
- P/D pools are declared through `kv_transfer_config` with a `kv_role` per engine; there is no native ratio controller or autoscaler in the repo. `vllm/config/kv_transfer.py:99-149`
- No P/D ratio sweep or replica autoscaler exists at the pin: searches for `autoscal` under `vllm/` hit deployment docs and offload metrics only, not a controller. `vllm/v1/metrics/loggers.py:541-572`

## 9. SGLang Implementation

- Per-replica capacity inputs are `mem_fraction_static` (automatic when unset), `max_running_requests`, `chunked_prefill_size`, and `max_mamba_cache_size`; `max_total_tokens` is a development/debugging override. `python/sglang/srt/arg_groups/fields/schedule.py:28-53` `python/sglang/srt/arg_groups/fields/schedule.py:258` `python/sglang/srt/arg_groups/fields/memory.py:89-130`
- The automatic request limit is derived from token capacity: `token_capacity / context_len × 512`, clamped to `[2048, 4096]`, then capped by `token_capacity // 2` and the Mamba pool. `python/sglang/srt/mem_cache/kv_cache_configurator.py:3500-3565`
- `GET /v1/loads` returns per-DP-rank core/memory/spec/disagg/queue load and can emit Prometheus text, explicitly for load balancing, monitoring, and capacity planning. `python/sglang/srt/entrypoints/v1_loads.py:15-25` `python/sglang/srt/entrypoints/v1_loads.py:111`
- The load payload carries process start time so a router can tell whether an engine restart invalidated its device cache. `python/sglang/srt/entrypoints/v1_loads.py:38-50` [3e0df54d9b](https://github.com/sgl-project/sglang/commit/3e0df54d9b1a6be2b78243ebde149bfefb872efd)
- Per-scheduler load is published over a ZMQ PUB socket (`--load-publish-endpoint`) for out-of-process load-aware routers, with queue depth rather than a router-side in-flight counter. `python/sglang/srt/managers/scheduler_components/load_publisher.py:1-20` [97ba99067d](https://github.com/sgl-project/sglang/commit/97ba99067dc1915771edc96972a8dbd08dc21148)
- `PrefillBusyClock` measures wall time a disaggregated prefill engine is busy, excluding pauses, and is explicitly reported to the autoscaler. `python/sglang/srt/managers/scheduler_components/prefill_busy_clock.py:1-30` [8702b3b3b8](https://github.com/sgl-project/sglang/commit/8702b3b3b82c772b790b38e0284e7b05c6738aca)
- Disaggregated P/D pools declare `disaggregation_mode` (`prefill|decode`), a transfer backend, and a decode KV allocation policy; there is no native ratio controller. `python/sglang/srt/arg_groups/fields/disagg.py:55-100`
- Queue and running metrics are exported as `sglang:num_queue_reqs` and `sglang:num_running_reqs`; token-pool usage is exported per full/SWA pool (`python/sglang/srt/observability/metrics_collector.py:89-106`, `:430-459`); the running/queue gauges are at `:384-397`. `docs/docs/references/production_metrics.mdx:98-110`
- The llm-d integration doc describes external load-aware routing/autoscaling; the engine exposes load but does not scale replicas itself. `docs/docs/advanced_features/llm-d.mdx:1`
- No native replica autoscaler or P/D ratio sweep exists at the pin: searches for `autoscal` under `python/sglang/` hit metrics/load-report components and the llm-d doc, not a controller. `python/sglang/srt/entrypoints/v1_loads.py:15-25`

## 10. Comparison

vLLM exposes queue/KV metrics and admission caps, and relies on external
deployment tooling for scaling and P/D ratio. SGLang exposes a richer
per-DP-rank load snapshot (`/v1/loads`), a ZMQ load publisher for routers, and
a prefill busy clock explicitly intended for autoscalers. Neither engine
autoscales replicas or computes a P/D ratio. vLLM's capacity is profile-driven
(measured non-KV footprint); SGLang's is fraction-driven by default
(pre-weight-load baseline plus reserved memory), with an opt-in post-capture
path. Both require trace replay to validate a capacity plan.

## 11. Configuration / Compatibility

- vLLM: `--gpu-memory-utilization`, `--kv-cache-memory-bytes`,
  `--max-model-len`, `--max-num-seqs`, `--max-num-batched-tokens`,
  `--max-num-queued-reqs`, `--max-num-queued-tokens`,
  `--kv-transfer-config`.
  `vllm/config/cache.py:220-271` `vllm/config/scheduler.py:47-160`
- SGLang: `--mem-fraction-static`, `--max-total-tokens` (debug override),
  `--max-running-requests`, `--chunked-prefill-size`,
  `--max-mamba-cache-size`, `--disaggregation-mode`,
  `--disaggregation-transfer-backend`.
  `python/sglang/srt/arg_groups/fields/schedule.py:28-80`
  `python/sglang/srt/arg_groups/fields/disagg.py:55-100`
- Autoscaling integration points: vLLM Prometheus metrics and health
  endpoints; SGLang `/v1/loads`, the load publisher, and Prometheus metrics.
  Both require the orchestrator to own replica creation and routing.

## 12. Failure Modes / Diagnostics

- **Planned from peak FLOPS** -> real throughput far below the model; decode is
  HBM-bound. Re-measure tokens/s on the deployment.
- **Ignored prefix-cache hit rate** -> prefill overprovisioned. Measure hit
  rate and effective prefill tokens per request.
- **Ignored KV transfer bandwidth** -> P/D pools individually healthy but the
  handoff is the bottleneck. Watch transfer queue depth and latency.
- **P/D imbalance** -> one pool idle while the other queues. Use per-pool queue
  depth (`/v1/loads` disaggregation sections) and adjust the ratio.
- **Scaling on GPU utilization** -> utilization stays high while goodput falls
  because the queue is past the SLO knee. Scale on queue/latency, not
  utilization. `vllm/v1/metrics/loggers.py:541-572`
- **Cold-start ignored in scale-out** -> new replicas take minutes to load
  weights; capacity arrives after the burst. Use weight caching/preload and
  size headroom for load time. `../weight-memory/weight-loading.md`

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | fixed model/context | requests/s per replica | 待验证 | this protocol |
| any | BF16 | fixed SLO | goodput at replica count N | 待验证 | replay |
| prefill+decode | BF16 | P:D sweep | SLO-met ratio | 待验证 | this protocol |
| any | FP8 | long context | KV tokens per replica | 待验证 | memory planning |

Protocol: replay a production trace at peak; sweep replica count and P:D ratio;
record SLO-met goodput, cost per million tokens, queue depth, and KV usage.
Report model, context, cache hit rate, and hardware with every number.

## 14. Related Mechanisms

- `../weight-memory/gpu-memory-planning.md` — produces KV tokens per replica.
- `../reliability-capacity/admission-backpressure.md` — enforces the plan at runtime.
- `../reliability-capacity/failure-recovery.md` — headroom for failover.
- `../disaggregation/pd-disaggregation.md` — pool topology to size.
- `../routing-control-plane/request-routing.md` — routes to the planned replicas.
- `../observability/workload-dimensions.md` — the workload profile inputs.

## 15. Sources

- vLLM: `vllm/config/cache.py`, `vllm/config/scheduler.py`,
  `vllm/config/kv_transfer.py`, `vllm/v1/metrics/loggers.py`.
- SGLang: `python/sglang/srt/arg_groups/fields/schedule.py`,
  `python/sglang/srt/arg_groups/fields/disagg.py`,
  `python/sglang/srt/entrypoints/v1_loads.py`,
  `python/sglang/srt/managers/scheduler_components/load_publisher.py`,
  `python/sglang/srt/managers/scheduler_components/prefill_busy_clock.py`,
  `python/sglang/srt/observability/metrics_collector.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang
  `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
