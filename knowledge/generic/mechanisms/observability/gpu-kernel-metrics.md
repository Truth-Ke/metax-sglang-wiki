---
id: mechanism.observability.gpu-kernel
type: mechanism
domain: observability
family: metrics
title: GPU and Kernel Metrics
aliases: [MFU, GPU utilization, CUDA graph stats, kernel timing, GPU 指标]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [gpu, engine]
model_patterns: [dense, gqa, mla, moe, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Throughput is low but the scheduler says the batch is full.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# GPU and Kernel Metrics
## 1. Problem

Throughput is low but the scheduler says the batch is full. The operator needs
to know whether the GPU is compute-bound, HBM-bound, launch-bound, or simply
idle between steps. Request metrics cannot answer this: a kernel can be 30%
slower while TTFT and ITL stay inside their SLOs, and a GPU can be 100% busy
running tiny kernels at low utilization.
## 2. First Principles

```text
MFU       = achieved_FLOPs / peak_FLOPs
MBU       = achieved_bytes / peak_bytes
occupancy = active warps / max warps
step_time = sum(kernel_time) + gaps
```

MFU and MBU are analytic: the engine estimates the model's FLOPs and bytes per
token, then divides by elapsed GPU time. They are only as good as the model
estimate (MoE routing, attention sparsity, quantization change it). A kernel
trace gives ground truth but costs storage and perturbs timing.
## 3. Mechanism

Three layers:

1. **Cheap counters**: per-iteration GPU elapsed time, token counts, CUDA-graph
   pass counts, scheduler stage wall time.
2. **Analytic efficiency**: estimated FLOPs/read/write bytes per GPU, exposed
   as counters so `rate(...)/peak` gives MFU/MBU.
3. **Profiling**: torch/CUDA/Proton traces, NVTX ranges, and per-kernel
   durations for a bounded window.
## 4. Algorithm / Dataflow

Per iteration: record CUDA events before the forward and after sampling; build
an iteration record with token counts; on completion, read the elapsed time
non-blockingly and emit it. For MFU, compute the model's per-token FLOPs and
bytes once at startup, add per-batch attention/KV terms, increment counters.
Profiling starts on demand, writes a rank-qualified trace, and stops without
draining the engine.
## 5. Data Structures / Tensor Layout
- vLLM: `SchedulerIterationDetails` (`num_ctx_*`, `num_generation_*`,
  `elapsed_ms`); `CUDAGraphStat` (`num_unpadded_tokens`, `num_padded_tokens`,
  `num_paddings`, `runtime_mode`); `PerfStats` (`num_flops_per_gpu`,
  `num_read_bytes_per_gpu`, `num_write_bytes_per_gpu`).
- SGLang: `SchedulerStats` forward/occupancy fields; per-stage wall-time
  buckets keyed by `(stage, forward_overlap)`; `ForwardPassMetrics` ZMQ struct.
## 6. Cost Model
- **Overhead**: CUDA event pairs are cheap but can serialize if read
  synchronously; the engines defer reading until the event completes.
- **Accuracy**: analytic MFU ignores routing imbalance and sparse attention;
  wall-clock occupancy includes host gaps if measured on the wrong stream.
- **When it helps**: distinguishing compute vs memory vs launch bottleneck,
  and validating that a kernel change moved the needle.
- **When it does not**: attributing a specific kernel; use a profiler.
## 7. When It Helps / When It Does Not

Iteration timing and MFU help at steady state for capacity and regression
checks. CUDA-graph stats help when batch-size padding changes. They do not
replace a trace for a one-off regression: MFU can drop because the model
estimate is wrong, not because the GPU is slower.
## 8. vLLM Implementation
- MFU metrics are opt-in with `--enable-mfu-metrics`
  (`vllm/config/observability.py:93-94`). The analytic estimator defines
  `PerfStats` and computes prefill/decode FLOPs and bytes per GPU
  (`vllm/v1/metrics/perf.py:5-8`, `vllm/v1/metrics/perf.py:90-150`,
  `vllm/v1/metrics/perf.py:1580-1730`); added in
  [a0b782f](https://github.com/vllm-project/vllm/commit/a0b782f9ccd02add3516f074de163c9847686066).
- The counters `vllm:estimated_flops_per_gpu_total`,
  `vllm:estimated_read_bytes_per_gpu_total`, and
  `vllm:estimated_write_bytes_per_gpu_total` are defined at
  `vllm/v1/metrics/perf.py:1765-1795`; the doc shows the
  `rate(...)/peak` PromQL pattern
  (`vllm/v1/metrics/perf.py:1740-1755`).
- Iteration records carry `elapsed_ms` measured by CUDA events around
  `execute_model` and `sample_tokens`; reading is deferred so the step never
  waits (`vllm/v1/worker/iteration_timing.py:1-13`,
  `vllm/v1/worker/iteration_timing.py:79-81`;
  [b24eda7](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b)).
- CUDA-graph padding stats record unpadded/padded tokens, padding count, and
  runtime mode (`vllm/compilation/cuda_graph.py:32-36`); they are opt-in via
  `--cudagraph-metrics` (default off), and the logger aggregates them into a
  table (`vllm/config/observability.py:84`,
  `vllm/v1/metrics/loggers.py:136-140`,
  `vllm/v1/metrics/loggers.py:254-257`; added in
  [69520bc](https://github.com/vllm-project/vllm/commit/69520bc695ff8fa7fda66ef7c1a16761824ad354)).
- Profiling is configured with `--profiler-config.profiler {torch,cuda,proton}`
  and `torch_profiler_dir`; the worker creates a rank-qualified trace on
  `start_profile` (`vllm/config/profiler.py:66-110`,
  `vllm/v1/worker/gpu_worker.py:1600-1650`,
  `vllm/entrypoints/serve/profile/api_router.py:38-46`).
- vLLM has no GPU SM-utilization gauge at this pin. A search for `utilization`
  in `vllm/v1/metrics/loggers.py:1-120` finds only memory utilization and MFU;
  SM occupancy must come from a profiler or an external DCGM exporter.
## 9. SGLang Implementation
- `sglang:forward_execution_seconds_total` accumulates GPU-busy forward time
  labeled by `ForwardMode`; its ratio to wall time is the engine's occupancy
  signal (`python/sglang/srt/observability/metrics_collector.py:1139-1143`,
  `python/sglang/srt/observability/metrics_collector.py:1694-1704`).
- Scheduler stage wall time is exported as
  `sglang:scheduler_stage_seconds_total`, split by stage (`recv_requests`,
  `process_input_requests`, `get_next_batch_to_run`, `process_queue`,
  `run_batch`, `process_batch_result`, `idle`) and by sampled forward overlap
  (`partial`/`full`/`none`)
  (`python/sglang/srt/observability/scheduler_stage_metrics.py:27-80`,
  `python/sglang/srt/observability/metrics_collector.py:1155-1176`;
  [010dc95](https://github.com/sgl-project/sglang/commit/010dc955be76cfb07693d2b988023f6b7d30130e),
  [4a4dad1](https://github.com/sgl-project/sglang/commit/4a4dad1cf119ba48627419d0689afbf1378d260d)).
- `sglang:fwd_occupancy` is the forward-pass GPU occupancy percentage from the
  device timer; it is separate from the legacy/dead `sglang:utilization`, whose
  SLO field has no setter at this pin (its formula is the SLO/queue ratio)
  (`python/sglang/srt/observability/metrics_collector.py:765-777`;
  [890a960](https://github.com/sgl-project/sglang/commit/890a9605ce4f90766ba9005b03d9ff90d3c6e59b),
  [5081c06](https://github.com/sgl-project/sglang/commit/5081c063c0105363ac01acf051fd94dd44ddd915)).
- MFU support is opt-in with `--enable-mfu-metrics`
  (`python/sglang/srt/arg_groups/fields/observability.py:73`). The reporter
  estimates prefill/decode FLOPs and read/write bytes
  (`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:659-720`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py:830-840`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py:920-930`)
  and increments the counters at
  `python/sglang/srt/observability/metrics_collector.py:1726-1743`
  ([c32ee48](https://github.com/sgl-project/sglang/commit/c32ee488863a3950e98750320b7ddfcb07b99783)).
- CUDA-graph use is visible per batch (`sglang:is_cuda_graph`) and as a counter
  by mode (`sglang:cuda_graph_passes_total`)
  (`python/sglang/srt/observability/metrics_collector.py:814-825`,
  `python/sglang/srt/observability/metrics_collector.py:1623-1629`).
- `sglang:utilization` is computed as
  `max(num_running / max_running_under_SLO, token_usage / 0.9)`, but the SLO
  field has no setter at this pin, so it can read 0; use
  `forward_execution_seconds_total` instead
  (`python/sglang/srt/managers/scheduler_components/metrics_reporter.py:1295-1306`,
  `python/sglang/srt/observability/metrics_collector.py:765-770`).
- Profiling is managed by `SchedulerProfilerManager`, migrated in
  [b0a5115](https://github.com/sgl-project/sglang/commit/b0a511560cbd2f020387fad95ea97a82a21416cd);
  per-iteration metrics can also be streamed over ZMQ
  (`python/sglang/srt/observability/forward_pass_metrics.py:1-20`;
  [e86fb42](https://github.com/sgl-project/sglang/commit/e86fb427361b2a1269c0e21248a1cc0a6b62d2cc)).
## 10. Comparison

| Aspect | vLLM | SGLang |
|---|---|---|
| GPU time per iteration | CUDA-event `elapsed_ms` | `forward_execution_seconds_total` + device timer |
| Host stage time | iteration details and logger | `scheduler_stage_seconds_total` by stage |
| MFU | analytic `PerfStats`, opt-in | analytic estimator, opt-in |
| CUDA graph | padding table/log | `is_cuda_graph` gauge + pass counter |
| SM utilization | none (external) | `fwd_occupancy` (device timer) |
| Profiler | torch/CUDA/Proton via API | `SchedulerProfilerManager` |

vLLM measures the whole iteration including host gaps; SGLang separates GPU
busy time from scheduler stage time, which makes host-bound and GPU-bound cases
distinguishable without a trace.
## 11. Configuration / Compatibility
- vLLM: `--enable-mfu-metrics`, `--cudagraph-metrics`,
  `--enable-logging-iteration-details`, `--profiler-config.profiler`,
  `--profiler-config.torch_profiler_dir`
  (`vllm/config/observability.py:84-105`,
  `vllm/config/profiler.py:66-80`).
- SGLang: `--enable-mfu-metrics`, `--enable-metrics`, profiler start/stop API,
  `SGLANG_ENABLE_NVTX_SCHEDULER`, `SGLANG_ENABLE_NVTX_OPERATIONS`, and
  `SGLANG_ENABLE_NVTX_FORWARD`, plus stage metrics
  flags (`python/sglang/srt/arg_groups/fields/observability.py:73`,
  `python/sglang/srt/environ.py:533-535`,
  `python/sglang/srt/observability/scheduler_stage_metrics.py:23-40`).
- MFU assumes a dense transformer estimate; MoE, MLA, sparse attention, and
  quantization make it an approximation that must be validated against a trace.
## 12. Failure Modes / Diagnostics
- **MFU > 100%** -> model estimate is wrong (MoE/sparse/quantized path).
- **GPU busy but tokens/s low** -> small kernels or padding; check CUDA-graph
  pass counts and iteration token histogram.
- **Iteration elapsed >> kernel sum** -> host gaps; check scheduler stage time
  and async scheduling.
- **`sglang:utilization` stuck at 0** -> known dead chain; use forward execution
  ratio.
- **Profiler changes latency** -> expected; profile a bounded window on one
  rank.
## 13. Performance Evidence

No measured MFU or occupancy value is recorded in either pinned repository; all
quantitative claims are 待验证. The MFU features are analytic and their commits
carry no gpu/dtype/shape benchmark
([a0b782f](https://github.com/vllm-project/vllm/commit/a0b782f9ccd02add3516f074de163c9847686066),
[c32ee48](https://github.com/sgl-project/sglang/commit/c32ee488863a3950e98750320b7ddfcb07b99783)).
## 14. Related Mechanisms
- `measured_by` [GPU and kernel execution](../kernel-gpu/gemm-gemv.md) — MFU is
  the aggregate signal for GEMM/GEMV efficiency.
- `uses` [CUDA Graph](../graph-compile/cuda-graph.md) — padding and graph mode
  explain iteration time changes.
- `uses` [Microbatch Overlap](../scheduling/microbatch-overlap.md) — async
  scheduling moves host time out of the GPU gap.
- `failure_mode` [Diagnosis Maps](./diagnosis-maps.md) — "throughput low" path.
- `measured_by` [End-to-end Metrics](./end-to-end-metrics.md) — correlates GPU
  time with TTFT/TPOT.
## 15. Sources
- vLLM: `vllm/v1/metrics/perf.py`, `vllm/v1/worker/iteration_timing.py`,
  `vllm/compilation/cuda_graph.py`, `vllm/config/profiler.py`.
- SGLang: `python/sglang/srt/observability/metrics_collector.py`,
  `python/sglang/srt/observability/scheduler_stage_metrics.py`,
  `python/sglang/srt/observability/forward_pass_metrics.py`,
  `python/sglang/srt/managers/scheduler_components/metrics_reporter.py`.
- Commits: vLLM
  [a0b782f](https://github.com/vllm-project/vllm/commit/a0b782f9ccd02add3516f074de163c9847686066),
  [69520bc](https://github.com/vllm-project/vllm/commit/69520bc695ff8fa7fda66ef7c1a16761824ad354),
  [b24eda7](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b);
  SGLang
  [010dc95](https://github.com/sgl-project/sglang/commit/010dc955be76cfb07693d2b988023f6b7d30130e),
  [890a960](https://github.com/sgl-project/sglang/commit/890a9605ce4f90766ba9005b03d9ff90d3c6e59b),
  [c32ee48](https://github.com/sgl-project/sglang/commit/c32ee488863a3950e98750320b7ddfcb07b99783),
  [b0a5115](https://github.com/sgl-project/sglang/commit/b0a511560cbd2f020387fad95ea97a82a21416cd).
