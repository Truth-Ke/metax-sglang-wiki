---
id: mechanism.observability.communication
type: mechanism
domain: observability
family: metrics
title: Communication Metrics
aliases: [collective metrics, KV transfer metrics, 通信指标, 网络指标]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [network, synchronization]
scope: [rank-group, cluster, engine]
model_patterns: [dense, moe, mla, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: TPOT rises with TP/EP degree but the GPU kernels are unchanged.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Communication Metrics
## 1. Problem

TPOT rises with TP/EP degree but the GPU kernels are unchanged. The operator
needs to separate collective time from compute, and KV-transfer time from
prefill, before changing parallelism. A network stall and a slow rank look the
same in request metrics: both raise step time, both lower MFU, and both can
recover on their own.
## 2. First Principles

```text
T_collective ~= alpha + bytes / link_BW          (ring/tree)
bytes         = activation_bytes * (2*(N-1)/N)  (all-reduce)
overlap_ratio = T_comm_hidden / T_comm_total
```

Small messages are latency-bound (`alpha`); large MoE all-to-all is
bandwidth-bound. A collective also synchronizes: the step waits for the slowest
rank, so imbalance appears as communication time even when the wire is idle.
KV transfer is a point-to-point network operation with its own bootstrap,
allocation, and transfer phases.
## 3. Mechanism

There are three measurement surfaces:

1. **Wire-level**: NCCL/RDMA counters and per-collective timing, available from
   a profiler, not from either engine's Prometheus endpoint.
2. **Transfer-level**: KV connector histograms for bytes, duration, post time,
   failures, and queueing.
3. **Overlap-level**: whether communication hid under compute, inferred from
   iteration time versus kernel time, or from DBO/TBO schedules.
## 4. Algorithm / Dataflow

For a KV transfer: bootstrap the peer -> allocate destination blocks -> post the
transfer -> poll/wait for completion -> record bytes and duration -> release the
request. For a collective: issue on the communication stream, record an event,
and (optionally) mark an NVTX range so a trace can attribute it to a layer.
## 5. Data Structures / Tensor Layout
- vLLM: connector-specific stats objects (`NixlKVConnectorStats`,
  `MooncakeKVConnectorStats`) with transfer-time and bytes histograms;
  `EngineState.request_counts` includes waiting/running but not wire time.
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py:25`,
  `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py:58`
- SGLang: `SchedulerStats` fields `kv_transfer_speed_gb_s`,
  `kv_transfer_latency_ms`, queue depths, and failure counters; EPLB
  `balancedness` summary.
## 6. Cost Model
- **Latency**: `alpha` per collective; more ranks or more collectives per layer
  raise it.
- **Bandwidth**: bytes scale with hidden size, tokens, and TP/EP degree.
- **Queueing**: KV transfers queue behind block allocation and bootstrap; a
  fast wire can still show high latency.
- **When it helps**: TP/EP/DCP tuning, P/D transfer debugging, MoE imbalance.
- **When it does not**: single-GPU or TP=1 without P/D; there is no collective
  or transfer to measure.
## 7. When It Helps / When It Does Not

Transfer histograms help P/D deployments and disaggregated prefill. Collective
timing requires a profiler; the engines do not export per-collective Prometheus
metrics. EPLB balancedness helps MoE expert-parallel imbalance, which otherwise
looks like a communication stall because the slowest expert rank gates the
all-to-all.
## 8. vLLM Implementation
- There is no first-class collective latency/bytes metric at this pin: a search
  across `vllm/v1/metrics/`, `vllm/distributed/` for `all_reduce` metric names
  finds no Prometheus gauge/histogram. Collective attribution comes from the
  profiler (`vllm/config/profiler.py:66-110`) or external NCCL/DCGM counters.
- NIXL KV transfers export `vllm:nixl_xfer_time_seconds`,
  `vllm:nixl_post_time_seconds`, `vllm:nixl_bytes_transferred`, and failure
  counters (`vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py:190-230`;
  organized in
  [3244a2e](https://github.com/vllm-project/vllm/commit/3244a2ebf25d3896c04828b6ce073ef7848ebdc9)).
- Mooncake exports `vllm:mooncake_xfer_time_seconds`,
  `vllm:mooncake_bytes_transferred`, failed transfers/recvs, and descriptor
  counts (`vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py:198-250`;
  [01ab876](https://github.com/vllm-project/vllm/commit/01ab87600e046fe76b259cdae63f7bf444cbea3a)).
- The Rust frontend records Mooncake/NIXL connector metrics as well
  ([ae2d1ca](https://github.com/vllm-project/vllm/commit/ae2d1ca96fa2a98f92c775acfe8a154748495a27)).
- DP coordination performs a periodic all-reduce of unfinished work; the wave
  state is visible through the coordinator, but the collective duration is not
  exported (`vllm/v1/engine/core.py:2933-2954`,
  `vllm/v1/engine/coordinator.py:360-460`).
- DBO overlaps MoE dispatch/combine or TP all-reduce with the other ubatch's
  compute; the overlap schedule is the DBO design added in
  [c50901f](https://github.com/vllm-project/vllm/commit/c50901f3b96418c600d4dc20188360cd7a7b1145)
  (`vllm/v1/worker/gpu/ubatch_utils.py:308-520`).
  Its benefit is measured by iteration time, not by a communication metric.
- MFU read/write byte counters estimate HBM traffic, not network traffic; do
  not use them as a link-utilization signal
  (`vllm/v1/metrics/perf.py:1765-1795`).
## 9. SGLang Implementation
- KV transfer speed, latency, and size are histograms:
  `sglang:kv_transfer_speed_gb_s`,
  `sglang:kv_transfer_latency_ms`, and `sglang:kv_transfer_total_mb`
  (`python/sglang/srt/observability/metrics_collector.py:693-760`;
  [f600866](https://github.com/sgl-project/sglang/commit/f600866a44240c29453ac8d3ff559ea34d3bd706)).
- Bootstrap and allocation waits have separate histograms,
  `sglang:kv_transfer_bootstrap_ms` and `sglang:kv_transfer_alloc_ms`, so a slow
  transfer can be split into control-plane and data-plane time
  (`python/sglang/srt/observability/metrics_collector.py:744-756`).
- Failures and retries are counted:
  `sglang:num_bootstrap_failed_reqs_total`,
  `sglang:num_transfer_failed_reqs_total`, and
  `sglang:num_prefill_retries_total`
  (`python/sglang/srt/observability/metrics_collector.py:729-744`).
- P/D bootstrap and transfer metrics were fixed and expanded in
  [c03deb8](https://github.com/sgl-project/sglang/commit/c03deb81751b7872b8895bb932e77b0a243104a9).
- Expert-parallel imbalance is summarized by `sglang:eplb_balancedness`,
  labeled by forward mode, only on `moe_ep_rank == 0`
  (`python/sglang/srt/observability/metrics_collector.py:1110-1115`,
  `python/sglang/srt/observability/metrics_collector.py:1631-1636`).
- DP load snapshots carry per-rank request/token counts and timestamps; they
  are the routing-visible side of communication, not wire time
  (`python/sglang/srt/managers/load_snapshot.py:210-240`).
- Scheduler stage wall time distinguishes `run_batch` from idle, but the wire
  time inside a collective is not separated; use a profiler/NVTX for that
  (`python/sglang/srt/observability/scheduler_stage_metrics.py:27-80`).
- No collective latency/bytes histogram exists in SGLang either; a search for
  `all_reduce` metric definitions in
  `python/sglang/srt/observability/metrics_collector.py:350-1200` finds none.
## 10. Comparison

| Surface | vLLM | SGLang |
|---|---|---|
| Collective latency/bytes | profiler only | profiler only |
| KV transfer duration/bytes | NIXL, Mooncake histograms | `kv_transfer_*` histograms |
| Transfer phases | connector-specific | bootstrap, alloc, transfer split |
| Transfer failures | NIXL/Mooncake counters | bootstrap/transfer/retry counters |
| EP imbalance | none in core metrics | `eplb_balancedness` summary |
| DP coordination | wave all-reduce, no duration metric | MLP sync + load snapshot |

SGLang exposes more transfer-phase detail and an EP balance metric; vLLM's
communication observability is connector-specific plus profiler.
## 11. Configuration / Compatibility
- vLLM: enable the connector's stats with the connector (NIXL/Mooncake); use
  `--profiler-config` for collective traces
  (`vllm/config/profiler.py:66-110`).
- SGLang: `--enable-metrics` for transfer histograms;
  `--expert-balancedness-report-mode prometheus` with EP (e.g.
  `--moe-a2a-backend deepep`) for `sglang:eplb_balancedness`; profiler
  start/stop API for traces.
  `python/sglang/srt/arg_groups/fields/exec_.py:1098-1102`
- Neither engine exports NIC/HCA throughput or RDMA completion counters;
  those come from the cluster fabric exporter.
## 12. Failure Modes / Diagnostics
- **High KV latency, low transfer speed** -> wire or congestion; check bytes
  and speed histograms, then NIC counters.
- **High KV latency, normal speed** -> bootstrap/alloc queueing; check the
  bootstrap and alloc histograms.
- **Step time high with normal kernels** -> collective or imbalance; profile
  the collective and check EPLB balancedness.
- **DP rank lag** -> one rank's queue or transfer is slow; compare per-rank
  load snapshots.
- **Transfer failures rise** -> check `num_transfer_failed_reqs_total` and
  connector logs; retries may mask the first failure.
## 13. Performance Evidence

No measured collective or transfer number exists in either pinned repository;
all claims are 待验证. The KV transfer metric commits add observability only
([f600866](https://github.com/sgl-project/sglang/commit/f600866a44240c29453ac8d3ff559ea34d3bd706),
[c03deb8](https://github.com/sgl-project/sglang/commit/c03deb81751b7872b8895bb932e77b0a243104a9)).
## 14. Related Mechanisms
- `measured_by` [Communication Cost Model](../communication/communication-cost.md) —
  bytes and latency terms.
- `measured_by` [KV Handoff](../disaggregation/kv-handoff.md) — transfer
  histograms are its evidence.
- `measured_by` [Expert Parallelism](../parallelism/expert-parallelism.md) —
  EPLB balancedness.
- `uses` [Communication/Compute Overlap](../communication/communication-overlap.md) —
  overlap ratio needs both streams timed.
- `failure_mode` [Diagnosis Maps](./diagnosis-maps.md) — step-time path.
## 15. Sources
- vLLM: `vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py`,
  `vllm/distributed/kv_transfer/kv_connector/v1/mooncake/stats.py`,
  `vllm/v1/engine/core.py`, `vllm/config/profiler.py`.
- SGLang: `python/sglang/srt/observability/metrics_collector.py`,
  `python/sglang/srt/managers/load_snapshot.py`,
  `python/sglang/srt/observability/scheduler_stage_metrics.py`.
- Commits: vLLM
  [3244a2e](https://github.com/vllm-project/vllm/commit/3244a2ebf25d3896c04828b6ce073ef7848ebdc9),
  [01ab876](https://github.com/vllm-project/vllm/commit/01ab87600e046fe76b259cdae63f7bf444cbea3a);
  SGLang
  [f600866](https://github.com/sgl-project/sglang/commit/f600866a44240c29453ac8d3ff559ea34d3bd706),
  [c03deb8](https://github.com/sgl-project/sglang/commit/c03deb81751b7872b8895bb932e77b0a243104a9).
