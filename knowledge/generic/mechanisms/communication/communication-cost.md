---
id: mechanism.communication.cost
type: mechanism
domain: communication
family: cost-model
title: Communication Cost Model
aliases: [collective cost, transfer cost, bytes per token, overlap ratio]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [network, synchronization]
scope: [operator, layer, rank-group, cluster]
model_patterns: [dense, moe, mla, multi-stage]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Operators need to know whether a step is compute-bound or communication-bound before changing a flag.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Communication Cost Model

## 1. Problem

Operators need to know whether a step is compute-bound or communication-bound
before changing a flag. Without a cost model, every regression is diagnosed by
bisecting configs: TPOT grows with TP, prefill tail tracks the largest request,
or a KV handoff adds a fixed latency to TTFT (magnitude 待验证). The cost model
predicts which term dominates and which lever moves it.

## 2. First Principles

For a collective on `N` ranks with message `S` bytes, per-link bandwidth `B`,
per-message latency `α`:

```
T_collective = α · rounds(N, algorithm) + bytes(N, algorithm, S) / B
```

For a KV handoff of `P` pages with per-page item length `L` and replica factor
`r`:

```
Bytes = P · L · r
T_handoff = alloc_wait + post_time + Bytes / B_effective + completion_latency
```

For a step with compute `C` and communication `K`:

```
T_step = C + K                     (no overlap)
T_step = max(C, K) + ε             (perfect overlap)
T_step = max(C(1+c_sm), K) + ε     (real overlap, SM contention c_sm)
```

Three corrections matter in practice:

- **Topology**: `B` is the minimum over hops, and cross-node adds per-hop
  latency; use the inter-node number for any group that crosses a node.
- **Message size**: below a threshold, `α · rounds` dominates and the byte term
  is noise; above it, the byte term dominates. The crossover is where the two
  terms are equal.
- **Queueing**: when many requests share a NIC/collective, the effective
  bandwidth is `B / concurrency` until the link saturates; the added term is a
  queueing delay, not a transfer time.

## 3. Mechanism

A communication cost model is a table of `(primitive, algorithm, N, S,
topology) → (bytes, rounds)` plus a calibration of `B` and `α` for each link.
The runtime uses it in two places: to choose a backend/algorithm (size-gated
dispatch) and to report measured bytes/latency per request. The model is only
useful if bytes are counted the same way the transport counts them — including
aux state, replica factors and padding.

## 4. Algorithm / Dataflow

1. Enumerate the collectives and transfers in one step (TP all-reduce per
   layer, MoE all-to-all, PP send/recv, KV handoff).
2. For each, compute `bytes` and `rounds` from the shape and the chosen
   algorithm; sum over layers for the step.
3. Calibrate `B` from a known-size transfer or a link spec; calibrate `α` from
   a small-message all-reduce.
4. Compare `ΣK` with `C`; if `ΣK > C`, the step is communication-bound and
   overlap cannot save it.
5. Attribute measured time to terms using the runtime's own counters
   (transfer latency, post time, bytes) rather than wall-clock deltas.

## 5. Data Structures / Tensor Layout

- vLLM `KVConnectorStats` carries a `dict[str, Any]` of observations per
  interval, reduced and exported as Prometheus histograms; NIXL adds
  `xfer_time` and `post_time`.
  `vllm/distributed/kv_transfer/kv_connector/v1/metrics.py:19-177`,
  `docs/features/nixl_connector_usage.md:490-508`
- SGLang `KVTransferMetric`: `transfer_latency_s`, `alloc_latency_s`,
  `transfer_total_bytes`; backends that cannot isolate a term leave it `None`.
  `python/sglang/srt/disaggregation/base/conn.py:51-57`
- SGLang computes `total_bytes = kv_indices · kv_item_len +
  state_indices · state_item_len`, multiplied by an MLA replica factor.
  `python/sglang/srt/disaggregation/common/conn.py:2645-2656`
- SGLang derives `speed_gb_s = (total_mb / 1024) / transfer_latency_s`, which
  is the empirical `B_effective` for the transfer.
  `python/sglang/srt/observability/req_time_stats.py:1008-1032`

## 6. Cost Model

- Compute: `C` from the roofline of the step (GEMM + attention kernels).
- Memory: activation/workspace plus registered communication buffers; a
  one-shot algorithm multiplies peer-visible space by `N`.
- Communication: `Σ (α·rounds + bytes/B)` over collectives and transfers.
- Overlap ratio: `K / C`; `≤0.5` overlap saves little, `≈1` saves up to half,
  `≥2` communication remains critical.
- When it helps to model: capacity planning, choosing TP/EP degrees, predicting
  whether a KV handoff will fit the TTFT budget.
- When it does not: if the measured `B` is already link-saturated, the model
  cannot distinguish queueing from a bad algorithm without per-op counters.

## 7. When It Helps / When It Does Not

- Helps: predicting TPOT vs TP; sizing prefill/decode pools; deciding whether
  to enable staging for heterogeneous TP; deciding whether a KV connector is
  worth its post-time.
- Does not help: workloads whose bytes change every step (variable-length
  decode with speculative tokens) unless the model is evaluated per step.
- Model dependence: MoE all-to-all bytes scale with tokens × top-k × hidden;
  MLA KV handoff bytes scale with pages × head-dim × layers; dense TP
  all-reduce scales with hidden × batch.

## 8. vLLM Implementation

- Connector stats are per-interval observations reduced to a single object and
  exported as Prometheus histograms, so the model can be checked against
  measurements. [a3d087adeca](https://github.com/vllm-project/vllm/commit/a3d087adecadd4f6f83b72181ade40ec2de92aef)
  `vllm/distributed/kv_transfer/kv_connector/v1/metrics.py:19-177`
- NIXL exposes per-transfer `xfer_time_seconds` and `post_time_seconds`
  histograms, separating data movement from descriptor submission.
  `docs/features/nixl_connector_usage.md:507-508`
- Transfer polling between steps changes the effective latency term: a
  completed transfer is noticed at the next poll, not at a blocking wait.
  [9fe4317d5d3](https://github.com/vllm-project/vllm/commit/9fe4317d5d3392f0d3a0bb214e571a28aa5a1bcd)
  `vllm/v1/worker/gpu/kv_connector.py:276-303`
- Connectors that declare registered KV memory avoid a per-transfer
  registration cost; this changes `post_time`, not `bytes`.
  [0a37f464dac](https://github.com/vllm-project/vllm/commit/0a37f464dacf1357b45fdfe4176250dc8d8f0dba)
  `vllm/config/kv_transfer.py:190-206`
- The all-reduce backend choice is itself a byte-range table, i.e. an embedded
  cost model for the crossover between custom AR and symmetric memory.
  `vllm/distributed/device_communicators/all_reduce_utils.py:110-152`

## 9. SGLang Implementation

- `KVTransferMetric` records bytes and latency per request; the observability
  layer turns them into `latency_ms`, `total_mb`, `speed_gb_s`.
  [163bf1ba714](https://github.com/sgl-project/sglang/commit/163bf1ba7143fe612124598f485b670fdd5bf1c1)
  `python/sglang/srt/disaggregation/base/conn.py:51-57`,
  `python/sglang/srt/observability/req_time_stats.py:1008-1032`
- Byte accounting includes KV indices, auxiliary state indices and the MLA
  replica factor; omitting any of them underestimates the transfer.
  `python/sglang/srt/disaggregation/common/conn.py:2645-2656`
- Incremental transfer sends only the pages a decode prefix does not already
  have, which changes `P` in the byte formula.
  [9a5450ad738](https://github.com/sgl-project/sglang/commit/9a5450ad7386a12fc1ea0082dbb28ae21355ddda)
  `python/sglang/srt/disaggregation/decode.py:1837-1885`
- Staging vectorization reduces the number of RDMA requests from
  `O(tokens · layers)` to `O(layers)`, changing the latency term without
  changing bytes. [37a52b4427c](https://github.com/sgl-project/sglang/commit/37a52b4427ce61a5b5094c39dbf76b0c99078ecd)
  `python/sglang/srt/disaggregation/common/staging_buffer.py:1-11`
- DCP packing merges per-rank slices into destination-contiguous RDMA blocks,
  again reducing request count rather than bytes.
  [3760296be81](https://github.com/sgl-project/sglang/commit/3760296be814ddf8b3303a898b36f10108a28571)
  `python/sglang/srt/disaggregation/common/dcp_pack.py:1-40`
- MSCCL++ tunes its algorithm table by message size, an explicit
  `(bytes → algorithm)` cost model. `python/sglang/srt/distributed/device_communicators/pymscclpp.py:33-70`

## 10. Comparison

vLLM models transfer cost in connector stats plus NIXL telemetry and keeps
collective cost implicit in byte-range dispatch tables. SGLang models the
transfer explicitly as `(latency, bytes, speed)` per request and derives
`B_effective` at runtime; its staging/Packing optimizations target the request
count term, which vLLM addresses through connector-specific batching. Both use
byte-range tables for collective selection but neither exposes a single unified
step-level cost model.

## 11. Configuration / Compatibility

- vLLM: connector stats are enabled per connector; Prometheus export requires
  the metrics endpoint. `docs/features/nixl_connector_usage.md:490-508`
- SGLang: `enable_metrics` gates observation; a backend that cannot isolate
  latency leaves the field `None` rather than reporting a wrong value.
  `python/sglang/srt/disaggregation/base/conn.py:51-57`
- SGLang: staging is bypassed automatically when prefill and decode use the
  same TP size, even if enabled.
  `docs/docs/advanced_features/pd_disaggregation.mdx:401`

## 12. Failure Modes / Diagnostics

- Reported speed is far below the link spec: check whether bytes include aux
  state and replica factor; a missing term inflates `GB/s`.
  `python/sglang/srt/disaggregation/common/conn.py:2645-2656`
- Transfer latency includes allocation wait: use `alloc_latency_s` to separate
  it from `transfer_latency_s`. `python/sglang/srt/disaggregation/base/conn.py:51-57`
- A step is slower than the model predicts: check for queueing (multiple
  requests per NIC) and for SM contention from an SM-based collective.
- Overlap does not reduce `T_step`: compute `K/C`; if `K ≥ C`, the
  communication is still critical. See [Communication/Compute Overlap](communication-overlap.md).

## 13. Performance Evidence

- SGLang documents 2–5× throughput improvement for the GPU staging buffer over
  per-token slice transfer at high concurrency, matching homogeneous TP within
  ~5%. gpu: 未注明; dtype: 未注明; shape: 异构 TP、高并发; metric: 吞吐;
  value: 2–5×; source: `docs/docs/advanced_features/pd_disaggregation.mdx:399`
  （文档口径，未附原始测量表）。
- SGLang `transfer_speed_gb_s` is a runtime-derived metric, not a benchmark
  result; use it to calibrate `B_effective` per deployment.
  `python/sglang/srt/observability/req_time_stats.py:1020-1032`
- 端到端预测误差：待验证（本次未运行 benchmark）。

## 14. Related Mechanisms

- uses: [Communication Primitives](communication-primitives.md),
  [Collective Algorithms](collective-algorithms.md),
  [Interconnect and Network](interconnect-network.md)
- measured_by: [Communication Metrics](../observability/communication-metrics.md)
- constrains: [P/D Transfer Optimization](../disaggregation/pd-transfer-optimization.md)
- alternative_to: [Latency, Throughput, Goodput](../../concepts/latency-throughput-goodput.md)
  的经验调参（成本模型用于先验，实测用于校准）

## 15. Sources

- vLLM: `vllm/distributed/kv_transfer/kv_connector/v1/metrics.py`,
  `vllm/distributed/device_communicators/all_reduce_utils.py`,
  `docs/features/nixl_connector_usage.md`.
- SGLang: `python/sglang/srt/disaggregation/base/conn.py`,
  `python/sglang/srt/disaggregation/common/conn.py`,
  `python/sglang/srt/observability/req_time_stats.py`,
  `python/sglang/srt/disaggregation/common/staging_buffer.py`.
- Commits are inline above; no external paper was used.
