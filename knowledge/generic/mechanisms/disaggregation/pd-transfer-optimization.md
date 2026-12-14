---
id: mechanism.disaggregation.pd-transfer
type: mechanism
domain: disaggregation
family: kv-transfer
title: P/D Transfer Optimization
aliases: [KV transfer optimization, staging buffer, RDMA KV, chunked KV transfer]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [network, synchronization, kernel-launch]
scope: [engine, replica, rank-group]
model_patterns: [dense, moe, mla, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A correct handoff can still be slow: per-token slice transfer turns one request into `tokens × layers` small RDMA requests, a layout mismatch forces a gather/scatter on the critical path, or the'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# P/D Transfer Optimization

## 1. Problem

A correct handoff can still be slow: per-token slice transfer turns one request
into `tokens × layers` small RDMA requests, a layout mismatch forces a
gather/scatter on the critical path, or the transfer waits for the entire
prefill to finish instead of starting per chunk. The symptom is a TTFT that
grows faster than KV bytes, or a transfer bandwidth far below the NIC line
rate. This page covers the transport-side levers that make the handoff faster
without changing the protocol.

## 2. First Principles

Per-request transfer cost:

```
T = post_overhead · N_requests + bytes / B + scatter_gather + completion
```

- `N_requests` matters because each RDMA request has a fixed post/completion
  cost; batching pages into contiguous blocks reduces `N_requests` without
  changing bytes.
- `bytes/B` is fixed by the model and page layout; only compression (KV dtype)
  or partial transfer (prefix reuse) changes it.
- `scatter_gather` appears when producer and consumer layouts differ (different
  TP, page size, head sharding); staging converts many small copies into a
  bulk copy but adds GPU kernels.
- `completion` is the tail: the last page gates decode's first step, so
  chunking can start decode earlier only if the protocol allows partial use.

Zero-copy means the transport writes directly into the consumer's KV pages (or
reads from the producer's), so no host bounce buffer and no extra copy. Any
staging buffer is by definition not zero-copy and must earn its cost by
reducing request count.

## 3. Mechanism

Three orthogonal optimizations: (1) **registration** — make KV pages visible to
the NIC once, not per transfer; (2) **batching/packing** — group pages into
contiguous descriptors so one request moves many pages; (3) **scheduling** —
post the transfer asynchronously and overlap it with the next prefill chunk or
with decode preparation. A fourth, layout-aware re-sharding, handles different
P/D TP by slicing or gathering KV heads before/after the transfer.

## 4. Algorithm / Dataflow

1. At startup, register KV pool memory with the transport (or export a VMM
   handle) and exchange the registration with peers.
2. At request time, the producer builds a descriptor list: (source offset,
   destination offset, length) per page/region.
3. If the layouts differ, either re-shard on the fly (slice descriptors) or
   gather into a staging buffer, transfer, then scatter on the consumer.
4. Post the descriptor batch asynchronously; overlap with compute.
5. Poll or receive completion; only then mark the destination usable.
6. Reuse descriptors and registrations across requests to avoid re-post cost.

## 5. Data Structures / Tensor Layout

- vLLM NIXL registers per-layer KV regions and exchanges `block_lens` and
  layout metadata; MLA regions are flagged per region (replicate vs shard).
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:560-760`,
  `:1194-1280`
- vLLM `kv_buffer_device` selects device or CPU staging for the connector
  buffer. `vllm/config/kv_transfer.py:95-99`
- SGLang `KVArgs` carries `kv_data_ptrs/lens/item_lens`, `host_*` mirrors,
  `state_*` for hybrid state, `kv_layout`, `state_dim_per_tensor` and
  `kv_packable`, i.e. the full descriptor schema for a transfer.
  `python/sglang/srt/disaggregation/base/conn.py:68-151`
- SGLang staging buffer: a GPU ring that gathers scattered head slices into
  contiguous memory so one bulk RDMA replaces `O(tokens · layers)` requests.
  `python/sglang/srt/disaggregation/common/staging_buffer.py:1-11`
- SGLang DCP packing builds destination-contiguous blocks from per-rank slices.
  `python/sglang/srt/disaggregation/common/dcp_pack.py:1-40`

## 6. Cost Model

- Compute: staging adds a gather kernel on the producer and a scatter on the
  consumer; DCP packing adds a copy kernel.
- Memory: staging pool (`SGLANG_DISAGG_STAGING_POOL_SIZE_MB`, default 4096) and
  NIXL exportable segments.
- Communication: `N_requests` is the lever; bytes are fixed.
- When it helps: heterogeneous TP, page-size mismatch, many small pages, high
  concurrency.
- When it does not: same TP and same layout (staging bypassed), or when the
  gather/scatter cost exceeds the request-count saving.

## 7. When It Helps / When It Does Not

- Helps: prefill TP 4 → decode DP attention TP 1; NVFP4 page-row layouts;
  DSA page sharding; PP prefill where each stage owns layers; multi-NIC hosts.
- Does not help: homogeneous TP (automatic bypass), tiny KV (RTT dominates),
  transports without registered memory (every transfer re-pins).

## 8. vLLM Implementation

- vLLM has no default KV connector; of the connectors it ships, NIXL is the
  documented production choice. The `NixlConnector` name dispatches on
  `kv_connector_extra_config.transfer_mode` to `NixlPullConnector` (default,
  READ) or `NixlPushConnector` (WRITE); pull is the general path, push is the
  opt-in for layerwise PP-producer writes and requires identical P/D block
  sizes. It registers KV caches once and transfers directly into them;
  registration is per region and per layer, not per request.
  [0a37f464dac](https://github.com/vllm-project/vllm/commit/0a37f464dacf1357b45fdfe4176250dc8d8f0dba)
  `vllm/config/kv_transfer.py:104-106`,
  `vllm/distributed/kv_transfer/kv_connector/factory.py:135-143`,
  `docs/design/nixl_kv_push_connector.md:3-15`,
  `docs/features/nixl_connector_compatibility.md:66`,
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:344-370`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:1701-1770`
- The extensible KV cache exports a VMM handle so the connector can map the
  pool without per-transfer registration; segments are padded to the block
  granularity. [6201c7d3cd6](https://github.com/vllm-project/vllm/commit/6201c7d3cd690f7f75494e48b3be1ff1f19ac03b),
  [8cf1277362a](https://github.com/vllm-project/vllm/commit/8cf1277362aef963a71cf6860c28387acf6ecb90)
  `vllm/config/kv_transfer.py:190-206`
- Same-host NIXL keeps the transfer on NVLink with the extensible cache; without
  an IMEX channel it falls back to TCP, which is the difference between
  zero-copy and a host bounce.
  [80e2e486f2b](https://github.com/vllm-project/vllm/commit/80e2e486f2b895c06ea962e6146b8f97376dcaff)
  `docs/features/nixl_connector_usage.md:83-93`
- Layerwise hooks let the worker start loading layer `l` and wait only before
  layer `l` executes, overlapping transfer with model compute.
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:414-460`,
  `vllm/v1/worker/gpu/kv_connector.py:202-234`
- Transfers are polled between steps instead of blocking, so completion is
  noticed at the next scheduling point.
  [9fe4317d5d3](https://github.com/vllm-project/vllm/commit/9fe4317d5d3392f0d3a0bb214e571a28aa5a1bcd)
  `vllm/v1/worker/gpu/kv_connector.py:255-303`
- Different P/D block sizes are handled by pairing blocks on the last token and
  by receive-side post-processing, avoiding a full re-layout.
  [ad457ad7440](https://github.com/vllm-project/vllm/commit/ad457ad7440bf0da7a7a8edd67ba9e66a9dec590),
  [83ed0c7c094](https://github.com/vllm-project/vllm/commit/83ed0c7c0944e9d124589d8fa3f82a019343a726)
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:560-760`
- Multimodal metadata needed by decode is forwarded with the prefill response,
  so the receiver does not re-parse media.
  [52358e6e192](https://github.com/vllm-project/vllm/commit/52358e6e192aeae73dd3764046c98fc4b156ea83)
  `vllm/entrypoints/scale_out/token_in_token_out/protocol.py:133-180`

## 9. SGLang Implementation

- The GPU staging buffer gathers KV head slices into a contiguous buffer,
  performs bulk RDMA, and scatters into decode pages, reducing requests from
  `O(tokens · layers)` to `O(layers)` or `O(1)`. It is opt-in
  (`SGLANG_DISAGG_STAGING_BUFFER` default false) and targets Mooncake, the
  default SGLang transport, when prefill and decode use different TP sizes.
  [821a8a99fbe](https://github.com/sgl-project/sglang/commit/821a8a99fbeceb246a9ec2c2873f73ea6c283b58)
  `python/sglang/srt/disaggregation/common/staging_buffer.py:1-11`,
  `python/sglang/srt/environ.py:1019`,
  `python/sglang/srt/arg_groups/fields/disagg.py:83-89`
- Staging gather/scatter was vectorized for aligned KV buffers, cutting kernel
  overhead. [37a52b4427c](https://github.com/sgl-project/sglang/commit/37a52b4427ce61a5b5094c39dbf76b0c99078ecd)
  `python/sglang/srt/disaggregation/common/staging_buffer.py:60-360`
- DCP1→DCP-N transfers are packed into destination-contiguous RDMA blocks
  instead of per-rank slices.
  [3760296be81](https://github.com/sgl-project/sglang/commit/3760296be814ddf8b3303a898b36f10108a28571)
  `python/sglang/srt/disaggregation/common/dcp_pack.py:1-60`
- NVFP4 page-row KV transfers between different attention TP sizes are a
  dedicated layout path.
  [d5101d17196](https://github.com/sgl-project/sglang/commit/d5101d1719647c5d2585ed3454d6c7633b33d312)
  `python/sglang/srt/disaggregation/mooncake/conn.py:2361-2400`
- Page-sharded DSA KV transfers with NIXL handle per-page ownership.
  [3a4e48b168c](https://github.com/sgl-project/sglang/commit/3a4e48b168c0898c028be29fc0b3bf781afaa048)
  `python/sglang/srt/disaggregation/nixl/conn.py`
- Incremental transfer sends only pages the decode prefix lacks, reducing
  bytes for multi-turn/reused prefixes.
  [9a5450ad738](https://github.com/sgl-project/sglang/commit/9a5450ad7386a12fc1ea0082dbb28ae21355ddda)
  `python/sglang/srt/disaggregation/decode.py:1837-1885`
- Mooncake batches page copies through `batch_transfer_sync` and has separate
  whole-page, head-slice and page-row-slice senders.
  `python/sglang/srt/disaggregation/mooncake/conn.py:1672-1840`,
  `:2201-2407`
- Under PP, an intermediate prefill chunk is sent only after its forward
  completes; the fix prevents a transfer from overtaking the producer.
  [f3b82a0490d](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)
  `python/sglang/srt/disaggregation/prefill.py:1513-1673`
- XPU hosts use the same staging path through a Level-Zero-compatible buffer.
  [8e3e2980db8](https://github.com/sgl-project/sglang/commit/8e3e2980db83a1b020a6d273a2b653891af81bfc)
  `python/sglang/srt/disaggregation/common/staging_buffer.py:35-42`

## 10. Comparison

vLLM optimizes registration and layerwise overlap: one-time memory
registration, VMM export, layer-granular load, poll-based completion. SGLang
optimizes request count and layout: a GPU staging ring, DCP packing, page-row
senders, and incremental transfer, with Mooncake as its default transport and
NIXL as the supported alternative. Both expose a per-GPU NIC map, but SGLang
makes it a first-class CLI option while vLLM relies on UCX environment
variables. vLLM's layerwise hooks allow finer overlap; SGLang's staging allows
more layout combinations.

## 11. Configuration / Compatibility

- vLLM: `kv_buffer_device`, `--enable-extensible-kv-cache`,
  `--enable-cumem-allocator`, `kv_connector_extra_config.backends`,
  `UCX_TLS`/`UCX_NET_DEVICES`. `vllm/config/kv_transfer.py:85-160`,
  `docs/features/nixl_connector_usage.md:28-93`
- SGLang: `SGLANG_DISAGG_STAGING_BUFFER=1`,
  `SGLANG_DISAGG_STAGING_POOL_SIZE_MB` (4096),
  `SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES`,
  `--disaggregation-ib-device`.
  `python/sglang/srt/environ.py:1019-1023`, `:1036-1041`,
  `python/sglang/srt/arg_groups/fields/disagg.py:102-111`
- Constraint: staging is bypassed when P and D use the same TP size; it is
  intended for different TP with Mooncake.
  `docs/docs/advanced_features/pd_disaggregation.mdx:401`

## 12. Failure Modes / Diagnostics

- Transfer bandwidth far below line rate: count requests, not just bytes;
  per-token slicing is the usual cause.
  `python/sglang/srt/disaggregation/common/staging_buffer.py:1-11`
- Staging does not engage: check that TP differs and the backend is Mooncake;
  same-TP is auto-bypassed. `docs/docs/advanced_features/pd_disaggregation.mdx:401`
- Transfer races the producer under PP: check that the intermediate chunk is
  sent after its forward. [f3b82a0490d](https://github.com/sgl-project/sglang/commit/f3b82a0490d8a10a625e9cf6b01c99ebad8c9006)

## 13. Performance Evidence

- SGLang staging buffer: 2–5× throughput over per-token slice transfer at high
  concurrency, within ~5% of homogeneous TP. gpu: 未注明; dtype: 未注明;
  shape: 异构 TP、高并发; metric: 吞吐; value: 2–5×;
  source: `docs/docs/advanced_features/pd_disaggregation.mdx:399`（文档口径）。
- vLLM reports no numeric transfer speedup in the repository docs; NIXL
  exposes `xfer_time`/`post_time` for measurement.
  `docs/features/nixl_connector_usage.md:490-508`
- 端到端收益：待验证（本次未运行 benchmark）。

## 14. Related Mechanisms

- extends: [KV Handoff](kv-handoff.md)
- uses: [Interconnect and Network](../communication/interconnect-network.md),
  [KV Layout and Addressing](../kv-cache-state/kv-layout-addressing.md)
- measured_by: [Communication Metrics](../observability/communication-metrics.md)
- alternative_to: [KV Quantization](../kv-cache-state/kv-quantization.md)
  （减字节 vs 减请求数）
- failure_mode: [P/D Disaggregation](pd-disaggregation.md)

## 15. Sources

- vLLM: `vllm/distributed/kv_transfer/kv_connector/v1/nixl/`,
  `vllm/v1/worker/gpu/kv_connector.py`, `docs/features/nixl_connector_usage.md`.
- SGLang: `python/sglang/srt/disaggregation/{common,mooncake,nixl}/`,
  `python/sglang/srt/arg_groups/fields/disagg.py`.
- Commits are inline above.
