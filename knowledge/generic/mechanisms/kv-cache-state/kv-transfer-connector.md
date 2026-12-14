---
id: mechanism.kv-cache-state.transfer
type: mechanism
domain: kv-cache-state
family: kv-transfer
title: KV Transfer and Connector
aliases: [KV connector, PD transfer, NIXL, Mooncake, disaggregation transport]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [network, synchronization, hbm-bandwidth, queueing]
scope: [engine, replica, cluster]
model_patterns: [dense, gqa, mla, hybrid, multi-stage]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Prefill/decode disaggregation puts the prompt's KV on a prefill worker and the generation on a decode worker.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# KV Transfer and Connector

## 1. Problem

Prefill/decode disaggregation puts the prompt's KV on a prefill worker and the
generation on a decode worker. The decode worker cannot start until the KV
arrives, and the prefill worker cannot release its pages until the transfer is
acknowledged. If the handoff is late, TTFT includes a full network round trip;
if it is early or partial, decode reads holes. The operator sees TTFT dominated
by transfer, decode workers idle waiting for a bootstrap, or a hang when one
rank never completes. The connector is the protocol that moves KV between
processes and ranks with correct addressing, completion and failure semantics.

## 2. First Principles

- Bytes moved = `tokens * bytes_per_token` (plus state and draft KV). Time =
  `bytes / link_bw + latency`; the link may be NVLink, RDMA, TCP or a storage
  service.
- Overlap: transfer must overlap prefill of later requests and decode of other
  requests, or it becomes pure added latency.
- Addressing: the source block/page IDs and destination block/page IDs are
  rank-local and layout-dependent; both sides must agree on the mapping.
- Completion: KV is valid only after the last byte lands. The protocol needs a
  per-request state machine and a failure path that either retries, recomputes,
  or aborts, never a silent partial.
- Ownership: source pages cannot be reused until the transfer is done; this is
  why connectors can hold blocks after the request finishes.

## 3. Mechanism

A connector has a scheduler-side half and a worker-side half. The scheduler
decides that a request will load remote KV, allocates destination blocks and
emits metadata describing source/destination ranges. The worker registers its
memory (or a staging buffer), performs the copy with the transport, and reports
completion. The source side runs the mirror image: it registers its KV, receives
the destination's metadata through a rendezvous/bootstrap service, and sends.
Push connectors invert the direction but keep the same metadata and completion
contract. A per-request state machine (bootstrap -> waiting input -> transferring
-> success/failure) lets the scheduler poll without blocking.

## 4. Algorithm / Dataflow

1. Decode admits a request and asks the connector how many tokens are already
   available remotely (`get_num_new_matched_tokens`).
2. Scheduler allocates destination blocks and records the external hit; the
   connector metadata travels to the worker with the scheduler output.
3. Rendezvous: decode registers its endpoint/room with the bootstrap service;
   prefill looks it up and both exchange memory descriptors.
4. Worker starts the transfer per layer or per chunk; the forward waits only
   on the layers it needs (`wait_for_layer_load`).
5. Completion: the transport signals per-request success; the scheduler marks
   the KV usable and the source may release its pages.
6. Failure/timeout: the request either retries, is recomputed locally, or is
   aborted; the state machine exposes failure so the scheduler can decide.
7. Shutdown: registered memory is deregistered and pending transfers drained.

## 5. Data Structures / Tensor Layout

- vLLM connector roles: `SCHEDULER` and `WORKER`; metadata classes
  `KVConnectorMetadata` (scheduler -> worker), `KVConnectorWorkerMetadata`
  (worker -> scheduler, aggregated) and `KVConnectorHandshakeMetadata`.
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:140-180`.
- vLLM connector contract: `get_num_new_matched_tokens`, `update_state_after_alloc`,
  `build_connector_meta`, `start_load_kv`, `wait_for_layer_load`,
  `save_kv_layer`, `wait_for_save`, `get_finished`, `request_finished`.
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:580-760`.
- vLLM NIXL splits into `NixlPullConnector` and `NixlPushConnector` over a
  shared `NixlBaseConnector`. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:79-460`.
- vLLM `MultiConnector` composes sub-connectors, concatenating metadata and
  aggregating stats. `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py:51-220`.
- SGLang `KVArgs` is the registration payload: KV/host/state data pointers,
  lengths, item lengths, layer ids, dtype string, layout, state types and
  per-tensor TP slice dims. `python/sglang/srt/disaggregation/base/conn.py:64-152`.
- SGLang `StateType` includes transferable components beyond token KV:
  MAMBA, SWA, DSA, DSA_TAIL, draft ring, request row, block scales, plus the
  QSA/MiniMax and DeepSeek-V4 state variants.
  `python/sglang/srt/disaggregation/base/conn.py:17-49`.
- SGLang per-request state: `KVPoll` = Failed(0), Bootstrapping(1),
  WaitingForInput(2), Transferring(3), Success(4).
  `python/sglang/srt/disaggregation/base/conn.py:153-159`.
- SGLang bootstrap rendezvous: `BootstrapRoom` with endpoints, fan-in,
  readiness and concluded/failed flags; `DeferredBootstrap` owns rooms.
  `python/sglang/srt/disaggregation/common/bootstrap.py:19-120`.

## 6. Cost Model

- Per request: `kv_bytes / bw + handshake + per-layer sync`; multi-layer models
  pipeline layer copies with later prefill work.
- A bootstrap room has a timeout; a late peer adds it to TTFT. Fan-in (TP
  ranks) multiplies endpoints and completion bookkeeping.
- Source pages are retained until completion and destination pages are
  reserved before transfer, so each in-flight request pins twice the KV bytes.
- Transfer beats local prefill for long prompts on a fast link; it loses when
  the link is congested or the prompt is short.

## 7. When It Helps / When It Does Not

Helps when prefill and decode have different optimal hardware or parallelism,
when prompts are long and output is short, and when decode needs low ITL while
prefill needs high throughput. It does not help for short prompts, low-latency
single-node serving, or when the KV layout/TP degree differs so much that the
transfer needs re-layout. Hybrid models add state and draft rings to the
payload, and Mamba checkpoints may cut the load at a shorter boundary than the
full KV.

## 8. vLLM Implementation

- The V1 connector API established the scheduler/worker split and the
  metadata/completion contract.
  [3408e47159](https://github.com/vllm-project/vllm/commit/3408e471597e7a36ca79fab5fc849f4fb5576df8)
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:140-330`
- Multi-connector support allowed one engine to combine connectors (for
  example L2 offload plus P/D transfer).
  [2142035b51](https://github.com/vllm-project/vllm/commit/2142035b51795d69d7434ce74e7aad746a2bab7a)
  `vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py:51-220`
- NIXL was organized into its own package with pull and push variants and a
  shared scheduler/worker base.
  [3244a2ebf2](https://github.com/vllm-project/vllm/commit/3244a2ebf25d3896c04828b6ce073ef7848ebdc9)
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:79-460`
- Lookahead block hashes were made visible to connectors, so a connector can
  match a block that requires its EAGLE lookahead tokens.
  [75be138428](https://github.com/vllm-project/vllm/commit/75be1384286d6f4c5ca3ad493bc9390159d93f5b)
  `vllm/v1/core/kv_cache_utils.py:1124-1146`
- NIXL P/D loads are cut at the Mamba prefix-cache checkpoint, so a hybrid
  transfer stops at a state boundary instead of sending unusable tail KV.
  [da6aefd315](https://github.com/vllm-project/vllm/commit/da6aefd315917ba2f8c68f11badddd719ecec8e7)
  `vllm/v1/core/kv_cache_manager.py:936-948`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:421-443`
- Connector selection is by name through `KVConnectorFactory`; the role must be
  `kv_producer`, `kv_consumer` or `kv_both`.
  `vllm/distributed/kv_transfer/kv_connector/factory.py:27-145`.
- The worker waits per layer (`wait_for_layer_load`) and saves per layer
  (`save_kv_layer`) so transfer overlaps the forward where the backend allows.
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:397-460`.
- Connectors can require a specific KV layout via `get_required_kvcache_layout`;
  a mismatch is a startup error rather than a silent wrong copy.
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:769-787`.

## 9. SGLang Implementation

- The PD transfer backend abstraction introduced the manager/sender/receiver
  split and the bootstrap server.
  [a9499885e9](https://github.com/sgl-project/sglang/commit/a9499885e97e77b8b0a57642423c6e2c1a6fcaa8)
  `python/sglang/srt/disaggregation/base/conn.py:161-350`
- NIXL was added as a transfer backend with its own memory registration and
  transfer-info exchange.
  [4dce1cc608](https://github.com/sgl-project/sglang/commit/4dce1cc60843eb1fa42c85f9c6818726c497e84a)
  `python/sglang/srt/disaggregation/nixl/conn.py:651-1100`
- KV events publishing made transfer progress visible to external subscribers.
  [7adf245ba2](https://github.com/sgl-project/sglang/commit/7adf245ba24f4581bd760cffff5bef4edebc0aee)
  `python/sglang/srt/disaggregation/kv_events.py`
- Received aux data is copied with one memcpy instead of a per-byte ctypes
  slice, removing a CPU bottleneck on the decode side.
  [242da74ebf](https://github.com/sgl-project/sglang/commit/242da74ebf6a711d8f1946ba8437d9947fa2c1ad)
  `python/sglang/srt/disaggregation/common/utils.py:119-136`
- Mooncake sharded KV and prefill CP support let a transfer cross ranks whose
  KV is striped rather than replicated.
  [1351a7dd2a](https://github.com/sgl-project/sglang/commit/1351a7dd2ad974026e7670c80bedc1d2d40356f4)
  `python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_direct_linker.py`
- DSpark draft KV is loaded with the last transfer layers, overlapping draft
  transfer with target transfer.
  [059e552a20](https://github.com/sgl-project/sglang/commit/059e552a208990cfe91cd5bffed3232d09ffda04)
  `python/sglang/srt/mem_cache/unified_cache/unified_cache_linker.py:224-228`,
  `python/sglang/srt/mem_cache/hybrid_cache/linker_pool_assembler.py`
- `BaseKVSender.send` takes `kv_indices`, optional `state_indices` and a token
  cap; `BaseKVReceiver.send_metadata` sends destination indices and an optional
  host destination. `python/sglang/srt/disaggregation/base/conn.py:202-350`.
- `CommonKVManager` owns rooms, status, send records, deferred aborts and the
  per-request `check_status` poll. `python/sglang/srt/disaggregation/common/conn.py:323-800`.
- `DeferredBootstrap` separates optimistic prefill from decode's reservation
  and expires unmatched rooms. `python/sglang/srt/disaggregation/common/bootstrap.py:36-120`.

## 10. Comparison

vLLM exposes one connector class per engine with a scheduler half and a worker
half; metadata flows through the scheduler output, and completion is reported
through `get_finished`. SGLang has an explicit manager plus sender/receiver
objects per request, a dedicated bootstrap service, and a richer state enum
covering Mamba, SWA, indexer and draft components. vLLM composes connectors
with `MultiConnector`; SGLang selects a transfer backend and can layer HiCache
storage on decode. vLLM's NIXL path has separate pull and push connectors;
SGLang's NIXL/Mooncake managers expose a single symmetric sender/receiver API.

## 11. Configuration / Compatibility

- vLLM: `--kv-transfer-config` with `kv_connector` (`NixlConnector` /
  `NixlPullConnector` / `NixlPushConnector`, `MooncakeConnector`,
  `LMCacheConnectorV1`, `OffloadingConnector`, `MultiConnector`, ...), `kv_role`,
  `kv_connector_extra_config`; `vllm/config/kv_transfer.py:88-219`.
- SGLang: `--disaggregation-mode` (`prefill`/`decode`),
  `--disaggregation-transfer-backend` (`mooncake` default, `nixl`, `mori`;
  `python/sglang/srt/arg_groups/fields/disagg.py:83-89`;
  `ascend` for Ascend NPU, `mooncake_tcp` forces Mooncake over TCP as a
  compatibility transport, `fake` performs no transfer and serves warmup/tests),
  bootstrap address/port,
  `--disaggregation-decode-enable-radix-cache` for decode-side reuse;
  `python/sglang/srt/arg_groups/choices.py:186-193`,
  `python/sglang/srt/arg_groups/pd_disaggregation_hook.py:18-43`,
  `python/sglang/srt/disaggregation/mode.py`.
- Layout/TP mismatch: both engines require a layout the connector can copy;
  vLLM asks the connector for the required layout, SGLang ships per-tensor slice
  metadata in `KVArgs`.
- SGLang can verify received KV against the prefill digest; a backend with an
  incomparable range opts out (`python/sglang/srt/disaggregation/base/conn.py:161-180`).

## 12. Failure Modes / Diagnostics

- Decode hangs before first token -> bootstrap room never completed; check
  `KVPoll` state and the bootstrap server logs.
- Partial output / holes -> transfer reported success before the last layer
  landed; check per-layer completion and checksum.
- Source pages reused during transfer -> ownership not extended; look for a
  free before `get_finished`/`Success`.
- Mismatched TP/layout -> wrong offsets; compare `KVArgs` slices and layout flags.
- Mamba/SWA hybrid loses state -> the transfer cut at a full-KV boundary
  without a state checkpoint; see the Mamba checkpoint cut commit.

## 13. Performance Evidence

No measured number is recorded. Connector commits publish no
gpu/dtype/shape/metric/value, so TTFT and bandwidth claims are 待验证; the
提交口径 is lower CPU overhead, overlap, and more supported layouts.

## 14. Related Mechanisms

- requires: `mechanism.kv-cache-state.lifecycle` (pages outlive the request),
  `mechanism.kv-cache-state.layout` (source/destination addressing).
- used by: `mechanism.disaggregation.pd`,
  `mechanism.disaggregation.kv-handoff`.
- related: `mechanism.kv-cache-state.offload` (a connector can also be a tier),
  `mechanism.kv-cache-state.hybrid-state` (state components).
## 15. Sources

- Pinned code: `vllm/distributed/kv_transfer/kv_connector/v1/`,
  `vllm/v1/kv_offload/`; `python/sglang/srt/disaggregation/`.
- Tests: `tests/v1/kv_connector/` (vLLM); `test/registered/disaggregation/`
  and `test/manual/disaggregation/` (SGLang).
- Docs: vLLM `docs/features/disagg_prefill.md`; SGLang
  `docs/docs/advanced_features/pd_disaggregation.mdx`.
