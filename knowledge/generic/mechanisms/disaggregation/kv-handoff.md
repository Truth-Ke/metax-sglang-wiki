---
id: mechanism.disaggregation.kv-handoff
type: mechanism
domain: disaggregation
family: kv-handoff
title: KV Handoff
aliases: [KV transfer, KV rendezvous, bootstrap, transfer completion]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [network, synchronization, queueing]
scope: [engine, replica, rank-group]
model_patterns: [dense, moe, mla, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Between prefill and decode, the request's KV cache must move from the worker that computed it to the worker that will read it.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# KV Handoff

## 1. Problem

Between prefill and decode, the request's KV cache must move from the worker
that computed it to the worker that will read it. The handoff has four
observable failure surfaces: decode starts before all pages arrive (wrong
output), prefill frees pages before the receiver reads them (corruption), the
two sides disagree on block size/layout (mis-addressed pages), or the handoff
adds a fixed latency to TTFT. The mechanism is the protocol that makes
production, destination registration, transfer, completion and release
consistent.

## 2. First Principles

For a request with `P` prompt tokens, `L` layers, `H` KV heads per rank, `D`
head dim, `b` bytes per element, TP width `T`, and KV replication factor `r`:

```
KV_bytes = P · L · 2 · H · D · b · r / T          (MHA/GQA)
KV_bytes = P · L · (D_kv + D_rope) · b · r / T     (MLA, no factor 2)
```

The handoff latency is:

```
T_handoff = T_bootstrap + T_alloc + T_post + KV_bytes / B + T_complete
```

`T_bootstrap` and `T_complete` are RTTs, `T_alloc` is destination page
reservation, `T_post` is descriptor submission. For small `P` the RTT terms
dominate; for long `P` the byte term dominates. Correctness requires a
happens-before edge from "all bytes visible" to "decode reads", and from
"receiver done" to "prefill frees".

## 3. Mechanism

A handoff is a two-party rendezvous with three messages: the producer
publishes where its KV lives and its layout; the consumer publishes where it
wants the data and when it is ready; the transport signals completion.
Destination registration makes the consumer's buffers visible to the producer
(or NIC), and completion releases the producer's pages. Layout compatibility
(block/page size, dtype, KV heads, TP width, auxiliary state) is checked
before the transfer or explicitly re-sharded.

## 4. Algorithm / Dataflow

1. Prefill registers with a bootstrap service (address + rank table).
2. Decode allocates destination pages and asks the service for the prefill
   worker serving its room.
3. Decode sends its destination handle/metadata; prefill validates layout.
4. Prefill enqueues page copies; transport moves bytes.
5. Receiver observes completion for every page, then schedules the request.
6. Prefill receives completion/abort and frees its pages; failure retries with
   a new room or recomputes prefill.

## 5. Data Structures / Tensor Layout

- vLLM `KVConnectorBase_V1` lifecycle:
  `get_num_new_matched_tokens` (scheduler-side hit count),
  `update_state_after_alloc`, `build_connector_meta`,
  `start_load_kv`, `wait_for_layer_load`, `save_kv_layer`, `wait_for_save`,
  `get_finished`, `request_finished`.
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:580-730`
- vLLM NIXL metadata: `remote_block_ids`, `remote_engine_id`,
  `remote_request_id`, plus per-(pp,tp) handshake bytes served over a ZMQ side
  channel. `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_scheduler.py:284-286`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:309-350`
- vLLM lease: `kv_lease_duration` defaults to 30 s, heartbeat interval is
  `duration/6`; a missed lease invalidates the remote registration.
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:83-92`
- SGLang `KVPoll`: `Failed=0`, `Bootstrapping=1`, `WaitingForInput=2`,
  `Transferring=3`, `Success=4`.
  `python/sglang/srt/disaggregation/base/conn.py:153-158`
- SGLang metadata buffer holds the first output token, top-logprobs, cached
  token counts, KV checksum, sampling mask, draft extras and
  `bootstrap_room` for corruption detection.
  `python/sglang/srt/disaggregation/utils.py:813-960`
- SGLang allocates one metadata slot per in-flight request via
  `ReqToMetadataIdxAllocator`. `python/sglang/srt/disaggregation/utils.py:786-806`

## 6. Cost Model

- Compute: none on the critical path except any re-shard/scatter kernel.
- Memory: destination pages must be reserved before transfer (`early`) or
  after prefill (`prefill_complete`); prefill pages are retained until
  completion.
- Communication: `KV_bytes/B` plus two RTTs plus post time; chunking trades
  latency for request count; staging trades a gather/scatter kernel for fewer
  RDMA requests.
- When it helps to pipeline: chunked prefill can send earlier pages while later
  chunks compute, at the cost of more handshake state.
- When it does not: when `T_bootstrap + T_complete` is comparable to prefill
  compute for short prompts.

## 7. When It Helps / When It Does Not

- Helps: long prompts with large KV; RDMA/GPUDirect paths; MLA where KV per
  token is smaller; PP prefill where stages own disjoint layers.
- Does not help: tiny prompts where RTTs dominate; transports that fall back to
  TCP; layouts that require an expensive re-shard.

## 8. vLLM Implementation

- The connector API defines layerwise load/save hooks, so a transfer can be
  overlapped with model execution layer by layer. vLLM has no default KV
  connector; NIXL and Mooncake are the production choices. The `NixlConnector`
  name resolves by `kv_connector_extra_config.transfer_mode` (default `pull`)
  to `NixlPullConnector` (READ) or `NixlPushConnector` (WRITE); push is the
  opt-in layerwise path for a PP producer that writes into decode's
  pre-allocated pages, and requires identical P/D block sizes.
  [3408e471597](https://github.com/vllm-project/vllm/commit/3408e471597e7a36ca79fab5fc849f4fb5576df8)
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:397-460`,
  `vllm/distributed/kv_transfer/kv_connector/factory.py:135-143`,
  `docs/design/nixl_kv_push_connector.md:3-15`,
  `docs/features/nixl_connector_compatibility.md:66`
- Completion is polled from the connector: `get_finished` returns finished
  sending/receiving sets, and `get_finished_count` tells the aggregator how
  many notifications to expect per request.
  [9fe4317d5d3](https://github.com/vllm-project/vllm/commit/9fe4317d5d3392f0d3a0bb214e571a28aa5a1bcd)
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:462-489`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/connector.py:200-300`
- A KV load failure follows `KVTransferConfig.kv_load_failure_policy`:
  `"recompute"` resets the request's computed-token count and reschedules it
  so decode recomputes the failed blocks locally; the default `"fail"` aborts
  the request. `vllm/config/kv_transfer.py:117`,
  `vllm/v1/core/sched/scheduler.py:204-205`, `:4031-4045`,
  `docs/features/nixl_connector_usage.md:446-454`
- Separately, an engine fault follows
  `FaultToleranceConfig.request_failure_policy`: with `"recompute"`,
  `EngineCoreSentinel.on_fault` preempts running requests back to the waiting
  queue so their KV is recomputed; the default is `"fail"` (abort).
  `vllm/v1/fault_tolerance/engine_core_sentinel.py:142-185`,
  `vllm/config/fault_tolerance.py:13-40`
- NIXL exchanges agent metadata over a ZMQ side channel and validates the
  handshake before any copy; a republish invalidates cached handshakes.
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_scheduler.py:309-352`
- Push handshakes between different P/D block sizes are rejected instead of
  silently mis-addressed.
  [98468d0f66e](https://github.com/vllm-project/vllm/commit/98468d0f66e4c75193014134d6b844d732e68260)
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/push_worker.py:153-161`
- Pull transfers pair blocks by the last token when block sizes differ.
  [ad457ad7440](https://github.com/vllm-project/vllm/commit/ad457ad7440bf0da7a7a8edd67ba9e66a9dec590)
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/pull_worker.py:357-364`
- Receive-side post-processing handles block-size and layout differences.
  [83ed0c7c094](https://github.com/vllm-project/vllm/commit/83ed0c7c0944e9d124589d8fa3f82a019343a726)
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:560-760`

## 9. SGLang Implementation

- Prefill registers with an HTTP bootstrap server; decode queries the same
  server for the room's prefill rank(s). The server stores a rank table keyed
  by dp/cp/tp/pp. Mooncake is the default transfer backend and NIXL the
  supported alternative; the bootstrap/state machine below is
  backend-agnostic.
  [e806f708c95](https://github.com/sgl-project/sglang/commit/e806f708c954020bda7d1cc98035a44fd6a4eb96)
  `python/sglang/srt/disaggregation/common/conn.py:3506-3580`,
  `python/sglang/srt/arg_groups/fields/disagg.py:83-89`
- Transfer state machine is `KVPoll`; decode's prealloc queue waits for
  `Success` before moving a request to the running batch.
  `python/sglang/srt/disaggregation/base/conn.py:153-158`,
  `python/sglang/srt/disaggregation/decode.py:1674-1760`
- Prefill's KV manager waits until every decode peer has sent its transfer
  info, then flips the room to `WaitingForInput` and starts the sender.
  `python/sglang/srt/disaggregation/common/conn.py:754-773`
- The metadata buffer carries the first sampled token and logprobs from prefill
  to decode, so decode does not re-sample the first token; its width is
  configurable (`--disaggregation-max-top-logprobs-num`, default 128).
  [6ddfd1380c8](https://github.com/sgl-project/sglang/commit/6ddfd1380c8fe6b9e993736429c5c21c350fee8c)
  `python/sglang/srt/disaggregation/utils.py:813-900`
- Optional KV checksum: prefill computes Adler-32 over sent pages, decode
  verifies; a mismatch aborts the request.
  [ee98bb09b02](https://github.com/sgl-project/sglang/commit/ee98bb09b02877ce55bbacd304121dfb7a2692a9)
  `python/sglang/srt/arg_groups/fields/disagg.py:90-98`
- With PP prefill, per-stage success is agreed through `PPConsensusStore`
  rather than one global barrier.
  [348689da40f](https://github.com/sgl-project/sglang/commit/348689da40fac15a48620dc2437a44453b797375)
  `python/sglang/srt/disaggregation/pp_consensus_store.py:1-60`
- In-flight transfer failure is terminal: `handle_inflight_transfer_failure`
  records the failure, releases the request, and prepares an abort; it does not
  retry the same transfer. `python/sglang/srt/disaggregation/prefill.py:1627-1630`,
  `:1674-1712`
- Optimistic prefill is a different path: a request may start prefill before
  bootstrap completes, up to `optimistic_prefill_attempts`;
  `prefill_attempt_count` tracks attempts and `should_force_retry` is a test
  hook. This is not a retry of a failed transfer.
  `python/sglang/srt/disaggregation/prefill.py:147-155`, `:679`, `:734`,
  `:741`

## 10. Comparison

vLLM's handoff is connector-owned: the scheduler asks the connector for hits,
the worker calls load/save hooks, and completion arrives via `get_finished`.
SGLang owns a bootstrap service and a per-room state machine, with the backend
only moving bytes, and centralizes layout/checksum in the common KV manager.
Both keep prefill pages until completion; only SGLang exposes deferred release
and PP consensus explicitly.

Failure cost: vLLM with `kv_load_failure_policy="recompute"` recomputes the
failed blocks on decode (an engine fault instead recomputes by preemption);
SGLang aborts an in-flight failure, so a client retry pays bootstrap/RTT and
prefill again. Decode stalls during either, so ITL has a gap;
TPOT after resume is unchanged. No measured latency is recorded (`待验证`).

## 11. Configuration / Compatibility

- vLLM: `kv_connector_extra_config` carries lease and block layout;
  `kv_buffer_device` selects host vs device staging; `kv_load_failure_policy`
  selects `fail` (default) or `recompute` for a failed load.
  `vllm/config/kv_transfer.py:85-160`
- SGLang: `--disaggregation-bootstrap-port` (8998),
  `--disaggregation-max-top-logprobs-num` (128), checksum, deferred release
  (on, 30 s). `python/sglang/srt/arg_groups/fields/disagg.py:90-111`,
  `python/sglang/srt/environ.py:911-912`
- SGLang: bootstrap/waiting timeouts are 300 s each; layout (block/page size,
  dtype, TP width, aux state) must match or be re-sharded.
  `python/sglang/srt/environ.py:890-894`

## 12. Failure Modes / Diagnostics

- Decode produces garbage: check completion ordering — decode must wait for
  `Success`/all pages, not the first byte (`python/sglang/srt/arg_groups/fields/disagg.py:90-98`).
- Prefill page freed too early: a timeout release can race a slow receiver;
  check completion and deferred release (`python/sglang/srt/environ.py:911-912`).

## 13. Performance Evidence

- No measured handoff latency is recorded. gpu/dtype/shape: 未注明;
  metric/value: 待验证; source: `vllm/distributed/kv_transfer/kv_connector/v1/metrics.py:19-177` 与 `python/sglang/srt/observability/req_time_stats.py:1008-1032`
  只给计量口径。

## 14. Related Mechanisms

- implements: [Paged KV Allocation](../kv-cache-state/paged-kv-allocation.md)
- used_by: [P/D Disaggregation](pd-disaggregation.md)
- uses: [KV Transfer and Connector](../kv-cache-state/kv-transfer-connector.md),
  [P/D Transfer Optimization](pd-transfer-optimization.md)
- measured_by: [Communication Metrics](../observability/communication-metrics.md)

## 15. Sources

- vLLM: `vllm/distributed/kv_transfer/kv_connector/v1/`, `vllm/v1/core/sched/scheduler.py`.
- SGLang: `python/sglang/srt/disaggregation/{base,common,mooncake,nixl}/`;
  `arg_groups/fields/disagg.py`. Commits are inline.
