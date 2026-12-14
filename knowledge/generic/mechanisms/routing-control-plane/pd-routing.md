---
id: mechanism.routing-control-plane.pd
type: mechanism
domain: routing-control-plane
family: pd-routing
title: P/D Routing
aliases: [prefill-decode routing, disaggregated routing, PD load balancing, reorg PD routing, bucket PD routing]
frameworks: [vllm, sglang]
phases: [prefill, decode, frontend]
bottlenecks: [queueing, network, cache-miss, synchronization]
scope: [cluster, replica, frontend]
model_patterns: [dense, moe, multi-stage]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: In disaggregated serving, prefill and decode run on separate worker pools with different parallelism and different bottlenecks.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# P/D Routing

## 1. Problem

In disaggregated serving, prefill and decode run on separate worker pools with
different parallelism and different bottlenecks. The operator sees three
symptoms: a decode worker that admits requests faster than KV arrives and idles
on its first token, a prefill worker paired with a decode worker across a slow
network path, or a prefill pool that finishes long prompts while the decode
pool queues them. P/D routing decides two workers per request and one KV path
between them, and the metric it moves is TTFT, TPOT, and KV-transfer stall time.

## 2. First Principles

A request needs `P` prefill token-computations on worker `p`, then a KV block of
`S * bytes_per_token` transferred to decode worker `d`, then `G` decode steps.
End-to-end is `P/R_p + transfer(S)/B_pd + G/R_d` plus both queues. Prefill and
decode scale differently: prefill is compute-bound and benefits from more
tokens per batch, decode is KV-bandwidth-bound and benefits from more
concurrency. Routing therefore optimizes two objectives linked by one
constraint: the decode worker must have KV capacity reserved before the
transfer lands, and the transfer topology must not cross a slower link than the
pool was provisioned for.

## 3. Mechanism

Partition the fleet by role. Select a prefill worker with the ordinary prefill
policy (cache affinity, load, bucket). Select a decode peer from the set that
can receive this prefill's KV, which usually means the same model, the same
parallelism-compatible layout, and the same version or pool. Mint one transfer
identity (host, port, room) and inject it into both legs so the two engines
rendezvous without the router proxying KV. Then gate admission on the decode
side so a decode worker is not handed more transfers than it can absorb.

## 4. Algorithm / Dataflow

1. Classify the request's stage; in PD mode the ingress is prefill.
2. Run prefill selection over `WorkerMode::Prefill` workers only.
3. Resolve decode peers for that prefill: same version group, model, and
   selector labels; a prefill is paired only with compatible decodes.
4. Run the decode policy to choose one: power-of-two over decode pressure on
   the reorg path; `legacy_host_affinity` only on the legacy path.
5. Mint `bootstrap_host`/`bootstrap_port`/`bootstrap_room`; send the prefill
   leg with these fields and the decode leg with the same fields.
6. Prefill computes and writes KV to the transfer backend; decode waits for
   KV metadata, then admits the request and samples.
7. Optionally gate decode admission with a per-rank semaphore
   (`--decode-dispatch-limit`) and hold the client stream until prefill completes (`--pd-stream-after-prefill`).

The two legs are concurrent; the router's synchronization point is step 5,
after which the engines own the handshake.

## 5. Data Structures / Tensor Layout

- `WorkerMode`: Plain, Prefill, Decode; a Prefill worker carries a
  `bootstrap_port`. `sgl-router/src/discovery/types.rs:33-70`
- `BootstrapFields { host, port: Option<u16>, room: u64 }` is defined at
  `sgl-router/src/proxy/grpc.rs:167-172`; the room is a u64 shared by both
  legs and injected at `sgl-router/src/server/routes/chat/preparation.rs:1240-1244`.
- `DecodeGate`: `DashMap<(WorkerId, Option<u32>), Arc<Semaphore>>`, one semaphore per decode worker and DP rank.
  `sgl-router/src/workers/decode_gate.rs:11-43`
- `DecodeSelectionInputs`: decode policy kind, prefill URL, decode workers,
  input/sequence tokens, requested output, expected peak, SLOs, load snapshot.
  `sgl-router/src/policies/selection.rs:744-778`
- Engine side: `Req.bootstrap_host/port/room`; the decode engine maps
  `(bootstrap address, room)` to a prefill DP rank. `python/sglang/srt/disaggregation/decode.py:1206-1235`

## 6. Cost Model

- Compute: prefill `P/R_p` and decode `G/R_d`; the split is profitable when the
  pools' optimal batch shapes differ and the sum of queue waits falls.
- Memory: decode must reserve `S` KV tokens before transfer; over-reservation
  wastes decode capacity, under-reservation stalls the transfer.
- Communication: `S * bytes_per_token` over the KV link; crossing a slower fabric can dominate the saved prefill time.
- When it helps: long prompts with short outputs (prefill-heavy), separate
  scaling of TTFT and TPOT, and heterogeneous hardware pools.
- When it does not: short prompts where transfer latency exceeds compute, or a
  decode fleet already saturated so the KV arrives to a queue.

## 7. When It Helps / When It Does Not

- Helps when `P/R_p` is large relative to transfer time and the two pools can be scaled independently.
- Does not help when the interconnect is slower than the prefill saved, or when
  decode allocation (`early` vs `prefill_complete`) leaves KV parked on prefill waiting for decode slots.
- At high concurrency the decode-admission gate and the allocation policy
  determine whether the decode pool runs full or idles on first tokens.

## 8. vLLM Implementation

- vLLM models disaggregation as a KV connector, not a router: a
  `KVTransferConfig` names `kv_connector`, `kv_role` (`kv_producer`,
  `kv_consumer`, `kv_both`), `kv_port` (default 14579), and extra config.
  [0590ec3fd9](https://github.com/vllm-project/vllm/commit/0590ec3fd9857063c43c80df281e24c16c51b2ec)
  `vllm/config/kv_transfer.py:85-125`
- `KVConnectorFactory.create_connector` builds separate scheduler-side and
  worker-side objects, enforcing that KV loading decisions and data movement do
  not share state. 
  `vllm/distributed/kv_transfer/kv_connector/factory.py:43-90`
- NIXL performs a per-peer handshake that exchanges a compatibility hash and a
  TP/PP rank mapping; a mismatch is rejected or downgraded explicitly, so a
  decode worker never reads KV from an incompatible prefill layout.
  [88ed636218](https://github.com/vllm-project/vllm/commit/88ed63621866d1e4bdaacc560c911f7b8859c53d)
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py:1313-1430`
- Transfer failure policy is explicit: `kv_load_failure_policy` is `fail`
  (default) or `recompute`, which reschedules the affected blocks. `vllm/config/kv_transfer.py:117-121`
- The request's prefill/decode split is driven by the serving frontend; at this
  pin vLLM has no in-tree router that selects the pair. The engine exposes the
  connector contract, and the proxy/load balancer is external. `vllm/entrypoints/launchers/app.py:19`
- `--kv-transfer-config` is the CLI entry; connector-specific options live in `kv_connector_extra_config`.
  `vllm/engine/arg_utils.py:1918-1923`

## 9. SGLang Implementation

- The Rust router recognizes Prefill and Decode worker modes from discovery
  metadata; a prefill without a bootstrap port is held unroutable until the
  port is resolved. `sgl-router/src/workers/worker.rs:387-395` `sgl-router/src/workers/registry.rs:194`
- On the recommended `--chat-routing reorg` path, a bucket resolves plain or
  P/D groups; the prefill group runs its policy (`power_of_two` default, or
  `cache_aware`/`session_aware`) and the decode group runs `power_of_two`;
  `--decode-policy` must stay `power_of_two`.
  `sgl-router/src/policies_reorg/factory.rs:145-180`
  `sgl-router/src/buckets_reorg.rs:239-310`
  `sgl-router/src/config/cli.rs:258-273`
- The legacy path runs the ordinary prefill ladder over prefill workers only,
  with the request's tokens and external prefix signal, and permits
  `--decode-policy legacy_host_affinity`.
  `sgl-router/src/server/routes/chat.rs:590-640` `sgl-router/src/policies/selection.rs:137-193`
- Decode peers are filtered to the prefill's version group and selector labels
  on both paths; reorg then chooses with `power_of_two`, while the legacy path
  may use `--decode-policy legacy_host_affinity` (same host as prefill, else
  lowest load). [5bebe7a033](https://github.com/sgl-project/sglang/commit/5bebe7a033ab57751fac3c9d8db219da62ca8c72)
  `sgl-router/src/buckets_reorg.rs:273-305`
  `sgl-router/src/server/routes/chat.rs:642-680` `sgl-router/src/policies/decode.rs:1-70,120-164`
- Legacy decode admission uses `resolve_decode` with a capacity fallback to
  power-of-two; reorg's bucket picker moves to the next version group when a
  decode group has no admissible peer. Both report
  `NoDecodeWorkersAvailable` when no decode peer exists.
  
  `sgl-router/src/policies/decode.rs:55-95`
- The router mints one bootstrap identity from the prefill and injects the same
  `bootstrap_host`, `bootstrap_port`, and `bootstrap_room` into both legs; the
  prefill leg starts first and decode uses the room to rendezvous.
  `sgl-router/src/server/routes/chat/forward.rs:216-240` `sgl-router/src/server/routes/chat/preparation.rs:1240-1244`
- `--decode-dispatch-limit N` admits at most N requests per prefill DP rank to
  decode before their first token; the rest wait for a decode DP slot.
  [f86a04a331](https://github.com/sgl-project/sglang/commit/f86a04a3314c673e3a9025451d5a6467213ff353)
  `sgl-router/src/workers/decode_gate.rs:11-43`
- A prefill that cannot compute before bootstrap is refused when the gate is
  on, because at most N requests would run and the rest would die at the bootstrap timeout.
  
  `sgl-router/src/workers/manager.rs:880-890`
- `--pd-stream-after-prefill` holds the client stream until prefill completes;
  a logprob merge always waits for the prefill body.
  [4ef9765e76](https://github.com/sgl-project/sglang/commit/4ef9765e76be4952d25f6b8ed160600aefc0757f)
  `sgl-router/src/server/routes/chat/forward.rs:348-352`
- `--pd-one-token-on-prefill-only` lets a prefill answer a request that wants
  at most one token, when its `/server_info` advertises `prefill_answers_alone`;
  no decode is selected and no KV is transferred.
  [a1e4af1395](https://github.com/sgl-project/sglang/commit/a1e4af13952a48444580a9c8990300dad4350b59)
  `sgl-router/src/server/routes/chat/forward.rs:390-402`
- Legacy bucket routing can match prefill buckets on uncached tokens, so a warm
  request uses the bucket that holds its extend length, spilling to an idle rank
  when all ranks in the bucket queue.
  `sgl-router/src/policies/selection.rs:210-260`
- Engine role and transfer backend: `--disaggregation-mode null|prefill|decode`,
  `--disaggregation-transfer-backend` (default `mooncake`), `--disaggregation-bootstrap-port` (default 8998).
  `python/sglang/srt/arg_groups/fields/disagg.py:55-110`
- Decode KV allocation is `early` (default) or `prefill_complete`: the latter
  retains KV on prefill until prefill finishes, then admits it on decode, and
  must be set on both roles. [de631c3be6](https://github.com/sgl-project/sglang/commit/de631c3be6a2245d76c774d0e5d30cbedf0ffc89)
  `python/sglang/srt/arg_groups/fields/disagg.py:59-69` `python/sglang/srt/disaggregation/common/conn.py:156,487-494`
- Optimistic prefill (`--optimistic-prefill-attempts`) runs forwards before the
  bootstrap wait; parked requests are reclaimed when slots are exhausted.
  [20948cdcc6](https://github.com/sgl-project/sglang/commit/20948cdcc69041d3185a640ac853cd3ac0a665f7)
  `python/sglang/srt/arg_groups/fields/disagg.py:149-151`
- Decode maps a bootstrap room to a prefill DP rank: an explicit
  `disagg_prefill_dp_rank` wins, a single-rank prefill maps to 0, and with
  `follow_bootstrap_room` the room modulo the prefill DP size is used.
  `python/sglang/srt/disaggregation/decode.py:1206-1235`

## 10. Comparison

vLLM keeps P/D routing out of tree and standardizes the data plane: a
connector config plus a handshake contract, with the router free to be any
proxy. SGLang integrates both planes: the Rust router selects prefill and
decode (bucket-first under reorg, the policy ladder under legacy), mints the
bootstrap tuple, and enforces decode admission, while the engine implements the
bootstrap queue and room-to-rank mapping. vLLM's compatibility check is a hash
over layouts and parallelism; SGLang's is a version-group selector plus the
engine's `prefill_info_table`.

## 11. Configuration / Compatibility

- SGLang router, reorg (recommended): `--chat-routing reorg`,
  `--prefill-selector`, `--decode-selector`, `--pd-version-group-label`,
  `--decode-policy power_of_two`, `--decode-dp-rank-policy`,
  `--decode-dispatch-limit`, `--pd-stream-after-prefill`,
  `--pd-one-token-on-prefill-only`, `--max-pending-prefill-tokens`. The legacy
  path adds `--decode-policy legacy_host_affinity`.
  `sgl-router/src/config/cli.rs:181-300`
- SGLang engine: `--disaggregation-mode prefill|decode`,
  `--disaggregation-transfer-backend`, `--disaggregation-bootstrap-port`,
  `--disaggregation-decode-allocation-policy early|prefill_complete`,
  `--optimistic-prefill-attempts`, `--disaggregation-decode-first-token-stream`.
  `python/sglang/srt/arg_groups/fields/disagg.py:55-110,149-151`
- vLLM: `--kv-transfer-config` with `kv_connector`, `kv_role`, `kv_port`,
  `kv_connector_extra_config`; NIXL requires matching handshake compatibility. `vllm/config/kv_transfer.py:85-125`
- Constraint: prefill and decode must agree on KV layout, page size, dtype, and
  model revision; a mismatch is rejected at handshake or admitted unverified
  only with a warning in SGLang's checksum path.
  `python/sglang/srt/arg_groups/fields/disagg.py:84-98`

## 12. Failure Modes / Diagnostics

- Decode workers idle while prefill finishes: KV arrives late or decode
  allocation is `prefill_complete` with too few free slots. Check `--decode-dispatch-limit` and the decode queue.
- Handshake timeout: bootstrap host/port unreachable, or a prefill paired with
  a decode in another version group. Check router logs for
  `NoDecodeWorkersAvailable` and the bootstrap port resolution.
- KV corruption: room mismatch or layout mismatch; SGLang validates `bootstrap_room` in the decode metadata path.
  `python/sglang/srt/disaggregation/decode.py:3451-3495`
- Transfer stalls after prefill: the decode side lacks reserved KV; inspect
  `num_reserved_decode_tokens` (default 512) and `prefill_complete` staging.
  `python/sglang/srt/arg_groups/fields/disagg.py:120-145`

## 13. Performance Evidence

- No measured TTFT/TPOT or transfer-bandwidth numbers were found in either
  pinned tree for the routing layer itself; end-to-end PD benefit depends on model, prompt length, and fabric: 待验证.
- Commit and PR descriptions state mechanisms; any quoted improvement is 提交口径, not a measurement.

## 14. Related Mechanisms

- requires: `mechanisms/disaggregation/kv-handoff.md`, `mechanisms/kv-cache-state/kv-transfer-connector.md`.
- extends: `request-routing.md`; uses: `cache-aware-routing.md` for prefill
  choice and `admission-control.md` for decode gating.
- alternative_to: monolithic serving when transfer overhead exceeds the split.
- measured_by: `mechanisms/observability/end-to-end-metrics.md`.

## 15. Sources

- vLLM: `vllm/config/kv_transfer.py`, `vllm/distributed/kv_transfer/kv_connector/factory.py`,
  `vllm/distributed/kv_transfer/kv_connector/v1/nixl/base_worker.py`.
- SGLang: `sgl-router/src/{buckets_reorg.rs,policies_reorg,policies/selection.rs,policies/decode.rs,workers/decode_gate.rs,workers/manager.rs,server/routes/chat.rs,server/routes/chat/reorg.rs,server/routes/chat/forward.rs,server/routes/chat/preparation.rs,config/cli.rs}`,
  `python/sglang/srt/arg_groups/fields/disagg.py`,
  `python/sglang/srt/disaggregation/{mode.py,decode.py,prefill.py,common/conn.py}`.
- Commits are linked inline in sections 8 and 9.
