---
id: mechanism.routing-control-plane.request
type: mechanism
domain: routing-control-plane
family: routing
title: Request Routing
aliases: [load balancing, worker selection, replica selection, reorg routing, bucket-first routing, power-of-two routing, P2]
frameworks: [vllm, sglang]
phases: [cross-phase, frontend]
bottlenecks: [queueing, cache-miss, network, cpu]
scope: [replica, cluster, frontend]
model_patterns: [dense, moe, multimodal]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A deployment has more engine replicas than a single client connection can use.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Request Routing

## 1. Problem

A deployment has more engine replicas than a single client connection can use.
The operator sees one of three symptoms: a hot replica queues while peers idle
(load skew), a prefix-cached request lands on a replica that has never seen the
prompt (cache miss), or a whole replica's traffic fails during a restart
(retry storm). Request routing maps an incoming request to one worker or DP
rank; it moves TTFT p95 and goodput at fixed replica count, and the workload
that exposes it is many short requests through one endpoint.

## 2. First Principles

Given N workers with pressures `l_i` (queue depth, running tokens, or KV
usage), the router minimizes `E[max_i(l_i + delta_i)]` by spreading arrivals.
With cache affinity, sending to worker `i` saves `min(prefix_i, prompt)`
prefill tokens but may add queueing `W_i`; the crossover is
`route to cache owner iff saved_prefill_time > alpha * (W_owner - W_other)`,
where saved time is proportional to matched tokens and `alpha` converts queue
depth into time. Without a cache signal this reduces to power-of-two-choices:
sample k workers, dispatch to the least loaded, giving `O(log log N)` max load with
high probability instead of `O(log N / log log N)` for random.

## 3. Mechanism

The invariant idea is a two-stage decision. First, reduce the fleet to an
eligible candidate set using hard constraints (health, model identity, role,
tenant, queue limits). Second, rank the survivors with a policy and commit one
choice, with a deterministic tie-break and a retry path that excludes the
failed worker. The policy is a pure function of a request-scoped worker-state
snapshot, so concurrent routers need no consensus; the snapshot may be stale,
and the algorithm must remain stable under staleness.

## 4. Algorithm / Dataflow

1. Parse/tokenize; resolve the model and optional adapter; snapshot worker
   state (health, queue, running tokens, KV usage) once per request.
2. Resolve the candidate domain (model, stage, bucket); apply hard filters
   (overloaded; the legacy path adds the prefix-share floor and role selector).
3. Run the group policy (power-of-two, cache-aware, session-aware under reorg;
   the legacy registry otherwise); commit the choice and its in-flight/affinity
   accounting.
4. Forward; on retryable failure remove the blamed worker and re-enter at 1.

Step 1 is the synchronization boundary: all later stages read the same frozen
snapshot, so one request never sees two inconsistent load views; step 3 is the
only mutation on the request path.

## 5. Data Structures / Tensor Layout

- Reorg: `BucketResolver` resolves a request to `BucketGroups::Plain` or
  `BucketGroups::Pd`, each `EngineGroup` carries its policy and
  `AdmissionLimits`, and `PickRequest` carries tokens, prefix memo, session key
  and cache namespace. `sgl-router/src/buckets_reorg.rs:145-260`
  `sgl-router/src/policies_reorg/mod.rs:20-70`
- `EngineReportedLoadSnapshot`: versioned per-worker/per-rank load table
  (`num_waiting_reqs`, running, KV tokens, timestamp); `Worker` adds URL, mode,
  model ids, version group, bootstrap host/port, and in-flight counters
  `sgl-router/src/workers/worker.rs:226-292`
- Legacy: `SelectionContext`, `CandidateDomain` (ordered workers tagged
  Prefill/Decode with an optional pending-prefill token budget)
  `sgl-router/src/policies/mod.rs` `sgl-router/src/policies/admission.rs:54-116`

## 6. Cost Model

- Compute: O(1) for reorg P2 (two samples) plus an O(N) `partition_admitted`
  scan; the legacy registry adds sampled
  P2 with `k` choices, least-load (O(N)) and round robin (O(1)). Memory: one
  context and snapshot reference per in-flight request; the worker table is
  O(N * dp_size).
- Communication: none for stateless policies; sticky routing keeps a
  per-instance map, so HA needs an external store or deterministic hash.
- When it helps: N >= 2 and a rate where queue imbalance exceeds the router's
  microsecond-scale decision cost; when it does not: one replica, a shared
  downstream bottleneck, or session-pinned work where redistribution breaks correctness.

## 7. When It Helps / When It Does Not

- Helps with homogeneous short requests, bursty arrival, and replicas on one
  model; P2 avoids herding when all routers read the same snapshot.
- Does not help when all replicas share a bottleneck (one KV store, one
  upstream API), or when cache affinity dominates and balancing would evict the
  working set. At high DP size, per-rank routing dominates: a worker with one idle rank is not uniformly loaded.

## 8. vLLM Implementation

- vLLM's API server is a single-engine frontend: `build_app` assembles one
  FastAPI application and `register_api_routers` mounts the serve, models,
  decisions, and scale-out routes on it; there is no in-tree multi-replica
  router. `vllm/entrypoints/launchers/app.py:19` `vllm/entrypoints/launchers/api_server/routers.py:12-77`
- Inside one engine with `--data-parallel-size > 1`, `DPLBAsyncMPClient`
  provides an internal load balancer over DP engine processes.
  [657f2f301a](https://github.com/vllm-project/vllm/commit/657f2f301a431542a731719fa8c6326deacc317d)
  `vllm/v1/engine/core_client.py:1796-1836`
- The DP choice score is `max(client_count * inflight, waiting + running)`,
  plus a KV-pressure penalty `waiting * 6.0 * max(0, kv_cache_usage - 0.5)`;
  the client's own in-flight count is a floor so a burst still spreads when
  coordinator snapshots race. [59a6b0411d](https://github.com/vllm-project/vllm/commit/59a6b0411d1817c712728a17fa8c2e0cdb4cf1f9)
  `vllm/v1/engine/core_client.py:1864-1894`
- A request-supplied `data_parallel_rank` bypasses the balancer
  [c8dcc15921](https://github.com/vllm-project/vllm/commit/c8dcc159214a20650451dcd64b226f56671763f1),
  as does a late-interaction pooling hint
  [7279374f91](https://github.com/vllm-project/vllm/commit/7279374f9108652296a8f38b6f9c7f0585a0cda4);
  engine identity is otherwise chosen by the DP load balancer, with engines
  indexed in rank order. `vllm/v1/engine/core_client.py:1837-1862`
- `DPCoordinator` aggregates per-engine `(waiting, running, kv_cache_usage)`
  stats and publishes them to frontend processes; the client applies stats
  updates in its own task, not per request.
  `vllm/v1/engine/coordinator.py:23-35,160-460,472-476`
  `vllm/v1/engine/core_client.py:1670-1690`
- Streaming-input sessions stay on the engine chosen for the first request
  [c68eb98b69](https://github.com/vllm-project/vllm/commit/c68eb98b69f4863d94318fbe9dedf654be0c5945).
  A single non-streaming in-flight abort routes through `reqs_in_flight` to its
  engine, but a streaming-input abort is broadcast to every engine.
  `vllm/v1/engine/core_client.py:1805-1855,1983-1999`

## 9. SGLang Implementation

- The recommended routing path is `--chat-routing reorg` (the README and
  ARCHITECTURE describe it; omitting the flag keeps the legacy path with
  `--policy round_robin`). A request is resolved to a bucket, then each group
  runs one of three policies: `power_of_two` (default), `cache_aware`, or
  `session_aware`; reorg rejects every other policy, `--decode-policy` other
  than `power_of_two`, and `--filter` other than `overloaded`.
  `sgl-router/src/config/cli.rs:258-269`
  `sgl-router/src/policies_reorg/factory.rs:145-180`
  `sgl-router/README.md:166-168`
- Power-of-two samples two distinct admitted engines and picks the better-ranked
  one for the stage (prefill compares estimated prefill queue time, waiting
  uncached tokens, waiting, running, then in-flight; decode compares waiting and
  running, then KV usage). The legacy path uses a power-of-k-choices variant
  whose sample size defaults to two.
  [6e8fe176be](https://github.com/sgl-project/sglang/commit/6e8fe176be9cc0dbbebee3e87a841359f4fa5daa)
  `sgl-router/src/policies_reorg/power_of_two.rs:1-55` `sgl-router/src/policies/power_of_two.rs:1-10,43-52` `sgl-router/src/config/types.rs:630`
- `cache_aware` prefers the admitted worker holding the longest cached prompt
  (thresholds and candidate bounds in `cache-aware-routing.md`);
  `session_aware` binds a session header to a worker. Both fall back to
  power-of-two when no preferred worker admits.
  `sgl-router/src/policies_reorg/cache_aware.rs:298-380`
  `sgl-router/src/policies_reorg/session_aware.rs:77-170`
- DP-rank selection inside a chosen worker is first-match: routing-key hash,
  then deepest cached prefix, then `--dp-rank-policy` (`least_in_flight` default, `round_robin`, `least_tokens`).
  [009b31b010](https://github.com/sgl-project/sglang/commit/009b31b0100d45629797261c5b61b3f8eaed5ad0)
  `sgl-router/src/policies/dp_rank.rs:1-10,72-120` `sgl-router/src/config/types.rs:168-186`
- `least_tokens` charges each rank its current KV plus every held request at
  the fleet's median KV-per-request, so a rank full of young requests is ranked
  by where it is heading, not by lagging KV usage.
  
  `sgl-router/src/policies/dp_rank.rs:12-70`
- Bucket routing under reorg: `--bucket-config` defines plain or P/D buckets by
  input/context length with optional TTFT/TPS SLOs; a group may override its
  policy, admission and affinity, and buckets are tried in SLO-preference,
  capacity, then rank order.
  [aedda8377e](https://github.com/sgl-project/sglang/commit/aedda8377e4521ec402192b3f3aaa9534175b544)
  `sgl-router/src/policies_reorg/factory.rs:37-70` `sgl-router/src/buckets_reorg.rs:397-440`
- Circuit breaking is on by default; consecutive failures open the breaker for
  a cool-down, and `--disable-circuit-breaker` turns it off.
  [6e8fe176be](https://github.com/sgl-project/sglang/commit/6e8fe176be9cc0dbbebee3e87a841359f4fa5daa)
  [a3abea3560](https://github.com/sgl-project/sglang/commit/a3abea35609eeeff7e165486dd614963af211161)
  `sgl-router/src/config/types.rs:807-820` `sgl-router/src/config/cli.rs:344`
- Retries use jittered exponential backoff in `[d/2, d]` with
  `d = min(initial * 2^(retry-1), max)`, default 50 ms initial and 2000 ms cap.
  
  `sgl-router/src/config/types.rs:20-70`
- Workers can be listed, added, and removed at runtime through the router's
  worker-management API, which reconciles discovery state without a restart.
  
  `sgl-router/src/server/routes/workers.rs`
- Legacy compatibility: `--chat-routing legacy` keeps the nine-policy registry
  (`round_robin` default, `random`, `power_of_two`, `load_based`,
  `fused_score`, `score_policy`, `session_aware`, `cache_aware`, `sticky`), the
  prefill ladder, and the legacy bucket schema. Its hard admission returns a
  primary and a backup and falls back to a min-load sample.
  `sgl-router/src/config/types.rs:127-165`
  `sgl-router/src/policies/selection.rs:210-362`
  `sgl-router/src/policies/admission.rs:400-493`

## 10. Comparison

vLLM keeps routing inside one process group: the API server is bound to one
engine or DP group, cross-replica balancing is delegated to an external
router, and the internal DPLB chooses a DP rank from coordinator stats plus
local in-flight counts. SGLang ships the router in-tree as a separate Rust
process; it selects a worker first and a DP rank second, bucket-first under
reorg (or via the legacy ladder), and composes cache, session, bucket, and load
signals. The state difference matters: vLLM routes on a 100 ms stats stream,
while SGLang keeps per-worker event subscriptions and affinity maps, so it is
cache-aware without an external index (or with one via `--kv-indexer-endpoint`).

## 11. Configuration / Compatibility

- vLLM: `--data-parallel-size`, `--data-parallel-rank`/request-level rank, and
  `--max-num-queued-reqs`/`--max-num-queued-tokens` for frontend admission (see
  `admission-control.md`). Cross-replica routing needs an external router; vLLM
  publishes the signals (see `cache-aware-routing.md`).
- SGLang router, reorg (recommended): `--chat-routing reorg`, `--policy
  power_of_two|cache_aware|session_aware`, `--worker-urls` or service
  discovery, `--prefill-selector`/`--decode-selector` (PD), `--dp-aware`,
  `--dp-rank-policy`, `--decode-dp-rank-policy`,
  `--bucket-config`, `--disable-circuit-breaker`.
- Legacy path: `--policy round_robin|random|load_based|fused_score|score_policy|sticky`,
  `--filter prefix_cache`, `--worker-queue-limit`, `--saturation-queue-floor`
  (legacy-only; `--filter overloaded` is also accepted under reorg).
  `sgl-router/src/config/cli.rs:181-350,461-606`
- Model routing is by model id or alias; a `model:adapter` suffix resolves to
  the base model plus adapter, and multiple model families share one router via per-model config.
  
  `sgl-router/src/config/types.rs:455-474`

## 12. Failure Modes / Diagnostics

- Hot replica with idle peers: check that the policy receives fresh load
  samples; a worker without `/server_info` load publishing is invisible to
  admission and least-load. Reorg selection failures log `reorg selection
  failed` and return 503; the legacy path exposes
  `sgl_router_policy_selection_failures_total` and the per-policy decision
  metric, where a `cache_aware` run with no samples makes the queue gate inert
  and logs a sampled warning (`sgl-router/src/policies/selection.rs:445-470`,
  `sgl-router/src/server/routes/chat/reorg.rs:124-148`).
- Sticky (legacy) and session affinity are per-router-instance and rebind on
  restart, so a router failover reshuffles sessions. Retry storm: confirm the
  blamed worker is excluded (`retry_excluding`) and `--retry-max-attempts` is
  bounded.
- 503 from every worker: on the legacy path distinguish `ProposalEmpty` (no
  candidate) from `PrefillAdmissionExhausted`/`CacheCandidatesExhausted` via the
  failure-reason metric; reorg reports `NoPrefillWorkersAvailable`,
  `NoDecodeWorkersAvailable`, or `PolicySelectionFailed`.
  `sgl-router/src/policies/selection.rs:692-742`
  `sgl-router/src/server/routes/chat/reorg.rs:124-148`

## 13. Performance Evidence

- No measured end-to-end routing numbers were found in either pinned tree's
  tests or docs; commit-message claims are 提交口径, not measurements. Reorg
  routing ships no benchmarked configuration: 待验证. The reorg bucket policy
  caps its member scan at `MEMBER_SCAN_MAX` (`sgl-router/src/policies/buckets.rs:29-30`);
  the scan is O(N) in admitted members.

## 14. Related Mechanisms

- uses: `cache-aware-routing.md`, `admission-control.md`, `pd-routing.md`.
  alternative_to: external L7 load balancers; measured_by:
  `mechanisms/observability/end-to-end-metrics.md`; failure_mode:
  `mechanisms/reliability-capacity/admission-backpressure.md`.

## 15. Sources

- vLLM: `vllm/v1/engine/{core_client,coordinator}.py`, `vllm/entrypoints/launchers/{app.py,api_server/routers.py}`.
- SGLang: `sgl-router/src/{buckets_reorg.rs,policies_reorg,policies,config,workers}/*.rs`; commits inline.
