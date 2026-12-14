---
id: mechanism.routing-control-plane.cache-aware
type: mechanism
domain: routing-control-plane
family: cache-affinity
title: Cache-aware Routing
aliases: [prefix-affinity routing, KV-aware routing, cache locality routing, reorg cache aware, affinity balanced routing]
frameworks: [vllm, sglang]
phases: [cross-phase, frontend]
bottlenecks: [cache-miss, queueing, network]
scope: [replica, cluster, frontend]
model_patterns: [dense, moe, multimodal]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Prefix caching makes TTFT depend on which replica receives a request.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Cache-aware Routing

## 1. Problem

Prefix caching makes TTFT depend on which replica receives a request. A prompt
whose first 8K tokens are cached on worker A prefills only the rest; on worker
B it recomputes all 8K. A load-only router spreads arrivals uniformly and
destroys locality: the operator sees a high cluster-wide hit count with a low
per-request hit rate, and TTFT p95 swings with arrival order. This mechanism
routes to the longest-prefix worker, but refuses affinity when that worker's
queue costs more than the saved prefill.

## 2. First Principles

For `T` tokens with `M_i` cached on worker `i` and block size `b`, prefill work
on `i` is `T - b*floor(M_i/b)`. Routing to the owner saves
`s_i = b*floor(M_i/b)` token-computations but adds wait `W_i - min_j W_j`; it
pays when `(s_i / R_prefill) > beta * (W_i - W_min)`, with `R_prefill` in
tokens/s and `beta` converting queue depth to seconds. The signal costs: an
index must know per-worker residency, and that knowledge is stale by one event
delay. So a router needs (a) a content-addressed block key, (b) a residency
index fed by cache events, and (c) a load signal fresh enough to bound the
staleness penalty.

## 3. Mechanism

Hash the prompt in fixed-size blocks, chaining each hash to its parent so a
prefix is a path, not a set. Maintain a block-hash tree whose nodes record which
workers, DP ranks, and storage tiers hold the chain ending there. On arrival,
walk the request's chain and take the deepest node per worker: that depth is
the matched prefix. Bound the candidate set, apply the engine admission caps,
and rank survivors by uncached work then load; prefer the best admitted prefix
owner, or compare it with a load alternative in balanced mode, and fall back to
a load policy when none survives.

## 4. Algorithm / Dataflow

1. Tokenize and compute the block-hash chain (SHA256 chained or the worker's
   native page hash); query the index (local radix tree, or `--kv-indexer-endpoint`).
2. Project matches onto workers and DP ranks, yielding `matched_prefix_tokens`
   and `uncached_tokens`; drop candidates below the absolute/relative cache gate
   and bound the set (at least `min_workers`, at most `max_workers` or a fleet fraction).
3. Admit candidates through the per-engine caps (waiting, pending prefill,
   in-flight, KV/running usage); prefer the best admitted owner (`prefer`), or
   compare it with a power-of-two alternative (`balanced`), falling back to
   power-of-two when none admits. The legacy path instead runs the queue gate
   and pressure guard.
4. After dispatch, optionally stake the placement ("pending prefix") until the
   worker's own `BlockStored` event confirms it.

## 5. Data Structures / Tensor Layout

- Block hash: signed `i64` in SGLang (top 64 bits of SHA256), bytes or int in
  vLLM (`ExternalBlockHash`); chains are `parent_hash -> block_hash`. `sgl-router/src/state/kv_events/hash.rs:1-45`
  `sgl-router/src/state/kv_events/wire.rs:60-90` `vllm/v1/core/kv_cache_utils.py:45-55`
- `HashTree`: 32 shards keyed by the chain's root hash; a node holds `children`,
  a reverse `by_hash` index, and a worker map with `Tiers` (GPU, CPU pinned,
  disk, external). `KvWorkerId` is `(url, dp_rank)`; `prefix_depths` returns
  per-worker matched depth.
  `sgl-router/src/state/kv_events/tree.rs:1-80,130-147,185-215,426-450,1041-1100`
- `CacheNamespace` is `cache_salt` + `lora_name` + an `ambiguous` flag when a
  request names several namespaces; all enter the block-hash key. `sgl-router/src/state/kv_events/hash.rs:40-60`
- Legacy `CacheCandidate`: worker, matched prefix tokens/blocks, uncached tokens, range id, optional pending-prefill budget.
  `sgl-router/src/policies/mod.rs:223-238`

## 6. Cost Model

- Compute: hashing `T/b` blocks (SHA256, microseconds per block); lookup O(prompt blocks) under one shard read lock.
- Memory: one node per distinct block chain plus a reverse-index entry per
  `(hash, node)`; `evict_lru` caps total nodes.
- Communication: one event per `BlockStored`/`BlockRemoved` per block group;
  vLLM batches over ZMQ, SGLang publishes msgpack batches per `(worker, dp_rank)`.
- When it helps: shared system prompts, multi-turn chat, RAG preambles, fleets
  large enough that random placement yields a low hit rate.
- When it does not: unique or very short prompts where lookup and event
  bandwidth exceed saved prefill, or a hot owner whose queue exceeds the saving.

## 7. When It Helps / When It Does Not

- Helps when `matched_prefix_tokens` is a large prompt fraction and spare
  capacity is spread across workers; multi-turn sessions compound it because every turn extends the same chain.
- Does not help when all replicas share one cache store, or when cache events
  are disabled and every worker looks cold.
- In the legacy policy the queue gate and saturation floor are the safety
  valves (affinity kept only below `--worker-queue-limit`; the floor keeps the
  prefix when the whole fleet queues). The reorg policy rejects both flags
  (`sgl-router/src/config/cli.rs:565-580`).

## 8. vLLM Implementation

- vLLM has no in-tree cross-replica cache-aware router at this pin; it provides
  the signal. `BlockStored`/`BlockRemoved`/`AllBlocksCleared` carry
  `block_hashes`, `parent_block_hash`, `token_ids`, `block_size`, `medium`,
  `lora_name`, `extra_keys`, `group_idx`, and `session_id`.
  [0be6d05b5e](https://github.com/vllm-project/vllm/commit/0be6d05b5ea92dae61cd83f26fea05a48d227802)
  `vllm/distributed/kv_events.py:57-150`
- The publisher is ZMQ, configured by `--kv-events-config` JSON: `publisher`,
  `endpoint` (default `tcp://*:5557`), `replay_endpoint`, `buffer_steps`, `hwm`, `topic`; `KVEventsConfig` gates it.
  
  `vllm/config/kv_events.py:11-78` `vllm/engine/arg_utils.py:1922`
- The hash is `H(parent_hash, token_ids, extra_keys)`; extra keys carry LoRA
  name, multimodal `(identifier, offset)` pairs, `cache_salt`, and
  prompt-embedding digests, so tenants with identical tokens do not collide.
  [765872e7ed](https://github.com/vllm-project/vllm/commit/765872e7ed5b6f372f0898a67e48d3365fa28139)
  `vllm/v1/core/kv_cache_utils.py:677-715,747-777`
- Salting prevents a side channel where one tenant probes another's
  prefix-cache state; the salt enters the first block's extra keys.
  [77073c77bc](https://github.com/vllm-project/vllm/commit/77073c77bc2006eb80ea6d5128f076f5e6c6f54f)
  `vllm/v1/core/kv_cache_utils.py:699-703`
- The only in-engine cache-aware decision is admission ordering, and it is
  opt-in: above `--cache-aware-admission-threshold` (default 0.5) KV usage, the
  scheduler reorders the first `--cache-aware-admission-window` waiting requests
  by deepest cached prefix (the window defaults to 0, which admits in arrival
  order; prefix caching and the `fcfs` policy are required), preserving
  blocked/partially-computed slots.
  
  `vllm/config/scheduler.py:252-267` `vllm/v1/core/sched/scheduler.py:2934-2972`

## 9. SGLang Implementation

- Workers publish chained SHA256 block hashes: `get_hash_str` chains on the
  previous block's full 32-byte digest and `hash_str_to_int64` keeps the top 64
  bits as signed int. Events seed `sha256("sglang-cache-salt-v1\\0" + cache_salt)` and omit `extra_key`; storage uses
  `storage_namespace_seed(extra_key, cache_salt)`. One publisher per independent
  KV cache (attention-DP rank, else pure-DP index) matches `/server_info`.
  `python/sglang/srt/mem_cache/utils.py:95-155` `python/sglang/srt/disaggregation/kv_events.py:47-79`
- The router mirrors the hash exactly (SHA256 over the prior digest plus each
  token as 4 little-endian bytes, truncated to i64; a bigram path handles EAGLE
  pairs). Each `(worker_url, dp_rank)` gets a ZMQ SUB task decoding topic,
  big-endian seq, and msgpack batch, repairing gaps via the replay ROUTER.
  [6e8fe176be](https://github.com/sgl-project/sglang/commit/6e8fe176be9cc0dbbebee3e87a841359f4fa5daa)
  `sgl-router/src/state/kv_events/hash.rs:1-40,108-200` `sgl-router/src/state/kv_events/subscriber.rs:1-55`
- `KvEventIndex` couples tree, load table, subscriber registry, and pump task;
  `live_workers` filters removed-worker events and the channel holds 1024
  batches. The tree is sharded 32 ways by root hash, `BlockRemoved` resolves
  through `by_hash`, `match_prefix` returns the carriers of the deepest
  matched node (any tier counts as resident), and `prefix_depths` returns
  each worker's deepest depth.
  
  [6e8fe176be](https://github.com/sgl-project/sglang/commit/6e8fe176be9cc0dbbebee3e87a841359f4fa5daa)
  `sgl-router/src/state/kv_events/index.rs:1-45,80-90,243-260,522-560`
  `sgl-router/src/state/kv_events/tree.rs:1-80,130-147,986-1088,1641-1700`
- On the recommended reorg path, `policies_reorg::CacheAwarePolicy` drops
  matches below `--cache-affinity-min-matched-tokens` (1024) or
  `--cache-affinity-min-match-ratio`, caps candidates at
  `max(min_workers=8, ceil(ratio=0.05*N))` and `max_workers=32`, then sorts by
  uncached tokens and prefill load. It prefers the best admitted prefix owner
  (`--affinity-mode prefer`, default); `balanced` compares that owner with a
  power-of-two alternative and switches only above `--affinity-load-factor`
  (2) and `--affinity-load-gap` (1024 tokens / 4 requests), falling back to
  power-of-two among admitted engines.
  [fcb080bd40](https://github.com/sgl-project/sglang/commit/fcb080bd4007d88c76fd901a07248066b460684a)
  
  `sgl-router/src/policies_reorg/cache_aware.rs:199-380`
  `sgl-router/src/policies_reorg/affinity.rs:12-68`
  `sgl-router/ARCHITECTURE.md:86-100`
- The legacy `--chat-routing legacy` cache policy instead runs the queue gate
  (at/above `--worker-queue-limit` rejects; unknown queue admits),
  `--saturation-queue-floor`, and the pressure guard
  (`--cache-switch-margin-tokens` 1024, `--pressure-abs-threshold-tokens` 1024,
  `--pressure-rel-threshold` 1.5). Reorg rejects those flags at startup.
  `sgl-router/src/policies/cache_aware.rs:28-160`
  `sgl-router/src/policies/admission.rs:185-260,400-493`
  `sgl-router/src/config/cli.rs:565-575`
- Pending prefixes stake a cold prompt before events confirm it
  (`--cache-pending-prefix-ttl-ms`, `--cache-pending-prefix-max-followers`,
  `--cache-pending-prefix-consult-below`); media affinity remembers an image
  chat for `--cache-media-affinity-ttl-ms` and bypasses the token floor. The
  radix-tree provider merges both into the matched depths, so the reorg
  cache-aware policy sees them too.
  [eabb11a4c1](https://github.com/sgl-project/sglang/commit/eabb11a4c15ae90531deb33bf23616d59c032589)
  [06bfee965f](https://github.com/sgl-project/sglang/commit/06bfee965f3135e183d716323b37fe6956dfc43e)
  `sgl-router/src/state/kv_events/prefix_provider.rs:20-55,100-190`

## 10. Comparison

vLLM publishes a complete event schema and stops: the router is external, and
the engine's only locality decision is waiting-queue reordering under pressure.
SGLang ships the consumer in-tree (sharded tree, reorg prefer/balanced affinity
selection with per-engine admission, pending stakes, pluggable indexer); the
queue-gate and pressure-guard variant is the legacy path. vLLM is richer per
event; SGLang is richer per decision.

## 11. Configuration / Compatibility

- vLLM: `--kv-events-config '{"publisher":"zmq","endpoint":"tcp://*:5557"}'`;
  `--cache-aware-admission-window N` and `--cache-aware-admission-threshold 0.5`
  enable in-engine reordering; `cache_salt` is per request.
  `vllm/config/kv_events.py:11-60` `vllm/config/scheduler.py:252-267`
- SGLang router, reorg (recommended): `--chat-routing reorg --policy cache_aware`,
  `--cache-prefix-provider radix_tree|indexer`, `--kv-indexer-endpoint`,
  `--cache-affinity-min-matched-tokens`, `--cache-affinity-min-match-ratio`,
  `--cache-candidate-{min-workers,ratio,max-workers}`, `--min-load-choices 2`,
  `--affinity-mode prefer|balanced`, `--affinity-balanced-by`,
  `--affinity-load-factor`, `--affinity-load-gap`, `--cache-pending-prefix-*`,
  `--cache-media-affinity-ttl-ms`.
- Legacy-only cache controls (rejected under reorg): `--cache-switch-margin-tokens`,
  `--worker-queue-limit`, `--saturation-queue-floor`, `--pressure-*`,
  `--disable-pressure-guard`.
  `sgl-router/src/config/cli.rs:351-575`
- Engine side: `--kv-events-config` must be set or the router sees no cache
  state; `--load-publish-endpoint` feeds the queue gate and requires it for
  port discovery. `python/sglang/srt/arg_groups/fields/observability.py:139-150`
## 12. Failure Modes / Diagnostics

- Hit rate near zero with events enabled: hashes disagree; check page size,
  bigram flag, and salt seeding. `sgl-router/src/state/kv_events/hash.rs:1-40`
- Affinity sends everything to one worker: admission caps are unset or the
  load feed is stale. On reorg, read `sgl_router_active_load`,
  `sgl_router_worker_inflight_requests`, and the KV-tree/event counters; a
  selection that exhausts admission logs `reorg selection failed` and returns
  503. The legacy path's `sgl_router_cache_aware_decisions_total` labels
  (`cache_hit`, `cache_miss`, `cache_worker_queued`, `all_queued`,
  `idle_spill`) describe the queue gate and are not emitted under reorg.
  `sgl-router/src/server/metrics.rs:19-59`
  `sgl-router/src/server/routes/chat/reorg.rs:124-148`
  `sgl-router/src/policies/selection.rs:116-135`
- Tenant bleed: two tenants sharing a prompt without a salt means the second
  gets the first's KV; set `cache_salt` per tenant. `vllm/v1/core/kv_cache_utils.py:699-703`

## 13. Performance Evidence

- No measured hit-rate or TTFT numbers were found in either pinned tree;
  the benefit is workload-dependent: 待验证. Commit messages describe
  mechanisms, not outcomes; any number from them is 提交口径.

## 14. Related Mechanisms

- requires: `mechanisms/kv-cache-state/prefix-cache.md`, `mechanisms/kv-cache-state/eviction-admission.md`; extends:
  `request-routing.md`.
- conflicts_with: pure least-load routing when load skew exceeds the hit value;
  measured_by: `mechanisms/observability/cache-state-metrics.md`; alternative_to: a shared prefix-cache store.

## 15. Sources

- vLLM: `vllm/distributed/kv_events.py`, `vllm/config/kv_events.py`,
  `vllm/v1/core/kv_cache_utils.py`, `vllm/v1/core/sched/scheduler.py`.
- SGLang: `sgl-router/src/state/kv_events/{hash,wire,tree,index,subscriber,prefix_provider}.rs`,
  `sgl-router/src/policies_reorg/{cache_aware,affinity,admission}.rs`,
  `sgl-router/src/buckets_reorg.rs`,
  `sgl-router/src/policies/{cache_aware,admission,selection}.rs`, `sgl-router/src/config/{types,cli}.rs`,
  `python/sglang/srt/{disaggregation/kv_events.py,mem_cache/utils.py}`; `sgl-router/ARCHITECTURE.md`.
  Commits are linked inline above.
