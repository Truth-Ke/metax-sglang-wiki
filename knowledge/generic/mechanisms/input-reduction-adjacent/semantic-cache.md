---
id: mechanism.input-reduction-adjacent.semantic-cache
type: mechanism
domain: input-reduction-adjacent
family: semantic-cache
title: Semantic Cache
aliases: [response cache, similarity cache, embedding cache]
frameworks: [vllm, sglang]
phases: [frontend, cross-phase]
bottlenecks: [compute, queueing, cache-miss]
scope: [frontend, cluster]
model_patterns: [dense, moe]
priority: P2
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: inferred
description: 'Many production workloads contain near-duplicate requests: the same support question phrased differently, a canonical FAQ, or a shared system prompt with a small variable suffix.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Semantic Cache

## 1. Problem

Many production workloads contain near-duplicate requests: the same support
question phrased differently, a canonical FAQ, or a shared system prompt with a
small variable suffix. An exact prefix cache misses all of these unless the
token prefix is byte-identical. The symptom is repeated full prefill and decode
for semantically equivalent queries, high TTFT at modest unique-question
volume, and GPU cost that scales with traffic rather than with new information.

Semantic caching is an **adjacent** optimization: at the review pins neither
vLLM nor SGLang implements an embedding-based response cache. Both implement
the exact-match KV substrate a semantic layer can sit in front of.

## 2. First Principles

For hit rate `h`, engine cost per miss `C_engine`, lookup cost `C_lookup`, and
false-positive rate `h_fp` with error cost `C_error`:

```
net_saving ≈ h·(C_engine − C_lookup) − (1−h)·C_lookup − h_fp·C_error
```

A hit bypasses prefill **and** decode, so the saving is larger than a prefix
cache hit of the same length. The price is correctness: the returned response
was generated for a different prompt. The cache key must therefore include the
model identity/version, system prompt, sampling-relevant parameters, tenant,
and any retrieval context that changes the answer.

Semantic cache and prefix KV cache are complementary and must not be confused:

- **Prefix KV cache** requires exact token-prefix identity, reuses KV state,
  and still computes the suffix and all output tokens. Correctness is exact.
- **Semantic response cache** requires only embedding similarity, returns a
  stored response, and computes nothing. Correctness depends on the threshold
  and on invalidation.

## 3. Mechanism

Embed the normalized query, search an approximate-nearest-neighbor index
restricted to the request's namespace (tenant, model version, parameters),
apply a similarity threshold and TTL, and either stream the stored response or
call the engine and store the new response. The invariant is that a cache entry
is valid only for one namespace and one model version; similarity is a gate,
not an identity.

## 4. Algorithm / Dataflow

1. Normalize the query (trim, canonicalize whitespace/case per policy) and
   build the namespace key: tenant, model/revision, system prompt hash, and
   decoding parameters that affect the answer.
2. Embed the normalized query with a pinned embedding model.
3. ANN-search the namespace's index for the top-k candidates.
4. Accept a candidate only if similarity ≥ threshold, TTL has not expired, and
   its stored metadata matches the namespace.
5. Hit: stream the stored response (and usage metadata) without touching the
   engine.
6. Miss: call the engine, then store the response together with the embedding,
   namespace, and expiry. Optionally store only deterministic/low-temperature
   responses.
7. Invalidate the namespace on model/weight change, prompt-template change, or
   policy update.

Synchronization: lookup must complete before the engine call; a cache stampede
guard (single-flight per key) is needed or concurrent misses duplicate work.

## 5. Data Structures / Tensor Layout

- **Embedding**: float vector (dimension set by the embedding model), normalized for cosine similarity.
- **ANN index**: HNSW/IVF structure over embeddings, partitioned by namespace.
- **Entry metadata**: namespace key, model revision, prompt-template hash, sampling params, creation time, TTL, response payload.
- **Response payload**: text/stream chunks, finish reason, usage counts.
- **Exact-prefix substrate in the engines**: chained block hashes plus an `extra_key`/`cache_salt` namespace.

## 6. Cost Model

- **Compute**: embedding + ANN lookup per request; no engine compute on a hit.
- **Memory**: embedding index and response store grow with unique queries; response payloads can be large.
- **Communication**: embedding service and cache-store calls; none inside the engine on a hit.
- **When it helps**: high semantic repetition, short-to-medium answers, low temperature, stable model and prompt, tolerant SLO on correctness.
- **When it does not**: personalized or time-sensitive answers, high-temperature/creative tasks, long-tail queries, or a threshold low enough to leak wrong answers.

## 7. When It Helps / When It Does Not

- **FAQ/support** is the canonical win: many paraphrases, few canonical answers.
- **Agentic/multi-turn** helps only for repeated sub-questions; conversation state usually changes the answer.
- **RAG** helps when the retrieved context is identical; if retrieval differs, the cache key must include it or the answer may be stale.
- **Multi-tenant** requires strict namespace isolation; a shared semantic index is a data-leak risk.
- **Exact-answer domains** (code, math, regulated advice) need a very high threshold or no semantic cache at all.

## 8. vLLM Implementation

- No semantic/response cache exists at the pin: searches for `semantic_cache`, `SemanticCache`, `response_cache`, and `ResponseCache` under `vllm/` returned no implementation. The native cache is exact-prefix KV only. `vllm/config/cache.py:271-273`
- Prefix caching hashes a block together with its parent hash and optional extra keys; identity is exact token content, not embedding similarity. `vllm/v1/core/kv_cache_utils.py:747-782`
- `cache_salt` is a request-level namespace that prevents side-channel prefix reuse across tenants; a semantic cache must apply the same isolation rule. `vllm/entrypoints/openai/chat_completion/protocol.py:538-545` [77073c77bc](https://github.com/vllm-project/vllm/commit/77073c77bc2006eb80ea6d5128f076f5e6c6f54f)
- `cache_salt` is supported across completions and responses, so the namespace concept is already part of the public API surface. [19c863068b](https://github.com/vllm-project/vllm/commit/19c863068b2d70a452bde25318dbcf04f274ad19)
- The engine exposes `/tokenize`, `/detokenize`, and `/tokenizer_info` endpoints; an external semantic layer can use them to canonicalize and count tokens before deciding to bypass the engine. `vllm/entrypoints/serve/tokenize/api_router.py:35-91`
- Cache storage is not part of the engine: no API stores a response keyed by embedding or invalidates it on model reload. Any such store must live in the proxy and include the served model revision in its key; the engine exposes only tokenization/counting. `vllm/entrypoints/serve/tokenize/api_router.py:35-90`

## 9. SGLang Implementation

- No semantic/response cache exists at the pin: searches for `semantic_cache`, `SemanticCache`, `response_cache`, and `ResponseCache` under `python/sglang/` returned no implementation. `python/sglang/srt/mem_cache/radix_cache.py:318`
- `RadixCache.match_prefix` matches token IDs plus an optional `extra_key`; the doc states that entries with different `extra_key` values never share prefix nodes, which isolates LoRA/adapter IDs, sampling salt, cache version, or retrieval context. `python/sglang/srt/mem_cache/radix_cache.py:405-465`
- The scheduler carries both `extra_key` and `cache_salt` into prefix matching, so a semantic layer can reuse the same namespace fields rather than inventing a parallel key. `python/sglang/srt/managers/schedule_policy.py:623-650`
- Cache-salt namespaces are propagated into KV events, so external routers/caches can observe the same isolation boundary. [385903b0ac](https://github.com/sgl-project/sglang/commit/385903b0acd69455cb688b5cb5e3afcc0fd91598)
- HiCache storage pages are isolated by extra key, extending exact-match isolation to host/disk tiers. [0b415fa573](https://github.com/sgl-project/sglang/commit/0b415fa57312337903478ed30e00ab3ab714548e)
- Request-scoped KV hints are forwarded to storage backends, giving an external cache layer a way to attach request identity to tiered entries. [448efb1318](https://github.com/sgl-project/sglang/commit/448efb13186f1ee8f3b0985900e25b1bee0cd508)
- Caller namespaces are preserved in KV events, so the namespace is not lost when the request crosses the cache event boundary. [d41c86fbca](https://github.com/sgl-project/sglang/commit/d41c86fbcab200c3a52db222d177a42f52d44e26)
- There is no response store, embedding index, threshold, TTL, or invalidation API in the engine; the implementation must be an external proxy. `python/sglang/srt/mem_cache/radix_cache.py:405-465`

## 10. Comparison

Neither engine implements semantic caching. vLLM's exact-prefix cache exposes
`cache_salt` at the request API; SGLang's radix cache exposes `extra_key` and
`cache_salt` and carries them through scheduling, storage tiers, and KV events.
For a semantic layer, vLLM provides the cleaner public namespace field, while
SGLang provides richer propagation into tiered storage. In both cases the
semantic index, threshold, response store, TTL, and invalidation are external
responsibilities. Prefix KV caching remains correct-by-construction; semantic
caching is probabilistic and needs an accuracy gate.

## 11. Configuration / Compatibility

- No engine flag enables a semantic cache in either repo at the pins. The
  adjacent configuration is exact-prefix caching and its namespace:
  vLLM `--enable-prefix-caching` (default true), `cache_salt`;
  SGLang radix cache (`disable_radix_cache` defaults false), `extra_key`,
  `cache_salt`. `vllm/config/cache.py:271-273`
  `python/sglang/srt/mem_cache/radix_cache.py:405-465`
  `python/sglang/srt/arg_groups/fields/memory.py:75-81`
- External requirements: an embedding model with a fixed version, an ANN index
  with per-namespace partitioning, a response store with TTL/invalidation, and
  a single-flight guard against stampedes.
- Correctness constraints: never cross tenants; never share across model
  revisions or prompt templates; do not cache non-deterministic sampling
  results unless the policy explicitly allows it.

## 12. Failure Modes / Diagnostics

- **False-positive answer** -> threshold too low or embeddings collapse
  distinct intents. Raise the threshold, add a lexical/metadata check, and
  measure error rate on a labeled paraphrase set.
- **Stale answer after model/prompt change** -> namespace key omits the model
  revision or template hash. Invalidate on every deploy; include both in the key.
- **Cross-tenant leak** -> shared index without tenant partition. Mirror the
  engine's `cache_salt`/`extra_key` isolation; never search across namespaces.
- **Cache stampede** -> many concurrent misses for the same key. Add
  single-flight or request coalescing.
- **Hit rate collapses after an embedding-model upgrade** -> old vectors are
  incompatible with new ones. Version the embedding model in the index and
  rebuild rather than mixing.
- **Engine-side prefix hit is mistaken for a semantic hit** -> a semantic
  cache must report its own hit/miss metric; otherwise token-level prefix hits
  hide response-cache behavior. `vllm/config/cache.py:271-273`

## 13. Performance Evidence

No measured numbers were produced; every value is `待验证`.

| gpu | dtype | shape | metric | value | source |
|---|---|---|---|---|---|
| any | BF16 | FAQ workload | hit rate | 待验证 | external cache metrics |
| any | BF16 | hit vs. miss | TTFT saved | 待验证 | this protocol |
| any | BF16 | hit vs. miss | GPU seconds saved | 待验证 | this protocol |
| any | BF16 | labeled paraphrase set | false-positive rate | 待验证 | application eval |

Protocol: replay a production query log through the proxy; record hit rate,
false-positive rate at the chosen threshold, TTFT on hit/miss, and engine
tokens avoided. Report the embedding and LLM versions with every number.

## 14. Related Mechanisms

- `../input-reduction-adjacent/input-reduction.md` — reduces the prompt when the cache misses.
- `../kv-cache-state/prefix-cache.md` — exact-match KV reuse inside the engine.
- `../kv-cache-state/cache-offload-tiering.md` — extends exact reuse across tiers.
- `../routing-control-plane/cache-aware-routing.md` — routes to the replica holding a prefix.
- `../routing-control-plane/semantic-routing.md` — embedding-based routing, which shares the embedding infrastructure but not the correctness model.

## 15. Sources

- vLLM: `vllm/config/cache.py`, `vllm/v1/core/kv_cache_utils.py`,
  `vllm/entrypoints/openai/chat_completion/protocol.py`,
  `vllm/entrypoints/serve/tokenize/api_router.py`.
- SGLang: `python/sglang/srt/mem_cache/radix_cache.py`,
  `python/sglang/srt/managers/schedule_policy.py`,
  `python/sglang/srt/managers/io_struct.py`.
- Pins: vLLM `df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3`; SGLang
  `49c9d75462ff8b7192c20f117bbd861d4dffd3ad`.
