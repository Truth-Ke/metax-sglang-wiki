---
id: mechanism.kv-cache-state.prefix-cache
type: mechanism
domain: kv-cache-state
family: prefix-cache
title: Prefix Cache and Radix Tree
aliases: [Prefix caching, RadixAttention, block hash cache, APC]
frameworks: [vllm, sglang]
phases: [prefill, cross-phase]
bottlenecks: [compute, hbm-capacity, cpu, cache-miss]
scope: [engine, gpu]
model_patterns: [dense, gqa, mla, multimodal, moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Repeated prompts recompute the same KV.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Prefix Cache and Radix Tree

## 1. Problem

Repeated prompts recompute the same KV. A shared system prompt, a multi-turn
conversation, a RAG document used by many requests, or an agent that branches
at the last message all pay prefill FLOPs and HBM writes for tokens whose KV
already exists. The operator sees TTFT dominated by prompt length even when the
prefix is identical, and GPU utilization concentrated in prefill. The mechanism
is an exact-prefix cache: identify a token prefix, find KV computed for it, and
skip those positions.

## 2. First Principles

- A prefix hit is valid only if the token sequence is identical up to the hit
  boundary and the model state that produced the KV is identical (same weights,
  adapter, multimodal input, tenant salt).
- Saved work per hit token is the attention and MLP prefill for that token,
  proportional to `2 * P * params` FLOPs in the dense case; saved HBM writes
  are `bytes_per_token` per layer.
- Cache identity must be exact, not semantic. A hash collision reuses wrong KV;
  a missing namespace reuses another tenant's KV. Both are correctness bugs,
  not performance bugs.
- Chained hashing costs `O(tokens)` once per request, and each lookup costs
  `O(hit_blocks)` table probes. Cache memory competes with active KV, so hit
  rate trades against concurrency.

## 3. Mechanism

The cache is a map from a prefix fingerprint to KV pages, organized so the
longest matching prefix can be found and so unused entries can be evicted by
recency. Every full block (or radix node) carries a fingerprint that chains the
parent fingerprint, its own tokens and any extra identity keys. A request
walks the chain from the root; the deepest node that exists is the hit. Pages
in the hit are referenced so eviction cannot reclaim them, and pages computed
beyond the hit are inserted when they become full.

## 4. Algorithm / Dataflow

1. Tokenize; compute fingerprints at block/radix-node granularity, chained
   from the root.
2. Lookup from the root, comparing keys; a partial match splits the stored
   node at the boundary.
3. Reference the matched nodes/pages; the last token is excluded because its
   logits are needed.
4. Prefill only the remaining tokens; as blocks/nodes fill, insert them with
   their fingerprint and value (physical page IDs).
5. On finish, release the request's reference; the cache keeps its own.
6. Eviction removes least valuable leaves first; removing a leaf makes its
   parent a leaf, which becomes the next candidate.

## 5. Data Structures / Tensor Layout

- vLLM fingerprint: `BlockHash` is the hash of
  `(parent_hash, block_token_ids, extra_keys)`. Extra keys cover multimodal
  `("mm", identifier, offset)`, `("lora", name, path)`, `("cache_salt", salt)`
  and a per-block prompt-embedding digest.
  `vllm/v1/core/kv_cache_utils.py:562-779`.
- vLLM map: `BlockHashToBlockMap` maps `BlockHashWithGroupId -> block id` and
  keeps duplicate ids for the same key in a side dict, so a hash collision
  cannot silently alias two blocks. `vllm/v1/core/block_pool.py:38-105`.
- vLLM block metadata: `block_hash` plus `block_hash_num_tokens`, which lets a
  partial (promoted) entry name a shorter prefix than a full block.
  `vllm/v1/core/kv_cache_utils.py:160-201`.
- vLLM lookup returns per-group block lists; a hit must be valid for every
  group. `vllm/v1/core/kv_cache_manager.py:315-378`,
  `vllm/v1/core/kv_cache_coordinator.py:495-559`.
- SGLang `RadixKey` carries `token_ids`, `extra_key` (LoRA/adapter namespace),
  `cache_salt` (engine namespace) and a bigram view used by EAGLE.
  `python/sglang/srt/mem_cache/radix_cache.py:61-285`.
- SGLang's default tree is `UnifiedRadixCache` over a pluggable `TreeCore`; a
  `UnifiedTreeNode` stores `key`, `children`, `parent`, per-component
  `ComponentData` (`value` physical slot IDs, `lock_ref`, `host_value`,
  `session_ref`), `hit_count`, priority and timestamps. The tree is a
  compressed trie with edge splitting.
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py:118-180`,
  `python/sglang/srt/mem_cache/unified_cache/components/base.py:102-110`.
- `RadixCache`'s `TreeNode` (same fields without component records) remains the
  base for pure-SWA and FlexKV caches.
  `python/sglang/srt/mem_cache/radix_cache.py:287-316`,
  `python/sglang/srt/mem_cache/pure_swa_radix_cache.py:14`.
- SGLang keys are page-aligned before matching and insertion when
  `page_size > 1`, so a hit always ends on a page boundary.
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py:1010-1015`,
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py:1308-1311`.

## 6. Cost Model

- Lookup: `O(hit_pages)` hash probes plus one key comparison per node; the
  Python TreeCore uses galloping + binary search inside a node, so a long
  shared prefix costs `O(log n)` comparisons, and the default Rust core runs
  the same walk outside Python.
- Memory: one map entry per cached page plus per-block metadata (vLLM: ~tens
  of bytes per block); SGLang: one tree node per edge, so `page_size = 1`
  creates the most nodes.
- Benefit: per hit token, saved prefill FLOPs and KV writes; the break-even is
  `hash_cost < saved_prefill`.
- Risk: cache pollution. Cached pages occupy capacity an active request could
  use, so a low-hit workload loses more than it gains; this is why admission
  and eviction policies exist.

## 7. When It Helps / When It Does Not

Helps with shared system prompts, multi-turn sessions, a fixed RAG document,
agent branches, and replay suites. It does not help when prompts are unique,
when the hit is shorter than the hash granularity, when the model or adapter
changes, or when serving is decode-bound. Multimodal inputs must hash the
encoder identity; LoRA must hash the adapter path; cross-tenant serving needs
a cache salt or per-tenant caches.

## 8. vLLM Implementation

- v1 prefix caching introduced the hash chain, the refcounted cached block and
  the free queue that also orders eviction.
  [201fc07730](https://github.com/vllm-project/vllm/commit/201fc07730ec96dd88b758064f148a424f4b251b)
  `vllm/v1/core/kv_cache_utils.py:747-779`
- SHA256 was added as a selectable prefix hash; CBOR variants make the digest
  reproducible across processes and languages.
  [27df5199d9](https://github.com/vllm-project/vllm/commit/27df5199d99627e1eb101071c2155f888181bd64)
  `vllm/config/cache.py:266-288`
- A request owns its hash chain in `Request.block_hashes`; the pool stores only
  block metadata. [c280066f9d](https://github.com/vllm-project/vllm/commit/c280066f9dad0288a768a6234bea08171c4b88b9)
  `vllm/v1/core/kv_cache_utils.py:1013-1100`
- SHA-256 is the default hash and the digest is raw bytes, cutting GC and
  comparison cost.
  [82dfb12e52](https://github.com/vllm-project/vllm/commit/82dfb12e52ded608da2a458b2da5f48ba1acecdf)
  `vllm/v1/core/kv_cache_utils.py:45-100`
- EAGLE lookahead hashes make the drafter's KV at a block's last position part
  of the key: the hash covers the lookahead tokens and is emitted only once
  they exist. Drafters declare this through `draft_kv_depends_on_lookahead`:
  EAGLE/EAGLE-3 set it, MTP inherits it (`MTPSpeculatorConfig` subclasses
  `EagleSpeculatorConfig`), and MultiModuleMTP uses a K-token lookahead;
  Gemma4MTP, DFlash, DSpark and the retrieval drafters keep 0.
  [2fb320d830](https://github.com/vllm-project/vllm/commit/2fb320d8304381e224dd27fbf8c13c30b4e1020f),
  [7fb48d1567](https://github.com/vllm-project/vllm/commit/7fb48d1567305bb0b91cfbc4cdaf58776c03d778)
  `vllm/v1/core/kv_cache_utils.py:1013-1050`,
  `vllm/v1/worker/gpu/spec_decode/eagle/config.py:38,42`,
  `vllm/v1/worker/gpu/spec_decode/mtp/config.py:18`,
  `vllm/v1/worker/gpu/spec_decode/multi_module_mtp/config.py:16-20`,
  `tests/test_config.py:5317-5341`,
  `vllm/v1/worker/gpu/spec_decode/speculator_config.py:156-164`.
- Multimodal hits are not allowed to split one multimodal item: the scheduler
  clamps the boundary to the item edge.
  [65a904538d](https://github.com/vllm-project/vllm/commit/65a904538d294d9fafc044b164104b2f5f9a9391)
  `vllm/v1/core/kv_cache_utils.py:562-629`
- Hybrid Mamba boundaries were made consistent across groups, so a hit cannot
  end at a token where one component has no valid state.
  [d8fa463e2b](https://github.com/vllm-project/vllm/commit/d8fa463e2ba751759a3534dd3ce11af92f1eed83)
  `vllm/v1/core/kv_cache_coordinator.py:560-690`
- Insertion caches only full blocks, emits KV events with parent hash and extra
  keys, and skips null/masked blocks; a partial block can later be promoted to
  full. `vllm/v1/core/block_pool.py:203-330`.
- Lookup probes hashes right-to-left and stops at the first match; the unitary
  coordinator returns the longest hit. `vllm/v1/core/kv_cache_coordinator.py:539-559`.
- `--prefix-match-unit` can be finer than the physical block, allowing partial
  block hits; see `vllm/config/cache.py:204-213`.

## 9. SGLang Implementation

- The initial release defined `RadixCache`, `TreeNode` and the compressed trie
  with edge splitting (the RadixAttention core); the default tree is
  `UnifiedRadixCache`, while `RadixCache` remains the base for pure-SWA and
  FlexKV caches. [22085081bb](https://github.com/sgl-project/sglang/commit/22085081bb247cc57fe971c3d72eb66f053d77b6)
  `python/sglang/srt/mem_cache/radix_cache.py:287-460`,
  `python/sglang/srt/mem_cache/registry.py:86-142`.
- Extra-key support made LoRA/adapter identity part of the matching namespace,
  so identical tokens under different adapters never share a node.
  [12d6cf18f0](https://github.com/sgl-project/sglang/commit/12d6cf18f027437568f0fd27ec02abd0d3ea1793)
  `python/sglang/srt/mem_cache/radix_cache.py:61-110`
- Session radix cache keeps per-session references on `UnifiedRadixCache`, so
  eviction consumes unreferenced entries first and closing a session only
  dereferences its KV. It requires the unified tree; other caches are rejected
  at startup.
  [e67b228d4c](https://github.com/sgl-project/sglang/commit/e67b228d4c03fb92014fba6bd7d20b6392ae2db4)
  `python/sglang/srt/mem_cache/unified_cache/session_ref_tracker.py:31-105`,
  `python/sglang/srt/mem_cache/unified_radix_cache.py:354-358`.
- `UnifiedRadixCache` selects its `TreeCore` backend from
  `SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND` (default `rust`, with a Python
  fallback for session caching, multiple window slots, custom components and
  unsupported platforms); the Rust core implements the same matching and
  insertion contract and keeps hot-tree work out of Python.
  [77091cea68](https://github.com/sgl-project/sglang/commit/77091cea68d0701d6cc71edfb45f2815c4f8d791)
  `python/sglang/srt/mem_cache/unified_cache/tree_core_registry.py:69-134`,
  `python/sglang/srt/environ.py:875`.
- Cache-salt support made the engine namespace visible in KV events and opaque
  block IDs, so external consumers can address entries without leaking tokens.
  [385903b0ac](https://github.com/sgl-project/sglang/commit/385903b0acd69455cb688b5cb5e3afcc0fd91598)
  `python/sglang/srt/mem_cache/radix_cache.py:73-100`
- `UnifiedRadixCache.match_prefix` delegates the split-on-hit walk to its
  TreeCore and then runs the component finalizers; `insert` delegates to the
  TreeCore's resumable insert. Both page-align the key first.
  `python/sglang/srt/mem_cache/unified_radix_cache.py:728-830`.
- `UnifiedRadixCache.evict`/`evict_for_alloc` drive the TreeCore's leaf walk,
  freeing values through the allocator and re-offering a parent that becomes a
  leaf; `inc_lock_ref`/`dec_lock_ref` move a path between protected and
  evictable.
  `python/sglang/srt/mem_cache/unified_radix_cache.py:830-880`,
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core_interface.py:345-492`.
- EAGLE uses a bigram view of the same token buffer; the view is O(1) and
  shares the boundary token. `python/sglang/srt/mem_cache/radix_cache.py:190-262`.

## 10. Comparison

vLLM hashes at fixed block boundaries into a flat hash -> block map; the chain
is implicit in the hash, so lookup is a sequence of probes and there is no
tree. SGLang builds a compressed trie over arbitrary-length token runs;
matching can stop mid-edge and split it, cheaper for very long shared prefixes
but costing node objects. vLLM's key carries a per-block extra-key tuple and a
group ID; SGLang's child key carries `extra_key` and `cache_salt`. vLLM can hash
finer than the block (`prefix_match_unit`); SGLang aligns to its page size.

## 11. Configuration / Compatibility

- vLLM: `--enable-prefix-caching` (default on),
  `--prefix-caching-hash-algo` (`sha256`, `sha256_cbor`, `xxhash`,
  `xxhash_cbor`), `--prefix-match-unit`, `--prefix-cache-retention-interval`;
  `vllm/config/cache.py:266-296`.
- SGLang: `--disable-radix-cache`, `--page-size`
  (`python/sglang/srt/arg_groups/fields/schedule.py:180-190`),
  `--enable-session-radix-cache` (requires `UnifiedRadixCache`),
  `--radix-eviction-policy`; `python/sglang/srt/arg_groups/fields/memory.py:25-108`.
- Multi-tenant: set a cache salt (vLLM request field, SGLang `cache_salt`) or
  isolate engines; without it, identical prompts share KV across tenants.
- Multimodal: the encoder identity must be in the key; both engines hash the
  multimodal feature, not only placeholder token IDs.

## 12. Failure Modes / Diagnostics

- Wrong output after a model or adapter update -> stale cache; call
  `reset_prefix_cache` / restart with a new salt.
- Hit rate near zero despite repeated prompts -> hash granularity or extra-key
  mismatch (LoRA path, salt, multimodal offset); log the per-block extra keys.
- Hash collision suspicion -> use a cryptographic algorithm; the block map
  keeps duplicates but a colliding key can still return the first block.
- SGLang tree grows without bound -> `page_size = 1` with many unique prompts.
- Prefix hit ends inside a multimodal item -> boundary clamp; see
  [65a904538d](https://github.com/vllm-project/vllm/commit/65a904538d294d9fafc044b164104b2f5f9a9391).

## 13. Performance Evidence

No measured number is recorded. The lookahead-hash and Rust-tree changes publish
no gpu/dtype/shape/metric/value, so their throughput effect is 待验证; the
提交口径 is CPU-cost reduction only.

## 14. Related Mechanisms

- uses: `mechanism.kv-cache-state.paged-kv` (pages are the cache unit),
  `mechanism.kv-cache-state.lifecycle` (insert and release).
- extended by: `mechanism.kv-cache-state.eviction` (which entry to drop),
  `mechanism.kv-cache-state.hybrid-state` (per-component validity),
  `mechanism.kv-cache-state.offload` (host/storage tiers).
- implemented by: `mechanism.routing-control-plane.cache-aware` (replica
  selection by prefix).

## 15. Sources

- Pinned code: `vllm/v1/core/kv_cache_utils.py`,
  `vllm/v1/core/block_pool.py`, `vllm/v1/core/kv_cache_coordinator.py`;
  `python/sglang/srt/mem_cache/unified_radix_cache.py`,
  `python/sglang/srt/mem_cache/unified_cache/`,
  `python/sglang/srt/mem_cache/rust_tree_core/`,
  `python/sglang/srt/mem_cache/radix_cache.py`,
  `python/sglang/srt/mem_cache/evict_policy.py`.
- Tests/docs: `tests/v1/core/test_kv_cache_utils.py`, vLLM
  `docs/design/prefix_caching.md`; SGLang `test/registered/mem_cache/`,
  `docs/docs/advanced_features/session_radix_cache.mdx`.
