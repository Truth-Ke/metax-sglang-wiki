---
id: mechanism.kv-cache-state.hybrid-state
type: mechanism
domain: kv-cache-state
family: hybrid-state
title: Hybrid KV and Recurrent State
aliases: [Hybrid cache, multi-group KV, unified radix tree, mixed attention]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-capacity, cache-miss, synchronization]
scope: [engine, gpu]
model_patterns: [hybrid, linear, mla, gqa]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Modern models mix full attention, sliding-window attention and linear/recurrent layers (Mamba2, Gated DeltaNet, KDA).
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Hybrid KV and Recurrent State

## 1. Problem

Modern models mix full attention, sliding-window attention and linear/recurrent
layers (Mamba2, Gated DeltaNet, KDA). Each component has a different growth law
and valid reuse boundary: full KV at any block, SWA only inside its window,
recurrent state only at snapshot checkpoints. One block table either wastes
memory or reuses a state that does not correspond to the prefix, producing
wrong output after a hybrid hit or a cache that never hits.

## 2. First Principles

- A hybrid hit length is `min(valid boundary of every component)`; a shorter
  component invalidates the longer components' tail.
- Full KV is append-only and valid at any token; SWA KV only at
  `[len - window, len)`; recurrent state is a fixed-size summary valid only at
  the token where it was snapshotted.
- State snapshots cost `state_bytes` per checkpoint, so checkpoint spacing
  trades memory against re-prefill from the nearest earlier checkpoint.
- The allocator must size all component pools together: giving Mamba too many
  slots starves full KV and vice versa. The joint capacity is the optimization
  variable, not one pool's size.

## 3. Mechanism

Layers are partitioned into KV groups, one per manager policy and block size
(vLLM), or into tree components with independent value slots (SGLang). Matching
runs per component and then reconciles to the longest length valid for all.
Each component keeps its own pool, reference count and eviction rule, but the
request sees one logical prefix. For recurrent state, the tree stores a state
only at checkpoint boundaries and reports the branching checkpoint depth when
full KV extends beyond the latest state.

## 4. Algorithm / Dataflow

1. Build groups/components at startup (full, SWA, Mamba/linear, optional
   indexer/draft) and size pools jointly; reserve state slots with KV pages.
2. Match: each component finds its longest valid prefix; the coordinator
   iterates until no component reduces the candidate (vLLM), or each component
   validator approves the deepest common node (SGLang).
3. Reconcile: the hit length is reduced to the minimum; full KV beyond a
   recurrent boundary becomes a "branching" region that must be replayed or
   recomputed once the state is restored.
4. Allocate: per-group pages plus one state slot; copy-on-write a matched state
   into the request's private slot.
5. Insert/evict: each component inserts at its own granularity; eviction is
   per component, and a leaf may be tombstoned for one component while another
   still holds value.

## 5. Data Structures / Tensor Layout

- vLLM `KVCacheGroup`: layers sharing a manager policy and block size, with a
  `prefix_cacheable` property and a `host_resident` flag.
  `vllm/v1/kv_cache_interface.py:683-796`.
- vLLM `AttentionSpec` describes full/SWA pages (`num_kv_heads`, `head_size`,
  optional padding); `MambaSpec` packs `shapes`/`dtypes` into one page with
  `state_alignment` and `tokens_per_state = -1` (one state per block).
  `vllm/v1/kv_cache_interface.py:457-589`.
- vLLM `HybridKVCacheCoordinator` holds one manager per group and sorts full
  attention first because it is downward-closed.
  `vllm/v1/core/kv_cache_coordinator.py:560-690`.
- vLLM group managers: `FullAttentionManager` (879), `SlidingWindowManager`
  (1072), `MambaManager` (1852), `CrossAttentionManager` (2874) in
  `vllm/v1/core/single_type_kv_cache_manager.py`.
- SGLang `UnifiedRadixCache` holds a tree whose nodes carry a record per
  component; `ComponentData` stores `value`, `lock_ref`, `host_value`,
  `session_ref` and metadata. `python/sglang/srt/mem_cache/unified_cache/components/base.py:107-150`,
  `python/sglang/srt/mem_cache/unified_radix_cache.py:225-260`.
- SGLang components: `FullComponent` `.../components/full.py:47`, `SWAComponent`
  `.../components/swa.py:63`, `MambaComponent` `.../components/mamba.py:77`.
- Mamba checkpoint grid: `lcm(slot.checkpoint_interval, page_size)`; a
  branching checkpoint is the last grid multiple within the full-KV hit that is
  past the Mamba boundary. `python/sglang/srt/mem_cache/unified_cache/components/mamba.py:68-105`,
  `python/sglang/srt/mem_cache/unified_cache/components/mamba.py:200-228`.

## 6. Cost Model

- Memory: `full_kv + swa_kv(window) + state_slots * state_bytes`; state slots
  are per request, so concurrency is capped by `state_slots`, not by KV.
- Compute: a hit saves per-component prefill; a mismatch replays from the
  deepest checkpoint, cost `prefill(boundary - checkpoint)`.
- Synchronization: vLLM's fixed-point loop runs component matches serially;
  SGLang validates each node against all component predicates.
- Helps with long shared prefixes where full KV dominates and states are
  sparse; loses when branches are short and checkpoint memory rivals KV.

## 7. When It Helps / When It Does Not

Helps for Qwen3-Next-class hybrid stacks, Mamba2/SSM models, GDN/KDA linear
attention, and any model with SWA layers. It does not help when the recurrent
component's state is not snapshotted (no reuse), when the SWA window is shorter
than the hash granularity (the hit is always clipped), or when the state pool
is sized too small to admit the batch. DCP composes with the recurrent
component. vLLM's coordinator admits full-attention, Mamba, and replicated
draft groups under DCP (`vllm/v1/core/kv_cache_coordinator.py:614-622`);
Mamba state is replicated across DCP/PCP ranks and never sharded, so no CP
scaling applies (`vllm/v1/core/single_type_kv_cache_manager.py:1925-1927`),
and `decode_hold` adds a held state when the attention block times DCP
exceeds the Mamba block (`:1903-1911`). SGLang widens the Mamba checkpoint
page by the DCP size
(`python/sglang/srt/mem_cache/unified_cache/components/mamba.py:99-102`) and
aligns a DCP prefill cut to the Mamba kernel-chunk grid so checkpoint
donation survives (`python/sglang/srt/managers/schedule_policy.py:1046-1073`).
Separately, SGLang's `no_buffer` Mamba radix strategy requires page size 1;
that is a hybrid-state constraint, not a DCP capability.
`python/sglang/srt/arg_groups/mamba_hook.py:162`

## 8. vLLM Implementation

- The hybrid memory allocator introduced multiple KV cache groups with one
  manager per group.
  [f8a1a2d108](https://github.com/vllm-project/vllm/commit/f8a1a2d108d290791ae1245b2ee309f38fdd7619)
  `vllm/v1/core/kv_cache_coordinator.py:560-690`
- Sliding window added the null-block placeholder and window-aware block
  accounting in the manager.
  [3a5f0afcd2](https://github.com/vllm-project/vllm/commit/3a5f0afcd2e91264f9ac812badaa0ed3cd0a623e)
  `vllm/v1/core/single_type_kv_cache_manager.py:1072-1240`
- Mamba2 support introduced `MambaSpec`, the state block and the Mamba manager.
  [a89209b78d](https://github.com/vllm-project/vllm/commit/a89209b78de0aa3d47a684a34861336d3ba7c0fe)
  `vllm/v1/core/single_type_kv_cache_manager.py:1852-1900`
- Hybrid Mamba prefix boundaries were made consistent with the attention
  groups' block grid.
  [d8fa463e2b](https://github.com/vllm-project/vllm/commit/d8fa463e2ba751759a3534dd3ce11af92f1eed83)
  `vllm/v1/core/kv_cache_coordinator.py:642-690`
- Decode states are retained at common cache-block boundaries (the LCM of all
  groups' block sizes), so a follow-up turn resumes at a boundary every
  component can use.
  [8e7295ed44](https://github.com/vllm-project/vllm/commit/8e7295ed44dff65818bec6402bf88ace78dafedb)
  `vllm/v1/core/single_type_kv_cache_manager.py:1893-1911`, `:2150-2200`
- Decode-crossed Mamba boundary states are retained under sparse retention, so
  a preempted or multi-turn request does not lose its resume point.
  [52767604d0](https://github.com/vllm-project/vllm/commit/52767604d08f5d3a2a3367b46b74e419492cbe90)
  `vllm/v1/core/single_type_kv_cache_manager.py:2604-2700`
- The coordinator's fixed-point loop: each manager either accepts or reduces
  the candidate length; full attention is queried once because it is
  downward-closed. `vllm/v1/core/kv_cache_coordinator.py:690-790`.
- Group hit lookup only includes cacheable groups; scratch groups (circular
  buffers, indexer tails) return an empty list.
  `vllm/v1/core/kv_cache_coordinator.py:651-690`.

## 9. SGLang Implementation

- HiCache introduced hierarchical caching; SGLang's current hybrid cache is one
  unified tree whose nodes hold per-component values.
  [6c7a152c5a](https://github.com/sgl-project/sglang/commit/6c7a152c5aa1ec87b5a402014fce0234ddb0efce),
  [a8a4d86be9](https://github.com/sgl-project/sglang/commit/a8a4d86be9f483fabd097350b06b6ae6e6905874)
  `python/sglang/srt/mem_cache/unified_radix_cache.py:225-260`
- `wants_overlap`/`wants_paging` (plus Intel XPU's default paging) select the
  Mamba radix-cache strategy: `extra_buffer` when overlap, `page_size > 1`, or
  XPU paging, otherwise `no_buffer` with overlap disabled.
  `python/sglang/srt/arg_groups/overrides.py:498-506`.
- `MambaComponent.create_match_validator` accepts a node whose state is on
  device or host; `finalize_match_result_in_tree_core` computes the branching
  checkpoint depth. With the default checkpoint level 2, checkpoints are kept
  only at fork points and request ends (SWA hybrids still checkpoint every
  chunk); level 3 checkpoints every prefill chunk and decode tracking
  boundary (`--hybrid-cache-checkpoints-level`).
  [a14fd4e5b4](https://github.com/sgl-project/sglang/commit/a14fd4e5b4f90e62aea525e3ead94b8a818e8941)
  `python/sglang/srt/mem_cache/unified_cache/components/mamba.py:184-228`,
  `python/sglang/srt/arg_groups/fields/exec_.py:615-626`
- A matched state is copied on write into the request's own slot; the source
  index is recorded so the copy can run on the forward stream (a stale source
  is cleared when an unadmitted request is matched again).
  [cabb43afd5](https://github.com/sgl-project/sglang/commit/cabb43afd5ecc9de2c95458397eea68f34fa61a9)
  `python/sglang/srt/mem_cache/unified_cache/components/mamba.py:229-266`.
- `SWAComponent` clips a node's value to the window and publishes only the
  in-window range; outside-window slots are freed when the request advances.
  `python/sglang/srt/mem_cache/unified_cache/components/swa.py:312-445`,
  `python/sglang/srt/mem_cache/unified_cache/components/swa.py:1037-1060`.
- Full and SWA KV can be evicted in one shared LRU order (`joint_lru`) when
  unified memory is enabled.
  [a65c9c5969](https://github.com/sgl-project/sglang/commit/a65c9c5969055788fce6b99ba78e3eb133e7e6d0)
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py:535-571`,
  `python/sglang/srt/mem_cache/rust_tree_core/adapter.py:640-641`
- The Rust tree core implements the joint Full/SWA eviction walk and KV
  sharding.
  [1dd0dcce38](https://github.com/sgl-project/sglang/commit/1dd0dcce38ee01c6828c16700e7a4790bf438a9d),
  [71b149cb30](https://github.com/sgl-project/sglang/commit/71b149cb3009536e0e0c1e28642475d353a8808b)
  `python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py:535-571`,
  `rust/sglang-radix-tree/src/unified_tree_core.rs:181-210`
- Hybrid sizing knobs: `--max-mamba-cache-size`,
  `--mamba-full-memory-ratio`; see `python/sglang/srt/arg_groups/fields/schedule.py:253-272`.

## 10. Comparison

vLLM models a hybrid as KV groups, each with its own manager, and reconciles by a
fixed-point intersection of per-group hit lengths; there is no tree. SGLang
keeps one tree with one value slot per component per node, so a hit is the
deepest node accepted by every validator. vLLM's Mamba state lives in its own
block table with null interior blocks; SGLang's is a per-request slot and the
tree stores only checkpoints. DCP composes with the recurrent component: vLLM
replicates Mamba state across DCP/PCP ranks and never shards it
(`vllm/v1/core/single_type_kv_cache_manager.py:1925-1927`), and SGLang widens
the Mamba checkpoint page by the DCP size
(`python/sglang/srt/mem_cache/unified_cache/components/mamba.py:99-102`).
SGLang's no-buffer Mamba mode requires page size 1
(`python/sglang/srt/arg_groups/mamba_hook.py:162`).

## 11. Configuration / Compatibility

- vLLM: `--mamba-block-size`, `--mamba-cache-dtype`,
  `--prefix-cache-retention-interval` (0 = only semantic checkpoints, None =
  dense), `--enable-mamba-shared-prefix-checkpoint`; `vllm/config/cache.py:289-322`.
- SGLang: `--max-mamba-cache-size`, `--mamba-full-memory-ratio`,
  `--mamba-radix-cache-strategy` (`auto|no_buffer|extra_buffer|extra_buffer_lazy`),
  `--mamba-track-interval`, `--enable-unified-memory`,
  `--enable-page-major-kv-layout`; `python/sglang/srt/arg_groups/fields/exec_.py:615-670`,
  `python/sglang/srt/arg_groups/fields/schedule.py:253-272`.
- SGLang's hybrid cache is the unified tree; pure-SWA models use
  `PureSWARadixCache`, and there is no separate Mamba tree
  ([a8a4d86be9](https://github.com/sgl-project/sglang/commit/a8a4d86be9f483fabd097350b06b6ae6e6905874)).

## 12. Failure Modes / Diagnostics

- Wrong output after a hybrid hit -> a component boundary was ignored; log each
  component hit length, the reconciled minimum and `branching_seqlen`.
- Mamba state at the wrong position -> grid is not the LCM of page and interval.
- SWA hit reuses out-of-window KV -> the component value was not clipped;
  check `SWAComponent._clip_to_window`.

## 13. Performance Evidence

No measured number is recorded. Boundary-retention commits describe correctness,
not throughput, so any gain is 待验证; `joint_lru`/unified-memory 提交口径 is
reduced fragmentation, with no published gpu/dtype/shape/metric/value.

## 14. Related Mechanisms

- uses: `mechanism.kv-cache-state.recurrent` (state allocation),
  `mechanism.kv-cache-state.prefix-cache` (tree), `mechanism.kv-cache-state.layout`.
- extends: `mechanism.kv-cache-state.lifecycle` with per-component ownership.
- failure_mode: invalid component boundary; see
  `mechanism.kv-cache-state.eviction`.
- measured_by: `mechanism.observability.cache-state`.

## 15. Sources

- Pinned code: `vllm/v1/core/kv_cache_coordinator.py`,
  `vllm/v1/core/single_type_kv_cache_manager.py`,
  `vllm/v1/kv_cache_interface.py`;
  `python/sglang/srt/mem_cache/unified_radix_cache.py`,
  `python/sglang/srt/mem_cache/unified_cache/components/`,
  `python/sglang/srt/mem_cache/evict_policy.py`.
- Tests: `tests/v1/core/test_single_type_kv_cache_manager.py`,
  `tests/v1/attention/test_mamba_align_block_table.py` (vLLM);
  `test/registered/mem_cache/test_int8_checkpoint_store.py` (SGLang).
- Docs: vLLM `docs/design/prefix_caching.md`; SGLang
  `docs/docs/advanced_features/hicache_design.mdx`.
