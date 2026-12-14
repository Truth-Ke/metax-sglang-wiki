---
id: mechanism.moe.eplb
type: mechanism
domain: moe
family: eplb
title: Expert Load Balance
aliases: [EPLB, Expert Parallel Load Balancer, Expert Placement, 专家负载均衡, 冗余专家]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [queueing, network, synchronization]
scope: [rank-group, engine, cluster]
model_patterns: [moe]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Expert popularity is data-dependent and changes with the workload.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Expert Load Balance

## 1. Problem

Expert popularity is data-dependent and changes with the workload. With one
copy of every expert and a static placement, a rank that owns hot experts gets
a larger share of the all-to-all and runs a longer expert GEMM, so every other
EP rank waits at the next collective. The symptom is not low average GPU
utilization but a growing gap between the max and mean per-rank token count,
and TPOT that degrades as the request mix shifts. EPLB fixes this by measuring
load, replicating hot experts, and moving physical expert slots between ranks
without restarting the server.

## 2. First Principles

- Balancedness is `mean_rank_load / max_rank_load`. At 1.0 every rank does the same work; a hot expert can push it to 0.5 or below.
- With `E` logical experts and `R` redundant slots, the cluster owns `P = E + R` physical experts and each rank holds `P/ep_size` slots. The optimization is: assign `P` weighted items (logical experts, weight = token count) to `ep_size` bins of fixed size, minimizing the max bin weight. This is balanced packing plus replication.
- Hierarchical placement respects topology: balance inside a node group first, then across nodes, because intra-node NVLink is much faster than the inter-node fabric.
- Redundant slots cost memory: `(P-E) * 3*H*N*bpp` bytes per layer, plus loader work and a larger expert map. More replicas reduce skew but shrink KV cache.
- Routing to replicas: each logical expert with `c` physical replicas needs a policy to pick one per token. Static maps are cheap and deterministic; dynamic/LP maps need per-forward state and an all-reduce; `fake`/uniform modes exist for benchmarking.
- Rebalance cost: moving changed slots over P2P links costs `changed_slots * weight_bytes` per layer; a window of `W` steps and an interval of `N` steps trade measurement stability against staleness and disruption.

## 3. Mechanism

Continuously record physical expert load, convert it to logical load with the
current physical-to-logical map, all-reduce across EP ranks, run a packing
policy that (a) decides how many replicas each logical expert deserves and
(b) assigns all physical slots to ranks, then migrate the weights of slots
whose assignment changed and atomically publish the new maps. The invariant:
every logical expert stays reachable from every token throughout the swap,
including during an in-flight batch.

## 4. Algorithm / Dataflow

1. Each MoE layer records `expert_load_view[e_physical] += 1` per routed token (optionally only on selected steps).
2. At the rebalance boundary, scatter-add physical loads through `physical_to_logical_map` to obtain logical loads; all-reduce over EP.
3. Policy: replicate hot logical experts (`logical_replica_count`), then pack all physical slots into ranks (hierarchical if multi-node).
4. Derive `physical_to_logical_map` (new) and `logical_to_physical_map` (new).
5. Migrate weights: compute the set of slots that changed rank; P2P send/recv into a staging buffer, then copy into the expert weight tensors.
6. Publish the new maps to the router/dispatcher and reset the load window.

Synchronization: step 5 is the only wide-area phase; it must complete on every
rank before the maps flip, and the flip must not race an in-flight forward.
Async EPLB runs the policy in a side process/thread and commits layer by layer.

## 5. Data Structures / Tensor Layout

- vLLM `EplbLayerState` holds per-layer `expert_load_view [P]` (load is recorded for every physical expert, not only the local ones), `logical_to_physical_map [E, max_replicas]`, `logical_replica_count [E]`, `should_record_tensor`, and per-ubatch `num_unpadded_tokens_tensors` `vllm/distributed/eplb/eplb_state.py:1380-1412`.
- vLLM derives those maps from `physical_to_logical_map [num_layers, P]`, with `-1` for unused replica slots `vllm/distributed/eplb/eplb_state.py:1452-1470`.
- vLLM `EplbModelState` keeps a sliding `expert_load_window [W, L, P]` and a pass accumulator; the window is what `rearrange` consumes `vllm/distributed/eplb/eplb_state.py:113-254`.
- SGLang `ExpertLocationMetadata` holds `physical_to_logical_map [L, P]`, `logical_to_all_physical_map [L, E, X]`, `logical_to_all_physical_map_num_valid [L, E]`, and an optional `logical_to_rank_dispatch_physical_map [L, E]` `python/sglang/srt/eplb/expert_location.py:85-95`.
- SGLang computes the per-rank dispatch map once from the replica candidates, preferring a same-GPU replica and then a same-node replica, with a seeded fair fallback `python/sglang/srt/eplb/expert_location.py:744-799`.

## 6. Cost Model

- Memory: `P/E` replication factor; extra weight bytes `(P-E)*3*H*N*bpp` per layer, plus `[L, E, X]` map tensors.
- Rebalance: P2P bytes `changed_slots * 3*H*N*bpp` per layer; time is bandwidth-bound and competes with serving traffic.
- Runtime: recording adds one atomic/increment per route (or a fused counter kernel); the dispatch map lookup adds one gather over `topk_ids`.
- When it helps: skewed workloads where `max/mean > ~1.2`, EP size large enough that one hot rank gates the collective, and enough spare HBM for replicas.
- When it does not: uniform synthetic traffic, tiny EP, or memory-bound deployments where replicas evict KV cache and hurt more than skew helps.

## 7. When It Helps / When It Does Not

- Helps: production traffic with a stable-but-skewed domain mix (code, math, multilingual), long-running servers where the window cost amortizes, and prefill/decode pools with different hot sets (each needs its own placement).
- Helps: multi-node deployments where hierarchical packing avoids crossing the slow link for the hottest experts.
- Does not help: bursty traffic whose hot set changes faster than the rebalance interval; the migration cost and jitter exceed the gain.
- Does not help: models with very few experts (`E <= ep_size`) where every rank already holds one and replication cannot reduce the critical path.
- Dynamic dispatch can smooth sub-interval skew, but it costs a per-forward decision (and often a collective). With an A2A backend SGLang defaults `--ep-dispatch-algorithm` to `static` (a per-rank table); with no A2A backend it must use `dynamic`, because every rank sees the same tokens and the replica pick has to agree across ranks `python/sglang/srt/arg_groups/parallel_hook.py:889-918`.

## 8. vLLM Implementation

- `EplbState` owns model states, the load window, and the rebalance step; the `step()` method records, logs balancedness, and triggers `rearrange()` on the configured interval `vllm/distributed/eplb/eplb_state.py:357-500`, `vllm/distributed/eplb/eplb_state.py:697-850`.
- `rearrange()` scatter-adds physical load into logical load, all-reduces across the EP group, computes new maps with the policy, and calls `rearrange_expert_weights_inplace` `vllm/distributed/eplb/eplb_state.py:968-1163`.
- The default policy is the DeepSeek EPLB algorithm: `balanced_packing` packs weighted experts into equal-size bins and `replicate_experts` assigns replicas to minimize the maximum load `vllm/distributed/eplb/policy/default.py:20-140`.
- Weight migration is in-place: old and new physical indices are compared per layer, changed rows are exchanged through a preallocated buffer over the EP communicator, then copied into the expert tensors `vllm/distributed/eplb/rebalance_execute.py:699-808`.
- `EplbLayerState` is attached per MoE layer; the router calls `eplb_map_to_physical_and_record` to translate logical ids and increment the load counter in the same kernel `vllm/model_executor/layers/fused_moe/router/base_router.py:191-210`, `vllm/model_executor/layers/fused_moe/eplb_triton.py:9-47`.
- `EplbConfig` defaults: window 1000, step interval 3000, auto-computed `num_redundant_experts` rounded to an EP multiple, `use_async=True`, and a policy selector `vllm/config/parallel.py:172-217`.
- `--expert-placement-strategy linear|round_robin` controls the initial physical order; round-robin is only valid with DeepEP-LL/NIXL-style routing tables and falls back to linear otherwise, so the default `auto` one-sided backend uses linear `vllm/config/parallel.py:327-338`, `vllm/model_executor/layers/fused_moe/expert_map_manager.py:411-430`.
- EPLB state lives in `EplbLayerState`, shared by the router and the expert map manager. [d9b4990783](https://github.com/vllm-project/vllm/commit/d9b49907831f878d326ef8b0b854aa007f0ea510) `vllm/model_executor/layers/fused_moe/router/base_router.py:155-210`
- Async EPLB runs policy computation in a persistent CPU subprocess, so the packing algorithm does not block the engine step. [8ad82dae1d](https://github.com/vllm-project/vllm/commit/8ad82dae1db5418b6f96d882d64721d13d68d7a8) `vllm/distributed/eplb/async_worker.py:1-80`, `vllm/config/parallel.py:212-216`
- Rearrangement is gated on per-layer rank load imbalance, so a balanced layer does not pay migration cost just because the global interval elapsed. [f8b8d6982f](https://github.com/vllm-project/vllm/commit/f8b8d6982fa0b21299d3146790f6d10e28b216d1) `vllm/distributed/eplb/eplb_state.py:968-1060`
- Weight migration supports a symmetric-memory communicator (`communicator: symm_mem` needs all EP ranks in one NVLink/MNNVL domain), and MegaMoE keeps an EPLB replica mapping for DeepSeek V4-style deployments [b2f46e785f](https://github.com/vllm-project/vllm/commit/b2f46e785fe1584ecc654e5ef1bdc3fccc2c597a) `vllm/config/parallel.py:220-236`, `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:876-890`.

## 9. SGLang Implementation

- `EPLBManager` runs a generator that yields for `eplb_rebalance_num_iterations` forwards, then rebalances; layer updates can be chunked across forwards (`eplb_rebalance_layers_per_chunk`) `python/sglang/srt/eplb/eplb_manager.py:35-102`.
- `rebalance()` dumps the expert-distribution recorder, checks `eplb_min_rebalancing_utilization_threshold`, computes metadata, and updates layers chunk by chunk with a cohort barrier for elastic EP `python/sglang/srt/eplb/eplb_manager.py:102-202`.
- Algorithms: `deepseek`, `deepseek_hierarchical`, `deepseek_vec`, `elasticity_aware`, and their hierarchical variants; all return `(physical_to_logical_map, logical_to_physical_map, expert_count)` `python/sglang/srt/eplb/eplb_algorithms/__init__.py:8-70`, `python/sglang/srt/eplb/eplb_algorithms/deepseek.py:192-245`.
- The DeepSeek policy implements `balanced_packing`, `_greedy_packing`, and `replicate_experts`, then builds `log2phy` with a scatter `python/sglang/srt/eplb/eplb_algorithms/deepseek.py:8-190`.
- The greedy packing loop is vectorized over layers, turning a per-layer Python loop into batched NumPy/Torch work. [4237283907](https://github.com/sgl-project/sglang/commit/4237283907fbe5abc688f45c5975a1f08e1e57de) `python/sglang/srt/eplb/eplb_algorithms/deepseek.py:41-75`
- `ExpertLocationMetadata` builds the per-rank dispatch map by compacting the replica candidates and choosing a nearest expert with scatter-based first match; unresolved rows get a seeded fair choice `python/sglang/srt/eplb/expert_location.py:659-799`.
- The dispatch-map first-match is vectorized with scatters instead of a loop over replica slots, which matters because it runs per layer per rebalance. [9686923150](https://github.com/sgl-project/sglang/commit/96869231501ad19df4c7ef4e6755c1f2d84d2541) `python/sglang/srt/eplb/expert_location.py:744-871`
- `ExpertLocationUpdater` migrates weights over P2P ops: it groups moves by direction, stages received rows in temporary buffers, and copies them into the expert tensors per layer `python/sglang/srt/eplb/expert_location_updater.py:43-85`, `python/sglang/srt/eplb/expert_location_updater.py:232-294`.
- Loading all local replicas of an expert was fixed so a rank that owns two replicas fills both, not just the first. [e80120b4fb](https://github.com/sgl-project/sglang/commit/e80120b4fb8f448427247d797d607ad2cb1731e0) `python/sglang/srt/eplb/expert_location.py:435-472`
- Flags live in the exec namespace: `--enable-eplb`, `--eplb-algorithm`, `--eplb-rebalance-num-iterations`, `--eplb-rebalance-layers-per-chunk`, `--eplb-min-rebalancing-utilization-threshold`, `--ep-num-redundant-experts`, `--ep-dispatch-algorithm`, `--init-expert-location` `python/sglang/srt/arg_groups/fields/exec_.py:1073-1096`.

## 10. Comparison

- Both implement the DeepSeek EPLB packing algorithm; vLLM names it `balanced_packing` + `replicate_experts`, SGLang exposes `deepseek`, `deepseek_vec`, and `elasticity_aware` variants with hierarchical modes `vllm/distributed/eplb/policy/default.py:20-140`, `python/sglang/srt/eplb/eplb_algorithms/__init__.py:8-70`.
- vLLM stores the replica map on the router side (`EplbLayerState` in `BaseRouter`); SGLang stores a global `ExpertLocationMetadata` and derives a per-rank dispatch map that the dispatcher uses `vllm/model_executor/layers/fused_moe/router/base_router.py:191-210`, `python/sglang/srt/eplb/expert_location.py:85-95`.
- vLLM's rebalance interval defaults to 3000 steps with a 1000-step window and async policy by default; SGLang defaults to 1000 iterations, with chunked layer updates and a utilization gate of 1.0 (skip only if GPU utilization is above 1.0, so it normally rebalances) `vllm/config/parallel.py:172-216`, `python/sglang/srt/arg_groups/fields/exec_.py:1080-1090`.
- vLLM migrates weights through an EP communicator with a configurable backend (including symmetric memory); SGLang uses P2P ops inside `ExpertLocationUpdater` and supports elastic-EP cohort changes `vllm/distributed/eplb/rebalance_execute.py:699-780`, `python/sglang/srt/eplb/expert_location_updater.py:232-294`.
- Both record load inside the router path (`eplb_map_to_physical_and_record` vs `topk_ids_logical_to_physical_and_record`), so recording does not add a separate pass over tokens `vllm/model_executor/layers/fused_moe/router/base_router.py:191-210`, `python/sglang/srt/layers/moe/topk.py:2710-2730`.

## 11. Configuration / Compatibility

- vLLM: `--enable-eplb`, `--eplb-config` fields (`window_size`, `step_interval`, `num_redundant_experts`, `use_async`, `policy`), `--expert-placement-strategy`; elastic EP requires `enable_eplb=True` `vllm/config/parallel.py:325-338`, `vllm/config/parallel.py:1206-1219`.
- vLLM: `num_redundant_experts` is rounded up so `P` is divisible by `ep_size`; if EPLB is disabled a nonzero value is rejected `vllm/config/parallel.py:753-762`, `vllm/config/parallel.py:781-807`.
- SGLang: `--enable-eplb` auto-defaults `expert_distribution_recorder_mode` to `stat` and rejects the detailed `per_pass`/`per_token` modes; it also asserts `ep_size > 1` unless an elastic offset is present, and defaults `--ep-dispatch-algorithm` to `dynamic` when there is no A2A backend (rank-invariant pick) or `static` otherwise `python/sglang/srt/arg_groups/parallel_hook.py:872-928`.
- SGLang: `--eplb-algorithm` defaults to `auto`: DeepSeek packing, hierarchical when `num_nodes` divides `num_groups` (`num_groups % num_nodes == 0`), and `elasticity_aware` under elastic EP; `--eplb-rebalance-num-iterations` is 1000 and the utilization gate is 1.0 `python/sglang/srt/eplb/eplb_algorithms/__init__.py:78-87`, `python/sglang/srt/arg_groups/fields/exec_.py:1078-1090`, `python/sglang/srt/arg_groups/parallel_hook.py:588-599`.
- SGLang: `--ep-dispatch-algorithm static|dynamic|fake|lp` selects how a token picks among replicas; `fake` is a benchmark-only uniform pick, and `lp` runs an LPLB solver with an all-reduce and must be called by every EP rank `python/sglang/srt/eplb/expert_location_dispatch.py:101-142`.
- SGLang: elastic EP requires `eplb_algorithm` to be `auto` or `elasticity_aware(_hierarchical)` `python/sglang/srt/arg_groups/parallel_hook.py:588-599`.
- SGLang requires the expert-count recorder buffer to be at least the rebalance interval and asserts it at manager construction; vLLM instead uses the last `window_size` steps when `step_interval` is larger `python/sglang/srt/eplb/eplb_manager.py:60-68`, `vllm/config/parallel.py:175-185`.

## 12. Failure Modes / Diagnostics

- Balancedness stuck at 1.0 / no rebalance -> threshold, recorder, or EP size gating; check `eplb_min_rebalancing_utilization_threshold`, `expert_distribution_recorder_mode`, and `ep_size` `python/sglang/srt/arg_groups/parallel_hook.py:872-928`.
- Rebalance storm / TPOT sawtooth -> interval shorter than the weight-migration time; raise `eplb_rebalance_num_iterations` or chunk layers `python/sglang/srt/eplb/eplb_manager.py:127-202`.
- OOM after enabling EPLB -> redundant experts consumed KV cache; reduce `--ep-num-redundant-experts` or raise memory fraction `vllm/config/parallel.py:187-193`, `python/sglang/srt/arg_groups/fields/exec_.py:1093-1096`.
- Wrong expert after a swap -> stale logical-to-physical map on one rank; verify maps are published together and the migration barrier completed `vllm/distributed/eplb/rebalance_execute.py:699-780`.
- Migration hang -> one rank has no moves and skipped the collective; the elastic path adds a cohort vote for exactly this reason `python/sglang/srt/eplb/eplb_manager.py:168-193`.
- Load recorded against physical instead of logical ids -> balancedness looks wrong after a rebalance; check the `scatter_add` through `physical_to_logical_map` `vllm/distributed/eplb/eplb_state.py:990-1035`.

## 13. Performance Evidence

- No measured EPLB numbers with `gpu/dtype/shape` were produced for this page. The cited PRs are 提交口径 only: vectorized packing [4237283907](https://github.com/sgl-project/sglang/commit/4237283907fbe5abc688f45c5975a1f08e1e57de), async policy in a subprocess [8ad82dae1d](https://github.com/vllm-project/vllm/commit/8ad82dae1db5418b6f96d882d64721d13d68d7a8).
- Balancedness before/after EPLB on a production trace: 待验证.
- TPOT improvement from removing the hot-rank straggler: 待验证 (needs `gpu`, `EP`, model, `T`, trace).
- Migration pause / throughput dip during rebalance: 待验证.

## 14. Related Mechanisms

- requires: [Router and Expert Selection](router-expert-selection.md) — records logical load and consumes the physical map.
- requires: [Token Dispatch](token-dispatch.md) — replica-aware routing picks the physical expert that dispatch sends to.
- requires: [Expert Parallelism](../parallelism/expert-parallelism.md) — EP defines the bins and the weights each rank owns.
- conflicts_with: [Weight Residency and Offload](../weight-memory/weight-residency-offload.md) — replicas and offload both compete for HBM.
- measured_by: [Cache and State Metrics](../observability/cache-state-metrics.md) and [End-to-end Metrics](../observability/end-to-end-metrics.md).
- failure_mode: [Failure and Recovery](../reliability-capacity/failure-recovery.md) for elastic scale changes.

## 15. Sources

- vLLM pinned code: `vllm/distributed/eplb/`, `vllm/model_executor/layers/fused_moe/router/base_router.py`, `vllm/model_executor/layers/fused_moe/eplb_triton.py`, `vllm/model_executor/layers/fused_moe/expert_map_manager.py`, `vllm/config/parallel.py`.
- SGLang pinned code: `python/sglang/srt/eplb/`, `python/sglang/srt/arg_groups/fields/exec_.py`, `python/sglang/srt/arg_groups/parallel_hook.py`.
- Commit URLs are inline in sections 8 and 9.
