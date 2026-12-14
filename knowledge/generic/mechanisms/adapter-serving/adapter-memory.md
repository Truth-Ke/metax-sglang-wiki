---
id: mechanism.adapter-serving.memory
type: mechanism
domain: adapter-serving
family: adapter-memory
title: Adapter Memory
aliases: [LoRA residency, adapter cache, LoRA eviction]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [hbm-capacity, hbm-bandwidth, cpu]
scope: [gpu, rank-group, engine]
model_patterns: [dense, moe]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A multi-tenant endpoint serves one base model with dozens of LoRA adapters.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Adapter Memory

## 1. Problem

A multi-tenant endpoint serves one base model with dozens of LoRA adapters.
Keeping every adapter on the GPU wastes KV capacity; loading one per request
adds a host-to-device copy and a synchronize on the critical path; evicting the
wrong adapter turns the next request into a miss. The operator sees KV cache
shrink as `max_loras` grows, TTFT spikes when an adapter is first used, and
throughput oscillate as adapters thrash. Adapter memory management decides
which adapters are resident, where, and when they move.

## 2. First Principles

Resident adapter memory is `sum_r (rank_r * (d_in + d_out) * bytes)` per active
slot; with a deployment-wide max rank the slot is sized to the maximum, not the
average, so a single high-rank adapter raises every slot. The CPU registry is
bounded by `max_cpu_loras`, the GPU active set by `max_loras` (vLLM) or
`max_loras_per_batch` (SGLang). A load costs `bytes / PCIe_bandwidth` plus a
synchronization; an eviction costs the next request a reload. The cache
objective is to maximize hit rate under a fixed slot count, which is LRU when
request popularity is stationary and recency is predictive.

## 3. Mechanism

Keep a CPU-side registry of adapter weights keyed by adapter id, and a fixed
array of GPU slots. Activating an adapter copies its A/B factors into one slot's
preallocated stacked buffers; deactivating frees the slot. On a miss with no
free slot, evict the least-recently-used active adapter, and when the CPU
registry exceeds its cap, evict the least-recently-used registered adapter.
Pinning exempts an adapter from eviction. Overlap loading hides the copy behind
compute by issuing it on a side stream and attaching an event.

## 4. Algorithm / Dataflow

1. Resolve the request's adapter id; base requests map to a sentinel (`-1` or `None`) and consume no slot.
2. Look up the GPU active map; a hit touches the LRU entry and proceeds.
3. On a miss: if a free slot exists use it; else evict the LRU active adapter (never a pinned one).
4. Load weights from the CPU registry into the slot's A/B buffers; if the CPU
   registry lacks the adapter, load from disk/remote first and possibly evict a registered adapter.
5. Copy may be synchronous or on an overlap stream with an event; the forward waits on the event.
6. Unload waits for in-flight forwards that reference the slot before zeroing it.

Step 3 is the eviction decision; step 5 is the only optional asynchrony.

## 5. Data Structures / Tensor Layout

- vLLM GPU slots: `lora_index_to_id: list[int | None]` of length `max_loras`,
  plus per-module stacked buffers `[max_loras, 1, lora_a_out, in]` and `[max_loras, 1, lora_b_out, max_rank]`.
  `vllm/lora/model_manager.py:65-73,114-121` `vllm/lora/layers/base_linear.py:136-157`
- vLLM registry: `AdapterLRUCache[LoRAModel]` capacity `max_cpu_loras`;
  active: `AdapterLRUCache[None]` capacity `max_loras`. `vllm/lora/model_manager.py:65-73,342-353`
- SGLang pool: `A_buffer`/`B_buffer: Dict[str, List[Optional[Tensor]]]`,
  `uid_to_buffer_id`, `buffer_id_to_uid` of length `max_loras_per_batch`. 3D dense `[num_loras, rank, hidden]`, 4D MoE
  `[num_loras, num_experts, rank, hidden]`. `python/sglang/srt/lora/mem_pool.py:208-234`
- SGLang CPU registry: `configs`, `loras` (CPU adapters), `lora_refs`,
  `num_pinned_loras`. `python/sglang/srt/lora/lora_manager.py:743-762`

## 6. Cost Model

- Memory: `active_slots * max_rank * (d_in+d_out) * dtype_bytes`, plus CPU
  registry `registered * rank * (d_in+d_out) * bytes`.
- Load: host-to-device `bytes / BW_pcie` (tens of microseconds to milliseconds
  per adapter); overlap hides it only if compute precedes the first use.
- Eviction: a miss costs a reload plus a possible forward stall.
- When it helps: many adapters with skewed popularity and a slot count smaller than the working set.
- When it does not: one adapter per deployment (pin it), or adapters so small that the registry fits entirely on GPU.

## 7. When It Helps / When It Does Not

- Helps with a long-tail adapter distribution: a small active set serves most
  traffic while the CPU registry holds the tail.
- Does not help when every request uses a different adapter (thrashing), or
  when slot buffers sized to `max_rank` waste more than the cache saves.
- Rank heterogeneity raises the cost: one rank-256 adapter forces rank-256 buffers for all slots.

## 8. vLLM Implementation

- Two LRU caches, not one pool: `_registered_adapters` bounded by
  `max_cpu_loras`, `_active_adapters` bounded by `max_loras`; eviction calls a
  deactivate callback. `vllm/lora/model_manager.py:65-73,342-353`
- A base request maps to `-1` in `token_lora_indices` and consumes no slot.
  `vllm/lora/punica_wrapper/utils.py:100-111`
- `activate_adapter` finds a free slot, calls `set_lora` for every wrapped
  module, resets modules without weights, and records the slot; no free slot
  raises `ValueError("No free lora slots")`. `vllm/lora/model_manager.py:355-412`
- Slot buffers are allocated once per module at `max_loras`; activation copies
  into the slot and zeroes the remainder, so a smaller-rank adapter cannot inherit a previous rank tail.
  `vllm/lora/layers/base_linear.py:136-191`
- `LRUCacheLoRAModelManager` evicts the oldest active adapter at capacity
  before activating, and `remove_oldest_adapter` evicts the oldest registered adapter; pinning pins both caches.
  `vllm/lora/model_manager.py:1498-1554`
- Weights load on CPU and are pinned before GPU activation; `WorkerLoRAManager`
  loads first and can transiently exceed `max_cpu_loras` before evicting.
  `vllm/lora/worker_manager.py:106-206,321-357` `vllm/lora/lora_model.py:192-240`
- Rank heterogeneity is per module via PEFT `rank_pattern`/`alpha_pattern`,
  bounded by deployment `max_lora_rank`; `validate_legal` rejects an adapter
  whose max rank exceeds it. `max_expert_lora_rank` caps MoE expert slots.
  `vllm/lora/peft_helper.py:47-49,124-160,195-208` `vllm/config/lora.py:35-40`
- A failed GPU `pin_adapter` no longer leaks the CPU pin, so pin accounting is reliable across retries.
  [be920925db](https://github.com/vllm-project/vllm/commit/be920925dbc4f1c7583f5bf653c6c7a4e601d67b)
  `vllm/lora/model_manager.py`

## 9. SGLang Implementation

- `LoRAMemoryPool` keeps one A/B buffer per target module plus per-slot id maps;
  base `None` is a real resident uid, not an unused slot. `python/sglang/srt/lora/mem_pool.py:208-234`
- `prepare_lora_batch` sorts uids deterministically so TP ranks assign identical
  slots [02236fa38c](https://github.com/sgl-project/sglang/commit/02236fa38cb065660a0b4156aab283a3807a5290),
  marks in-batch adapters used and prefers empty slots
  [28f80b1244](https://github.com/sgl-project/sglang/commit/28f80b12440df9d04fa9701942ac7900ed50b58a),
  and on a full pool builds candidates excluding the batch and pinned adapters,
  preferring to evict a real adapter over `None`
  [9b9d21312a](https://github.com/sgl-project/sglang/commit/9b9d21312adc39c6a5d63d0dcd0a53f91b7afa18).
  `python/sglang/srt/lora/mem_pool.py:782-864`
- Eviction policies are LRU and FIFO; `get_eviction_policy` selects by `--lora-eviction-policy` (default `lru`).
  [28f80b1244](https://github.com/sgl-project/sglang/commit/28f80b12440df9d04fa9701942ac7900ed50b58a)
  `python/sglang/srt/lora/eviction_policy.py:47-139`
- Buffer shapes are `[max_loras_per_batch, max_lora_dim*c, input_dim]` for dense
  and `[max_loras_per_batch, expert_dim, max_lora_dim*c, input_dim]` for MoE;
  `can_support` rejects rank > `max_lora_rank`, extra tokens, or unsupported target modules.
  `python/sglang/srt/lora/mem_pool.py:249-270,434-482`
- On slot reuse with `max_rank_spaced_layout`, the slot is cleared first so a
  smaller adapter cannot read a larger adapter's rank tail. `python/sglang/srt/lora/mem_pool.py:955-962`
- The CPU registry is a dict of CPU `LoRAAdapter`s plus refs; `LoRAOverlapLoader`
  uses a dedicated CUDA `load_stream`, records a `CudaEvent`, and returns
  `False` while `LOADING`.
  [ad1b4e4728](https://github.com/sgl-project/sglang/commit/ad1b4e4728236269383850ec948124e64fd76926)
  `python/sglang/srt/lora/lora_overlap_loader.py:37-98`
- Unloading synchronizes a pending load event before freeing the slot.
  `python/sglang/srt/lora/lora_manager.py:400-406`
  [02236fa38c](https://github.com/sgl-project/sglang/commit/02236fa38cb065660a0b4156aab283a3807a5290)
- Dynamic adapters are evicted implicitly by `--max-loaded-loras`: after a
  successful load, LRU unpinned adapters are removed until the registry fits.
  [ada8ce1fd0](https://github.com/sgl-project/sglang/commit/ada8ce1fd0f21d5125c6ad80cd0f62dfbfa1d936)
  `python/sglang/srt/managers/tokenizer_control_mixin.py:777-803` `python/sglang/srt/lora/lora_registry.py:306-319`
- Pinning is a `LoRARef.pinned` flag; pinned adapters are excluded from
  eviction and limited to `max_loras_per_batch - 1` so one slot remains.
  `python/sglang/srt/lora/lora_manager.py:332-378` `python/sglang/srt/lora/mem_pool.py:806-816`
- Shared-outer MoE adapters store gate/up/down factors once across experts and
  broadcast at kernel time, reducing resident bytes for MoE LoRA.
  [3c91ebdf55](https://github.com/sgl-project/sglang/commit/3c91ebdf55261ce412fb15aaba52dcb3f52f3b8e)
  `python/sglang/srt/lora/mem_pool.py:470-474,576-580`

## 10. Comparison

vLLM separates a CPU registry LRU from a GPU active LRU and copies into
per-module stacked slot buffers at activation; SGLang uses one pool of per-slot
buffers with per-module dicts, deterministic slot assignment across TP ranks,
and an explicit overlap loader. vLLM sizes every slot to `max_lora_rank` and
zeroes on reuse; SGLang supports a rank-spaced layout and clears on reuse.
SGLang's pinning has a hard cap of one reserved slot; vLLM's pin spans both
caches.

## 11. Configuration / Compatibility

- vLLM: `--enable-lora`, `--max-lora-rank` (16), `--max-loras` (1), `--max-cpu-loras` (defaults to `max_loras`),
  `--max-expert-lora-rank`, `--lora-dtype` (`auto`), `--enable-lora-embedding-modules`, `--enable-tower-connector-lora`.
  `vllm/config/lora.py:35-104,156-157` `vllm/engine/arg_utils.py:682-697`
- SGLang: `--enable-lora`, `--lora-paths`, `--max-lora-rank`,
  `--max-loaded-loras`, `--max-loras-per-batch` (8, includes base),
  `--lora-eviction-policy` (`lru`), `--enable-lora-overlap-loading`,
  `--lora-target-modules`, `--experts-shared-outer-loras`. `python/sglang/srt/arg_groups/fields/lora.py:61-136`
- Compatibility: a rank above the configured max is rejected at load; slot
  buffers are sized for the deployment max, so rank raises memory for all adapters.

## 12. Failure Modes / Diagnostics

- `No free lora slots` under load: `max_loras` below the concurrent adapter
  working set; raise it or route by adapter to reduce mixing.
- TTFT spike on first use: adapter not in the CPU registry and not overlapped; pre-warm or enable overlap loading.
- GPU memory grows with adapter count: `max_lora_rank` too high, or
  `max_loras_per_batch` too large; inspect slot buffer sizes.
- Wrong adapter output after slot reuse: stale rank tail; verify the zeroing or rank-spaced layout path.
- Pinned adapter never evicted: intentional, but it can starve the pool; check
  the pinned count and the `max_loras_per_batch - 1` cap.

## 13. Performance Evidence

- SGLang docs claim "20% to 80% latency improvements" for CSGMV (the default
  `--lora-backend`) over the basic Triton backend (the DP-attention path),
  without GPU/dtype/model/batch in the same file; 提交口径.
  `docs/docs/advanced_features/lora.mdx:406`
  `python/sglang/srt/arg_groups/fields/lora.py:101-107`
- SGLang docs claim "~35% reduction in median TTFT" from overlap loading under
  adversarial conditions, again without a recorded GPU/shape tuple; 提交口径.
  `docs/docs/advanced_features/lora.mdx:464`
- vLLM has no recorded adapter-memory benchmark numbers at the pin. 待验证.

## 14. Related Mechanisms

- requires: `mechanisms/weight-memory/weight-residency-offload.md`.
- used_by: `heterogeneous-batching.md` (slot count bounds batch diversity).
- conflicts_with: large `max_loras` and KV capacity.
- measured_by: `mechanisms/observability/cache-state-metrics.md`.

## 15. Sources

- vLLM: `vllm/lora/{model_manager,worker_manager,lora_model,peft_helper}.py`,
  `vllm/lora/layers/base_linear.py`, `vllm/lora/punica_wrapper/utils.py`, `vllm/config/lora.py`.
- SGLang: `python/sglang/srt/lora/{lora_manager,mem_pool,eviction_policy,lora_registry,lora_overlap_loader}.py`,
  `python/sglang/srt/arg_groups/fields/lora.py`, `docs/docs/advanced_features/lora.mdx`.
- Commits are linked inline in sections 8 and 9.
