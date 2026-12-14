---
id: mechanism.adapter-serving.distributed
type: mechanism
domain: adapter-serving
family: lora
title: Distributed Adapter Serving
aliases: [LoRA tensor parallelism, sharded adapters, adapter placement]
frameworks: [vllm, sglang]
phases: [cross-phase]
bottlenecks: [network, hbm-capacity, compute]
scope: [rank-group, replica, gpu]
model_patterns: [dense, moe, hybrid]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: The base model is tensor-parallel or expert-parallel, but an adapter is a small dense matrix that must be applied to every rank's shard.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Distributed Adapter Serving

## 1. Problem

The base model is tensor-parallel or expert-parallel, but an adapter is a small
dense matrix that must be applied to every rank's shard. The operator sees two
failure shapes: every rank holds a full copy of every adapter (memory scales
with TP), or the adapter is split incorrectly and outputs diverge across ranks.
Expert parallelism adds a third: an adapter for expert `e` must land only on the
rank that owns `e`. Distributed adapter serving decides the shard layout of A
and B, the collectives between them, and where expert adapters live.

## 2. First Principles

For `y = xW + s*(xA)B` with `x` column-parallel across `p` ranks, `A` can be
replicated (rank `r` full) or sharded (rank `r/p`), and `B` can be sharded along
its output. The compute per rank is `T*d_in*r/p + T*r*d_out/p` for fully
sharded versus `T*d_in*r` replicated; the sharded form saves memory and compute
but needs a collective to combine partial outputs. For row-parallel layers the
roles swap. The crossover is: shard when `r` is large and the collective is
cheaper than the redundant compute; replicate when the layer is small and the
collective latency dominates.

## 3. Mechanism

Give each wrapped linear layer a shard rule derived from its base parallelism:
column-parallel layers shard A's output or B's input, row-parallel layers shard
the complementary dimension. Fully sharded mode shards both and inserts an
all-reduce or all-gather between shrink and expand. Expert-parallel mode slices
the per-expert adapter to the local expert block and drops remote expert keys at
load. Adapter identity and slot assignment must be identical on every rank, or
the same request computes different deltas on different shards.

## 4. Algorithm / Dataflow

1. Inspect each base layer's parallel style (column, row, replicated, fused MoE, EP-local experts).
2. Choose A/B shard shapes from the style and `--fully-sharded-loras`.
3. Load the adapter on every rank; for EP, keep only local experts and slice the expert dimension.
4. Allocate slots identically across ranks; activate the same adapter in the same slot on all ranks.
5. Forward: shrink on the local shard, optional all-reduce/all-gather, expand, add to the base output with scaling.
6. For CUDA graphs, capture per active-adapter count so slot metadata is static.
7. For quantized bases, run the base quantized GEMM and add the LoRA delta in higher precision around it.

Steps 3-4 are the consistency boundary; step 5 is the only collective.

## 5. Data Structures / Tensor Layout

- vLLM column-parallel: `lora_a_out = max_rank` (or `max_rank/tp` when fully
  sharded), `lora_b_out = output_size` (or `output_size/tp`); row-parallel is
  the complement. `vllm/lora/layers/base_linear.py:107-134` `vllm/lora/layers/column_parallel_linear.py:210-248`
- vLLM EP load spec: `MoEEPLoadSpec(ep_rank, local_num_experts,
  global_num_experts)`; per-expert A/B slices for the local contiguous block. `vllm/lora/lora_model.py:26-55,197-201`
  `vllm/lora/model_manager.py:1202-1287`
- SGLang effective TP: `moe_tp_size` for routed experts, `attn_tp_size` for
  attention projections, outer `tp_size` otherwise. `python/sglang/srt/lora/mem_pool.py:161-203,281-325`
- SGLang per-slot tensors are already sharded: A `[slot, rank, local_in]`, B
  `[slot, local_out, rank]`, with MoE adding an expert dimension. `python/sglang/srt/lora/mem_pool.py:249-270,502-583`

## 6. Cost Model

- Compute per rank: fully sharded `T*(d_in+d_out)*r/p`; replicated `T*(d_in+d_out)*r`.
- Memory per rank: fully sharded `r*(d_in+d_out)/p`; replicated the full adapter.
- Communication: one all-reduce or all-gather of `T*d_out` (or `T*r`) per fully sharded layer; zero when replicated.
- When it helps: large rank, long sequences, and many adapters where memory dominates.
- When it does not: small rank, short decode steps where collective latency
  exceeds the saved compute, or EP where fully sharded LoRA is unsupported.

## 7. When It Helps / When It Does Not

- Helps at high TP and high adapter rank, where replicated adapters would
  consume KV capacity; fully sharded mode trades a collective for memory.
- Does not help at TP=1 or when the adapter is applied to a tiny layer; the collective is pure overhead.
- EP + fully sharded LoRA is rejected in vLLM; expert adapters must be placed by local expert ownership instead.

## 8. vLLM Implementation

- Default sharding is partial: column-parallel keeps A replicated and shards B
  by output; row-parallel shards A's input and keeps B. Fully sharded shards both and inserts a collective.
  [eefeb16464](https://github.com/vllm-project/vllm/commit/eefeb16464af5f3a61e3052d1a4128480bff7f47)
  `vllm/lora/layers/base_linear.py:107-134`
- `_fully_sharded_can_replace` / `_not_fully_sharded_can_replace` gate wrapper
  selection; fused MoE asserts `not (use_ep and fully_sharded_loras)` and
  requires `rank % tp_size == 0` when fully sharded. `vllm/lora/layers/utils.py:76-99`
  `vllm/lora/layers/fused_moe.py:258-272`
- Fully sharded MoE LoRA inserts `tensor_model_parallel_all_reduce` (when
  adding to inputs) or `all_gather` between shrink and expand; the one-shot kernel is disabled in this mode.
  `vllm/lora/ops/triton_ops/fused_moe_lora_op.py:1612-1715`
- Expert-parallel placement drops remote expert keys during load and slices
  cached per-expert A/B to the rank's contiguous block; the same happens for
  flat expert-major names.
  [ecd0b60aad](https://github.com/vllm-project/vllm/commit/ecd0b60aad2f4e28dd00ababfc1402690d88cbed)
  [15f7cd33dc](https://github.com/vllm-project/vllm/commit/15f7cd33dc8bd4d2270b70ba49d511827d2413ff)
  `vllm/lora/model_manager.py:1012-1108,1202-1287` `vllm/lora/lora_model.py:26-55,197-201`
- LoRA CUDA-graph capture cases default to no-LoRA plus `max_loras+1`
  (`cudagraph_specialize_lora=True`, `specialize_active_lora=False`); enabling
  `specialize_active_lora` adds powers-of-two active-count cases up to
  `max_loras`, and `prepare_tensors` rounds the actual count up to the nearest
  captured key. [ffe1fc7a28](https://github.com/vllm-project/vllm/commit/ffe1fc7a28841973135b981fb68ce515b409a236)
  `vllm/v1/worker/gpu/lora_utils.py:20-41` `vllm/config/lora.py:84-90`
  `vllm/lora/ops/triton_ops/lora_kernel_metadata.py:150-160`
- LoRA is applied around the quantized base: the wrapper requires unquantized
  input, calls the base quant method first, then adds the delta
  [a250f1bd5f](https://github.com/vllm-project/vllm/commit/a250f1bd5fd8ac7a7d97bc8b5b2082417b4564d2)
  [03dc26e639](https://github.com/vllm-project/vllm/commit/03dc26e639e1927cda51d7b62639a11a354e1c0d).
  A dedicated FP8 MoE LoRA kernel exists
  [a55caf6ae9](https://github.com/vllm-project/vllm/commit/a55caf6ae9a561dd816692060ef49681d9d6786d)
  `vllm/lora/layers/base_linear.py:73-76,193-246` `vllm/lora/ops/triton_ops/fused_moe_lora_fp8_op.py:682`
- Dual CUDA streams overlap LoRA compute with the base layer; the env
  `VLLM_LORA_ENABLE_DUAL_STREAM` is force-disabled with fully sharded LoRA.
  [715681c127](https://github.com/vllm-project/vllm/commit/715681c12710edc2b6bfb63236b09ac93cade793)
  `vllm/config/lora.py:165-170` `vllm/envs.py:356`

## 9. SGLang Implementation

- Sharding follows each module's effective TP group: routed experts use
  `moe_tp_size`, attention projections use `attn_tp_size`, others use outer
  `tp_size`; A shards row-parallel inputs, B shards column-parallel outputs.
  [3c5f115741](https://github.com/sgl-project/sglang/commit/3c5f11574130ebc24492b0c77465696e358f79f2)
  `python/sglang/srt/lora/mem_pool.py:161-203,281-325,434-482`
- `qkv_proj` has a replicated-KV-head rule when `tp_size > num_kv_heads`, so
  the adapter's KV shard matches the base layer's replication. `python/sglang/srt/lora/mem_pool.py:502-583`
- DP attention is tightly coupled: it requires all adapters pinned,
  `attn_dp_size == tp_size`, `attn_cp_size == 1`, and the basic `triton`
  backend (csgmv and triton_v2 reject DPA at startup); it also rejects overlap
  loading because slots are not coordinated across DP ranks. In
  `prepare_lora_batch` it all-gathers `lora_ids`, unions them, validates the
  global set, and fetches the union. [c421d16563](https://github.com/sgl-project/sglang/commit/c421d1656375099a53936a21171e2b5aa2d18dbd)
  `python/sglang/srt/lora/lora_manager.py:100-119,139-143,517-532`
  `python/sglang/srt/lora/mem_pool.py:134`
  `python/sglang/srt/lora/backend/triton_backend.py:208-210`
  `python/sglang/srt/lora/backend/triton_v2_backend.py:51-53`
- Dynamic load/unload is broadcast to every rank and succeeds only if every
  rank succeeds; dynamic load/unload asserts `dp_size == 1`. The scheduler's
  unload path waits for launched forwards before zeroing a slot.
  `python/sglang/srt/managers/tokenizer_control_mixin.py:806-891` `python/sglang/srt/managers/scheduler.py:7322-7332`
- Decode CUDA graphs initialize static batch info; prefill graphs require
  non-DP attention, an extend batch, and bounds inside the captured shapes. A
  base-only graph is opt-in via `SGLANG_ENABLE_LORA_DUAL_GRAPH`.
  [ff8e47edf9](https://github.com/sgl-project/sglang/commit/ff8e47edf93a6c779eb6f4873704050d2d760f9e)
  [8ecabd3c1e](https://github.com/sgl-project/sglang/commit/8ecabd3c1e1227ca91b0bbb48d75cf33b4626a73)
  `python/sglang/srt/lora/lora_manager.py:153-241,573-579` `python/sglang/srt/environ.py:1523`
- Decode replay pads `lora_ids` with `None` to the captured batch size at
  `python/sglang/srt/model_executor/forward_batch_info.py:2098-2099`
  [427b08e24d](https://github.com/sgl-project/sglang/commit/427b08e24d3ecf2d746f0fdc32d1aa0907d8e38e).
- Quantized bases run the base quant method, then the LoRA backend. The opt-in
  plan-driven LoRA MoE runners require `--lora-backend triton_v2` paired with
  `--moe-runner-backend lora_cutedsl|lora_triton|lora_marlin`; they accept
  BF16, 128-block FP8, and ModelOpt NVFP4 (`modelopt_fp4` requires `lora_marlin`
  and CUDA compute capability >= 9), and require Standard dispatch with trivial
  expert placement (no EPLB, redundant experts, or elastic EP). `triton_v2`
  rejects DP attention, two-batch overlap, ROCm, and the experimental LoRA
  optimization path; mixing the plan-driven runner with the default hook
  engine is rejected.
  [13999673ef](https://github.com/sgl-project/sglang/commit/13999673ef26f7e1ccd55f7b6e47e7fbd7199119)
  `python/sglang/srt/lora/layers.py:507-520,1067-1115`
  `python/sglang/srt/arg_groups/lora_hook.py:18-25,196-234`
  `python/sglang/srt/lora/moe/runner.py:114-135`
- sgl-router forwards load/unload RPCs and tracks per-worker LoRA KV blocks
  (`sgl-router/src/server/grpc.rs:199-201`,
  `sgl-router/src/state/kv_events/bootstrap.rs:298`,
  `sgl-router/src/state/kv_events/bootstrap/vet.rs:138,178`). No policy that
  selects a worker by adapter residency was found; the routing effect is the
  cache namespace (salt + adapter name) for prefix matching
  (`sgl-router/src/state/kv_events/prefix_provider.rs:362-380`). 待验证 for any
  adapter-residency routing claim.

## 10. Comparison

vLLM has an explicit `fully_sharded_loras` mode that halves replication and
inserts a collective, but forbids EP with it; EP adapters are sliced by local
expert ownership. SGLang shards each layer by its effective TP group (MoE TP,
attention TP, outer TP) and has no fully-sharded flag; its DP-attention mode
requires pinned adapters and identical slot assignment across ranks. Both apply
LoRA around the quantized base and support adapter-aware CUDA-graph
specialization.

## 11. Configuration / Compatibility

- vLLM: `--fully-sharded-loras` (False), `--max-lora-rank`,
  `--max-expert-lora-rank`, `--specialize-active-lora` (False),
  `--compilation-config.cudagraph_specialize_lora` (True),
  `VLLM_LORA_ENABLE_DUAL_STREAM` (False), `VLLM_LORA_DISABLE_PDL` (False).
  `vllm/config/lora.py:52-104` `vllm/config/compilation.py:861`
- SGLang: no `--fully-sharded-loras`; `--max-loras-per-batch`,
  `--enable-lora-overlap-loading`, `--lora-backend` (`csgmv` default;
  `triton_v2` for plan-driven dense/MoE, required with `--moe-runner-backend
  lora_*`; basic `triton` for DP attention), `--moe-runner-backend`,
  `--enable-lora` and `--lora-paths`. `python/sglang/srt/arg_groups/fields/lora.py:61-136`
  `python/sglang/srt/arg_groups/choices.py:272-279`
- Constraints: vLLM fully sharded requires `rank % tp_size == 0` and rejects
  EP; SGLang DP attention requires the basic `triton` backend, all adapters
  pinned, and `attn_dp_size == tp_size`; plan-driven MoE requires
  `triton_v2` + `lora_*` and rejects DPA/two-batch/ROCm; dynamic adapter
  updates require `dp_size == 1`.
  `python/sglang/srt/lora/lora_manager.py:139-143`
  `python/sglang/srt/arg_groups/lora_hook.py:18-25,198-234`

## 12. Failure Modes / Diagnostics

- Divergent outputs across TP ranks: slot assignment or adapter id differs;
  compare per-rank `lora_index_to_id` / `weight_indices`.
- Hang in fully sharded MoE: a missing all-reduce/all-gather because
  `add_inputs` and `fully_sharded` disagree; check the assertion path.
- OOM with many adapters at high TP: replication, not sharding; enable fully sharded LoRA or reduce rank.
- EP adapter silently missing: remote expert keys were dropped at load and the
  local expert block was empty; verify the checkpoint's expert naming.
- CUDA-graph replay uses stale adapter slots: active count exceeds a captured
  bucket or static metadata was not refreshed.

## 13. Performance Evidence

- No measured TP/CUDA-graph/quantized LoRA numbers were found in either pinned
  tree; benchmark scripts print but do not store results. 待验证.
- Commit messages describe mechanisms; any quoted gain is 提交口径.

## 14. Related Mechanisms

- requires: `mechanisms/parallelism/tensor-parallelism.md`, `mechanisms/parallelism/expert-parallelism.md`.
- uses: `adapter-memory.md`, `heterogeneous-batching.md`.
- measured_by: `mechanisms/observability/communication-metrics.md`.

## 15. Sources

- vLLM: `vllm/lora/layers/{base_linear,column_parallel_linear,fused_moe,utils}.py`,
  `vllm/lora/{lora_model,model_manager}.py`, `vllm/lora/ops/triton_ops/fused_moe_lora_op.py`,
  `vllm/config/{lora,compilation}.py`.
- SGLang: `python/sglang/srt/lora/{mem_pool,lora_manager,layers,lora_moe_runner_marlin}.py`,
  `python/sglang/srt/managers/{tokenizer_control_mixin,scheduler}.py`,
  `python/sglang/srt/arg_groups/lora_hook.py`, `.../arg_groups/fields/lora.py`,
  `sgl-router/src/{server/grpc.rs,state/kv_events/prefix_provider.rs}`.
- Commits are linked inline in sections 8 and 9.
