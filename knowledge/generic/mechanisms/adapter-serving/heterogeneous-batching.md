---
id: mechanism.adapter-serving.batching
type: mechanism
domain: adapter-serving
family: heterogeneous-batching
title: Heterogeneous Adapter Batching
aliases: [multi-LoRA batching, SGMV, CSGMV, adapter mixing, triton_v2, MoeLoraRunner]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, kernel-launch, hbm-bandwidth, cpu]
scope: [operator, layer, gpu]
model_patterns: [dense, moe]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A continuous batch contains requests for different adapters.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Heterogeneous Adapter Batching

## 1. Problem

A continuous batch contains requests for different adapters. Running the base
GEMM once and each adapter's delta as a separate small GEMM serializes the
batch; running one adapter for the whole batch is wrong. The operator sees
throughput collapse as adapter diversity rises, high kernel-launch overhead on
decode steps, and long tail latency when a request waits for its adapter's
turn. Heterogeneous batching computes many adapters' deltas in one grouping of
the same token batch.

## 2. First Principles

For a linear layer `y = x W + s * (x A) B`, the base term is shared; only the
delta depends on the adapter. With `T` tokens, per-token adapter id `l(t)`, and
rank `r_l`, the delta work is `sum_t (d_in * r_l + r_l * d_out)`. A grouped
kernel that sorts tokens by adapter pays `O(T log T)` for the permutation but
runs one GEMM per adapter segment with no per-request launch; a per-request loop
pays `O(num_requests)` launches, which dominates at decode's small `T`. Merging
adjacent requests with the same adapter reduces segment count; chunking large
segments bounds the intermediate and improves occupancy.

## 3. Mechanism

Carry a per-token adapter id through the batch. At each LoRA layer, stable-sort
tokens by adapter id, derive segment boundaries and per-segment weights, then run
shrink (`x A`) and expand (`(x A) B`) as grouped GEMMs over the segments. Base
tokens map to a sentinel and are skipped. For MoE adapters, add an expert
dimension and either fuse shrink/expand or route through virtual experts. The
invariant: adapter identity is a per-token property, never a per-request branch
inside the kernel.

## 4. Algorithm / Dataflow

1. Scheduler builds `token_lora_mapping` (one id per scheduled token) and a per-request mapping for the sampler.
2. At the layer, stable-sort token indices by adapter id; build
   `segment_start/end`, per-segment adapter index, rank, and scaling.
3. Shrink: gather each segment's `x` rows, multiply by that adapter's `A`, scatter to a compact intermediate.
4. Expand: multiply the intermediate by `B`, add to the base output with the adapter's scaling.
5. MoE: repeat per expert with expert-major adapter weights; optional fusion.
6. Restore original token order for the next layer.
7. For CUDA graphs, use static metadata buffers sized to the captured batch and pad inactive adapters.

Steps 2-4 are one fused or two kernels; step 6 is a permutation, not a copy
when the kernel writes in sorted order and the consumer unsorts.

## 5. Data Structures / Tensor Layout

- vLLM `LoRAMapping(index_mapping, prompt_mapping, is_prefill, type)`;
  `index_mapping` is per-token (`-1` base), `prompt_mapping` per request. `vllm/lora/layers/utils.py:27-42`
- vLLM `LoRAKernelMeta`: `token_lora_mapping`, `token_indices_sorted_by_lora_ids`, `active_lora_ids` (`max_loras+1`),
  `num_tokens_per_lora`, `lora_token_start_loc` (`max_loras+2`).
  `vllm/lora/ops/triton_ops/lora_kernel_metadata.py:9-87`
- vLLM prefill metadata: run-length compressed `seq_start_locs`, `seq_lengths`,
  `lora_indices_per_batch`, `batch_size`, `max_length`, `token_nums`. `vllm/lora/punica_wrapper/utils.py:15-48`
- SGLang `LoRABatchInfo`: `seg_indptr` (`num_segments+1`),
  `weight_indices`, `lora_ranks`, `scalings`, `max_len`, optional `seg_lens`,
  token `permutation`, plus request-level arrays for MoE. `python/sglang/srt/lora/utils.py:36-105`
- SGLang `MoELoRABatchInfo` adds `req_to_lora`, `adapter_enabled`, and a per-token `token_lora_mapping`.
  `python/sglang/srt/lora/utils.py:36-105`

## 6. Cost Model

- Compute: base GEMM shared; delta `sum_t (d_in*r + r*d_out)`; sorting `O(T log T)` per layer or once per step.
- Memory: intermediate `T * max_rank` for shrink, or per-segment chunks.
- Launch: grouped kernels `O(num_segments)`; per-request loop `O(num_requests)` — the latter dominates at decode.
- When it helps: many requests per batch with mixed adapters and small decode token counts.
- When it does not: one adapter per batch (the grouping is pure overhead), or
  ranks so large that the intermediate exceeds SRAM and spills.

## 7. When It Helps / When It Does Not

- Helps when adapter diversity is moderate and requests are long enough to
  amortize the permutation; decode steps benefit most from launch reduction.
- Does not help when the batch is homogeneous, when every token has a distinct
  adapter (segments approach tokens), or when rank heterogeneity forces the largest rank for every segment.
- MoE LoRA benefits extra from fusion because it otherwise materializes a per-expert intermediate.

## 8. vLLM Implementation

- `LoraState.make_lora_inputs` rebuilds the per-token mapping every model step
  by repeating each request's id by `num_scheduled_tokens`, and by `num_logits`
  for the sampler mapping; the GPU runner sets active adapters before forward.
  `vllm/v1/worker/gpu/lora_utils.py:103-116` `vllm/v1/worker/gpu/model_runner.py:1978-1986`
- Prefill metadata uses `torch.unique_consecutive(..., return_counts=True)` to
  merge adjacent same-adapter requests into one SGMV segment and sets `no_lora` when the whole batch is base.
  `vllm/lora/punica_wrapper/utils.py:15-48`
- `LoRAKernelMeta.make` allocates sorted token mapping, active ids, per-adapter
  counts, and start offsets; `prepare_tensors` stable-sorts and sets a CPU
  no-lora flag so the op can early-exit without a device sync.
  `vllm/lora/ops/triton_ops/lora_kernel_metadata.py:9-165`
- GPU LoRA is grouped SGMV-style Triton: `add_shrink` calls `lora_shrink`,
  `add_expand` calls `lora_expand`, with `num_active_loras_cpu` when
  `specialize_active_lora` is on, else padded `max_loras+1`. `vllm/lora/punica_wrapper/punica_gpu.py:95-175`
  `vllm/lora/ops/triton_ops/lora_shrink_op.py:217-260`
- The torch/CPU fallback implements BGMV and expands segment metadata with
  `repeat_interleave` to emulate SGMV
  [8bddb73512](https://github.com/vllm-project/vllm/commit/8bddb735123204872788a8ffe117321de7550e6c);
  `-1` tokens are masked
  [a11f0cabef](https://github.com/vllm-project/vllm/commit/a11f0cabef577817dbfd628bec2902244b199d69).
  `vllm/lora/ops/torch_ops/lora_ops.py:7-95`
- MoE LoRA uses one fused shrink+expand kernel when `fully_sharded=False`,
  batch-invariant mode is off, and the token count exceeds
  `FUSED_MOE_LORA_TWO_KERNEL_MAX_TOKENS`; the kernel keeps the rank intermediate
  in registers for rank <= 128. Higher ranks, fully sharded, or small token
  counts use the legacy two-kernel path.
  [ec5de7fa7d](https://github.com/vllm-project/vllm/commit/ec5de7fa7d1303051ccd6c7316171b6d70bac4b4)
  [8c60714da5](https://github.com/vllm-project/vllm/commit/8c60714da541992a883a138b4f08df9558018b76)
  [042f30f6e8](https://github.com/vllm-project/vllm/commit/042f30f6e8a9ce4c1c7769d528a96b654164bbb0)
  `vllm/lora/ops/triton_ops/fused_moe_lora_op.py:110-121,1524-1711,1558-1564`
- LoRA CUDA-graph capture cases are `[0, max_loras+1]` by default
  (`cudagraph_specialize_lora=True`, `specialize_active_lora=False`); turning on
  `specialize_active_lora` adds powers-of-two active-count cases up to
  `max_loras`, and `prepare_tensors` rounds the actual count up to the nearest
  captured key.
  [ffe1fc7a28](https://github.com/vllm-project/vllm/commit/ffe1fc7a28841973135b981fb68ce515b409a236)
  `vllm/v1/worker/gpu/lora_utils.py:20-41`
  `vllm/lora/ops/triton_ops/lora_kernel_metadata.py:150-160` `vllm/lora/utils.py:60-73`

## 9. SGLang Implementation

- The batch descriptor is CSR-style: `seg_indptr` boundaries,
  `weight_indices` (slot per segment), `lora_ranks`, `scalings`, `max_len`,
  optional `seg_lens`, and a token `permutation`; MoE adds request-level arrays.
  `python/sglang/srt/lora/utils.py:36-105`
- `_get_permutation` derives per-token adapter ids from per-sequence ids and
  stable-argsorts them; the chunked-SGMV kernels split each run
  [3f41b48c40](https://github.com/sgl-project/sglang/commit/3f41b48c4079d0adaf17ce7adf308c6a0d947ad0).
  `_get_segments_info` merges consecutive same-adapter runs and chooses the
  128/32/16-token tiers, capped by `--max-lora-chunk-size`
  [08ecd0aa2a](https://github.com/sgl-project/sglang/commit/08ecd0aa2a98ac08d004495d776ba2409375ffdc).
  `python/sglang/srt/lora/backend/chunked_backend.py:183-208,468-543` `python/sglang/srt/lora/utils.py:630-664`
- Dynamic chunking and kernel tuning improved CSGMV throughput by about 10% in
  the commit's submit message (提交口径); the algorithm chooses chunk sizes from token count and caps by config.
  [08ecd0aa2a](https://github.com/sgl-project/sglang/commit/08ecd0aa2a98ac08d004495d776ba2409375ffdc)
  `python/sglang/srt/lora/backend/chunked_backend.py`
- The opt-in plan-driven MoE path is `--lora-backend triton_v2` with
  `--moe-runner-backend lora_cutedsl|lora_triton|lora_marlin`, which selects
  `MoeLoraRunner`, resolving a tuned per-architecture plan over
  `token_lora_mapping` and per-expert A/B factors. The default csgmv/triton
  path uses the hook engine instead: the MoE runner builds `LoRAHooks`
  (shrink/expand around `gate_up`/`down`) and runs them inside its own
  backend, so the hook engine is the current default, not a legacy path.
  Pairing a `lora_*` runner with any other LoRA backend, or `triton_v2` with a
  non-`lora_*` runner, is rejected.
  [13999673ef](https://github.com/sgl-project/sglang/commit/13999673ef26f7e1ccd55f7b6e47e7fbd7199119)
  `python/sglang/srt/lora/moe/runner.py:73-130`
  `python/sglang/srt/lora/moe/configs/README.md:1-6`
  `python/sglang/srt/lora/layers.py:1094-1103,1175-1176`
  `python/sglang/srt/layers/moe/moe_runner/runner.py:200-252`
  `python/sglang/srt/lora/lora_moe_runners.py:150-193,306-470`
- Adapter switching inside the batch is by buffer id: `prepare_lora_batch`
  builds `weight_indices` (base slot default), `lora_ranks`, and `scalings`, then
  calls the backend; decode CUDA graphs update the static batch info in place,
  eager mode copies pinned metadata non-blocking.
  [ff8e47edf9](https://github.com/sgl-project/sglang/commit/ff8e47edf93a6c779eb6f4873704050d2d760f9e)
  `python/sglang/srt/lora/lora_manager.py:497-571` `python/sglang/srt/lora/backend/chunked_backend.py:275-360`
- CSGMV CUDA-graph segment grids are bounded by token count so a replay with
  smaller chunks still covers all current segments.
  `python/sglang/srt/lora/backend/chunked_backend.py:246-255`
- Backend selection is `--lora-backend csgmv` by default; `triton_v2` is the
  plan-driven backend (tuned sm90/sm100 dense and MoE plan tables; required for
  `--moe-runner-backend lora_*`), and the basic `triton` backend is the
  DP-attention backend and the only one that supports DP attention. `split-k` is opt-in
  via `SGLANG_ENABLE_LORA_CSGMV_SPLIT_K`, and `--max-lora-chunk-size` caps the
  chunk width. `python/sglang/srt/arg_groups/fields/lora.py:101-114`
  `python/sglang/srt/arg_groups/choices.py:272-279`
  `python/sglang/srt/lora/dense/configs/README.md:1-5`
  `python/sglang/srt/lora/moe/configs/README.md:1-6`
  `python/sglang/srt/environ.py:1519`

## 10. Comparison

vLLM compresses prefill metadata by run-length over requests and runs grouped
SGMV over token-sorted segments, with a separate one-shot MoE kernel for rank
<= 128 and adapter-aware CUDA graphs (no-LoRA/full by default, per-active-count
when `specialize_active_lora` is set). SGLang builds CSR segments, merges and
chunks them (CSGMV), and updates static metadata for decode graphs. vLLM has no
chunked SGMV. Both treat the base as a sentinel that is excluded from the adapter
kernels.

## 11. Configuration / Compatibility

- vLLM: `--max-loras`, `--max-lora-rank`, `--max-expert-lora-rank`,
  `--lora-dtype`, `--lora-split-k-reduction atomic|kernel`,
  `--specialize-active-lora`, `--compilation-config.cudagraph_specialize_lora` (True),
  `--enable-mixed-moe-lora-format`, `--enable-moe-shared-loras`; `VLLM_LORA_DISABLE_PDL`, `VLLM_BATCH_INVARIANT`.
  `vllm/config/lora.py:35-104` `vllm/config/compilation.py:861` `vllm/engine/arg_utils.py:1627-1664`
- SGLang: `--lora-backend` (`csgmv` default; `triton_v2` plan-driven, required
  with `--moe-runner-backend lora_*`; `triton` for DP attention),
  `--max-lora-chunk-size` (16), `--lora-use-virtual-experts` (False; legacy
  engine), `--experts-shared-outer-loras`, `--lora-strict-loading`,
  `SGLANG_ENABLE_LORA_CSGMV_SPLIT_K` (False).
  `python/sglang/srt/arg_groups/fields/lora.py:101-132`
  `python/sglang/srt/arg_groups/choices.py:272-279`
- Compatibility: a fused MoE kernel is limited to supported ranks and layouts;
  unsupported combos fall back to the two-kernel path. CUDA-graph capture must cover the active-adapter count.

## 12. Failure Modes / Diagnostics

- Throughput drops as adapters diversify: segments per token approach 1; raise
  `--max-loras` so fewer requests share slots, or route by adapter.
- Wrong scaling: rsLoRA vs standard alpha handling differs; check the adapter's `use_rslora` and the scaling formula.
- Base tokens produce garbage: the sentinel mapping is wrong or the kernel did not mask `-1`.
- CUDA-graph replay misses adapters: active count exceeds the largest captured key; capture more counts or pad.
- MoE rank fallback unexpected: rank > 128 or `fully_sharded_loras` forces the two-kernel path.

## 13. Performance Evidence

- No measured batching numbers with gpu/dtype/shape were found in either tree.
  The SGLang CSGMV "20-80%" and overlap "~35%" claims are prose without a
  benchmark tuple; 提交口径. The CSGMV chunking commit claims about 10% in its submit message; 提交口径.
- Benchmark scripts (`benchmark/lora/lora_bench.py`,
  `benchmark/kernels/lora_csgmv/*`) print but do not store results. 待验证.

## 14. Related Mechanisms

- requires: `adapter-memory.md` (slot ids used by the mapping).
- extends: `mechanisms/kernel-gpu/gemm-gemv.md` with grouped/segmented GEMM.
- uses: `mechanisms/graph-compile/cuda-graph.md` for static metadata.
- measured_by: `mechanisms/observability/gpu-kernel-metrics.md`.

## 15. Sources

- vLLM: `vllm/lora/punica_wrapper/{utils,punica_gpu,punica_base}.py`,
  `vllm/lora/ops/triton_ops/{lora_kernel_metadata,lora_shrink_op,fused_moe_lora_op}.py`,
  `vllm/lora/ops/torch_ops/lora_ops.py`, `vllm/config/{lora,compilation}.py`.
- SGLang: `python/sglang/srt/lora/{utils,lora_manager,lora_moe_runners}.py`,
  `python/sglang/srt/lora/backend/chunked_backend.py`, `python/sglang/srt/arg_groups/fields/lora.py`.
- Commits are linked inline in sections 8 and 9.
