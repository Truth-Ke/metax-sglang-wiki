---
id: mechanism.kernel-gpu.runtime-kernels
type: mechanism
domain: kernel-gpu
family: kernel-dispatch
title: Runtime Kernels
aliases: [Sampling Kernels, RoPE Kernel, RMSNorm Kernel, KV Copy, MoE Router Kernel, 运行时内核]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [kernel-launch, hbm-bandwidth, cpu]
scope: [operator, layer, gpu]
model_patterns: [dense, moe, mla, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Between the large GEMMs and attention, a serving step runs a long list of small kernels: logits processing (temperature, penalties, bias, min-p, top-k/top-p), sampling, RoPE, RMSNorm'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Runtime Kernels

## 1. Problem

Between the large GEMMs and attention, a serving step runs a long list of
small kernels: logits processing (temperature, penalties, bias, min-p,
top-k/top-p), sampling, RoPE, RMSNorm, quantize/dequantize, KV scatter/copy,
MoE router top-k, sparse-indexer top-k, and recurrent-state updates. Each is
individually cheap; together they dominate decode latency when the model is
short or the batch is small, and each has its own shape/dtype/state contract.
The operator sees a profile with dozens of sub-10-us kernels, a sampling path
that serializes on the CPU, or a state-update kernel that reads/writes the
whole pool for one token.

## 2. First Principles

- Launch-bound: at ~2-5 us per launch, 50 small kernels per step cost more
  than a 200-us GEMM. Merging or removing launches is the main lever.
- Sampling is a reduction plus a choice: softmax over `V` (often 128k-256k),
  top-k/top-p filtering, then a categorical draw or argmax. The vocabulary
  reduction is memory-bound (`V*4` bytes per row) and benefits from split
  reductions.
- Penalties/bias are sparse updates over the vocabulary; applying them to the
  full logits tensor costs `V` reads/writes per request unless fused into the
  softmax pass.
- RoPE is `O(T*H*D)` with a cos/sin table lookup; fusing it with the KV write
  removes a pass.
- RMSNorm is a row reduction plus scale; fusing residual add and quantization
  removes two passes.
- KV scatter is a gather/scatter by `slot_mapping`; its cost is the number of
  sectors touched, not the logical bytes.
- MoE routing is a top-k over `E` logits per token plus a softmax/renorm; at
  decode it is a tiny reduction that is launch-bound, so it is fused with the
  gate GEMM or the expert dispatch.
- Recurrent state (Mamba/GDN/KDA) is a per-request buffer; updating it for one
  token must touch only that request's slots, not the pool.

## 3. Mechanism

Provide one specialized kernel per small op, with a fused variant where the
producer/consumer allows it, and keep per-request state in a pool indexed by
slot so a decode step touches only active rows. Batch independent requests
into one launch where the op is row-local (softmax, norm, RoPE, penalties),
and keep the sampling choice on device to avoid a logits round-trip.

## 4. Algorithm / Dataflow

1. Logits leave the LM head as `[T, V]` (or `[T, V_local]` under TP).
2. Logits processing: temperature, penalties (presence/frequency/repetition),
   logit bias, min-p; each is a row-local pass, optionally fused.
3. Top-k/top-p: select/filter the vocabulary, produce `(ids, probs)` or a
   filtered logits tensor.
4. Sample: argmax (greedy) or categorical draw from the filtered probs; write
   the token id.
5. Per-layer runtime kernels: RMSNorm (fused add/quant), RoPE (fused KV
   write), KV scatter, MoE router top-k, state update.

Steps 1-4 are per step; step 5 runs per layer per step.

## 5. Data Structures / Tensor Layout

- vLLM sampling: `Sampler.sample` consumes `logits [T, V]`, `idx_mapping`,
  `pos`, `input_ids`, and per-request sampling state; it applies
  `apply_sampling_params` then `_sample_random`
  `vllm/v1/worker/gpu/sample/sampler.py:42-330`.
- vLLM logits processors: `PenaltiesState`/`LogitBiasState` hold per-request
  history and bias tables; the kernels are row-local over `V`
  `vllm/v1/worker/gpu/sample/penalties.py:23-300`,
  `vllm/v1/worker/gpu/sample/logit_bias.py:25-320`.
- vLLM greedy path: a two-stage split argmax (`_argmax_partial` +
  `_argmax_finish`) avoids a full-vocabulary single-block reduction
  `vllm/v1/worker/gpu/sample/greedy_argmax.py:9-60`.

## 6. Cost Model

- Launch: ~2-5 us per kernel; the number of small kernels per step, not their
  arithmetic, sets the floor for TPOT at small batch.
- Sampling: `O(T*V)` for softmax/top-k; split reductions turn `V` into
  `V/splits` per block plus a small merge.
- Penalties/bias: `O(V)` per request if unfused, `O(nonzero entries)` if the
  update list is sparse.

## 7. When It Helps / When It Does Not

- Helps: decode with small batch and short output, where every launch is a
  visible fraction of TPOT; large-vocabulary models where the softmax is a
  bandwidth pass; MoE models where the router is a tiny launch per layer.
- Helps: hybrid/recurrent models where the state update must touch only the
  active slots; long-context decode where the KV write is per token.

## 8. vLLM Implementation

- `Sampler.sample` applies logits processing only for requests that need it
  (`needs_logits_processing`), copies logits to FP32, runs the processor
  chain, then picks a fused or generic sampler based on top-k/top-p, greedy,
  seed, and logprob requirements
  `vllm/v1/worker/gpu/sample/sampler.py:275-330`.
- The small-batch split top-p pipeline speeds up the case where only a few
  requests need top-p, avoiding a full-batch sort
  [7b6310c109](https://github.com/vllm-project/vllm/commit/7b6310c109135b1b4aba42ed363697987380fd10)
  `vllm/v1/worker/gpu/sample/sampler.py:275-330`.
- `apply_sampling_params` applies processors, thinking-budget forcing,
  temperature, min-p, and top-k/top-p in that order; forcing runs last so no
  later stage can overwrite the forced token
  `vllm/v1/worker/gpu/sample/sampler.py:223-275`.
- Penalties are a fused row kernel with a history bincount; logit bias is a
  separate row kernel with a per-request bias table
  `vllm/v1/worker/gpu/sample/penalties.py:106-300`,
  `vllm/v1/worker/gpu/sample/logit_bias.py:159-330`.

## 9. SGLang Implementation

- `Sampler.forward` builds greedy/sampling masks, syncs token ids across TP
  ranks, and dispatches to `_sample_from_probs` or `_sample_from_logits`;
  a separate Ascend backend has its own path
  `python/sglang/srt/layers/sampler.py:143-346`,
  `python/sglang/srt/layers/sampler.py:639-760`.
- `radix_topk` selects the top-k probabilities with a radix pass, avoiding a
  full sort; it is used by the speculative verify path where the candidate
  set is large
  [884d29b207](https://github.com/sgl-project/sglang/commit/884d29b20728263ce42f4bec98cc07d291d251f1)
  `python/sglang/kernels/ops/sampling/topk.py:17-35`.
- DFLASH verify uses the all-gathered top-k support to verify sampled batches
  with the same top-k contract as the target
  [6a7eb7f2b6](https://github.com/sgl-project/sglang/commit/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd)
  `python/sglang/srt/speculative/dflash_sparse_verify.py:1-10`,
  `python/sglang/kernels/ops/sampling/topk.py:17-35`.
- Temperature softmax uses a partial max/sum-exp kernel plus a normalize
  kernel, so a large vocabulary is reduced in two small passes
  `python/sglang/kernels/ops/sampling/softmax_triton.py:15-100`.
- Penalties are accumulated by a JIT counter kernel
  (`accumulate_penalty_counts`) and verified by `verify_penalties`, keeping
  the per-request history on device
  `python/sglang/kernels/ops/sampling/penalty_counts.py:14-37`,
  `python/sglang/kernels/ops/sampling/verify_penalties.py`.
- The Inkling MoE gate uses `gate_topk`, a streaming top-k with a bitmask/key
  encoding; `select_experts` remains the general model-facing routing entry
  `python/sglang/kernels/ops/moe/gate_topk.py:116-169`,
  `python/sglang/srt/models/inkling_common/moe.py:438`,
  `python/sglang/srt/layers/moe/topk.py:2933`.
- RoPE is a `BaseFusedOp`: `forward_cuda` calls
  `apply_rope_with_cos_sin_cache_inplace` unless a fallback kernel is
  configured; `forward_hip`/`forward_xpu`/`forward_npu`/`forward_cpu` provide
  platform variants `python/sglang/srt/layers/rotary_embedding/base.py:92-167`,
  `python/sglang/srt/layers/rotary_embedding/base.py:460-540`.
- RMSNorm is a `BaseFusedOp` with fused residual/quant variants; the
  `rmsnorm_fp32` reference and `rmsnorm_fp8_e8m0_quant` producer are part of
  the same op family `python/sglang/srt/layers/layernorm.py:452-560`,
  `python/sglang/kernels/ops/layernorm/rmsnorm_fp32.py:1-39`.
- KV runtime: `reshape_and_cache_flash` writes one token's K/V,
  `store_cache` is the JIT row writer with a size limit, and `copy_pages`
  moves whole pages `python/sglang/kernels/ops/kvcache/cache_ops.py:6-150`,
  `python/sglang/kernels/ops/kvcache/kvcache.py:70-120`,
  `python/sglang/kernels/ops/kvcache/copy_pages.py:37-72`.
- Recurrent state: `mamba_state_scatter_triton` scatters updated state rows,
  `update_sconv_cache` updates a short-conv state, and KDA track kernels
  update the linear-attention state per request
  `python/sglang/kernels/ops/mamba/mamba_state_scatter_triton.py:1-60`,
  `python/sglang/kernels/ops/mamba/inkling_sconv.py:75-120`,
  `python/sglang/kernels/ops/mamba/kda_prefill_track.py`.

## 10. Comparison

- vLLM keeps sampling kernels next to the sampler
  (`v1/worker/gpu/sample/`) and MoE routing next to the router; SGLang groups
  them under `sglang.kernels.ops.sampling`/`ops.moe` and calls them through
  the op facade.
- vLLM's sampler fuses logits processing and the draw in one GPU pass where
  possible; SGLang uses a sampling mask plus `_sample_from_probs`/
  `_sample_from_logits`, with a separate Ascend backend.

## 11. Configuration / Compatibility

- vLLM: `SamplingParams` fields (temperature, top_k, top_p, min_p,
  repetition/presence/frequency penalties, logit_bias, seed) decide which
  kernels run; `needs_logits_processing` short-circuits the whole chain
  `vllm/v1/worker/gpu/sample/sampler.py:223-330`.
- vLLM: `VLLM_USE_FLASHINFER_SAMPLER` (default True, `vllm/envs.py:50`) and
  `flashinfer_sampler_supported()`
  (`vllm/v1/sample/ops/topk_topp_sampler.py:70`, called at
  `vllm/v1/worker/gpu/sample/sampler.py:92`) gate `use_flashinfer`;
  `use_xpu_sampler` is the XPU variant. Greedy/seed/logprob requests force the
  generic path via `fused_sampler_eligible` `vllm/v1/worker/gpu/sample/sampler.py:304-312`.

## 12. Failure Modes / Diagnostics

- TPOT is dominated by many small kernels -> count launches per step and look
  for unfused norm/RoPE/quant; fuse or merge row-local passes.
- Sampling output differs between batch sizes -> nondeterministic reduction
  or a fused sampler with a different order; disable the fused sampler and
  compare.

## 13. Performance Evidence

- No measured runtime-kernel number with
  `gpu/dtype/shape/metric/value` was produced for this page. The commit
  titles below are 提交口径 only.
- vLLM split top-p
  [7b6310c109](https://github.com/vllm-project/vllm/commit/7b6310c109135b1b4aba42ed363697987380fd10);
  AITER softmax top-k
  [47fd76e4ce](https://github.com/vllm-project/vllm/commit/47fd76e4cee3293dfb9a99852182de9963cbe403).

- Sampling time at `V=128k/256k`, fused-vs-unfused TPOT, KV writer bandwidth,
  and recurrent-state update cost: 待验证.

## 14. Related Mechanisms

- uses: [Sampling](../sampling-structured-output/sampling.md) — the sampling
  policy that selects these kernels.
- uses: [Kernel Fusion](kernel-fusion.md) — fused norm/RoPE/quant variants.
- uses: [Memory Access](memory-access.md) — KV scatter and vectorized rows.
- uses: [Kernel Dispatch](kernel-dispatch.md) — backend selection for these
  kernels.
- feeds: [KV Lifecycle](../kv-cache-state/kv-lifecycle.md) — the cache write.
- feeds: [Recurrent State Pool](../kv-cache-state/recurrent-state-pool.md) —
  state updates.
- measured_by: [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md).

## 15. Sources

- vLLM pinned code: `vllm/v1/worker/gpu/sample/` (`sampler.py`,
  `greedy_argmax.py`, `penalties.py`, `min_p.py`, `logit_bias.py`),
  `vllm/model_executor/layers/fused_moe/router/`,
  `vllm/model_executor/layers/rotary_embedding/base.py`,
  `vllm/model_executor/layers/layernorm.py`, `activation.py`,
  `vllm/_custom_ops.py`, `vllm/ir/ops/rotary_embedding.py`.
- SGLang pinned code: `python/sglang/srt/layers/sampler.py`,
  `python/sglang/kernels/ops/sampling/`,
  `python/sglang/kernels/ops/moe/gate_topk.py`,
  `python/sglang/kernels/ops/kvcache/`,
  `python/sglang/kernels/ops/mamba/`,
  `python/sglang/srt/layers/rotary_embedding/`,
  `python/sglang/srt/layers/layernorm.py`, `python/sglang/srt/arg_groups/choices.py`.