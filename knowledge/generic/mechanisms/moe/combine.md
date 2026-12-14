---
id: mechanism.moe.combine
type: mechanism
domain: moe
family: moe-combine
title: Combine
aliases: [MoE Combine, Weighted Sum, Reverse All-to-All, Finalize, 合并, 加权求和]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [network, hbm-bandwidth, kernel-launch]
scope: [layer, rank-group]
model_patterns: [moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Each token has `k` expert outputs produced on `k` different expert rows, often on different EP ranks.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Combine

## 1. Problem

Each token has `k` expert outputs produced on `k` different expert rows, often
on different EP ranks. Combine applies the router weights, sums the `k` rows,
and returns the result to the token's original position and original rank.
Done naively it is three passes (expert write, weighted read, sum write) plus a
reverse all-to-all. Operator symptoms: a reduction kernel that is pure
bandwidth, an extra copy of the full activation per layer, or a numerical
difference caused by applying the routed scale twice.

## 2. First Principles

- Weighted sum: read `k` rows of `H`, write one row, so `(k+1)*H*bpp` bytes and `2*k*H` FLOPs per token. Arithmetic intensity is `2k / (bpp*(k+1))`, i.e. about `2/bpp` for large `k`; the kernel is always memory-bound and should be fused with whatever produced the rows.
- Reverse all-to-all: each route must return to its sender, so the exchange volume is again `T*k*H*bpp` per direction. Applying the weight before the send lets the receiver sum without reading weights; applying it after the receive lets the sender's weights ride along with the ids (DeepEP does the latter: `low_latency_combine(x, topk_idx, topk_weights)`).
- The routed scaling factor must be applied exactly once: either folded into `topk_weights` at the router, or applied by the expert epilogue, never both.
- Padding rows (capacity padding or CUDA-graph tail rows) must be skipped; summing them reads stale/NaN data.
- The reduction is over `k` (typically 2-8), so a per-token CTA with a static top-k loop is the natural kernel shape; larger `k` favors splitting `H`.

## 3. Mechanism

Combine is the inverse of dispatch: unpermute the expert output, multiply each
route by its router weight, reduce the `k` routes to one row per token, then
send each row back to the rank that owns the token. The invariant is exact
invertibility of the route map, including `-1`/padding sentinels, and a single
application of the routed scale.

## 4. Algorithm / Dataflow

1. Expert kernel writes unweighted (or weighted) route rows, either token-major `[T,k,H]`, expanded `[R,H]`, or batched `[E,M,H]`.
2. Apply router weights (`mul_` in place when the layout allows).
3. Reduce over `k`: token-major `sum(dim=1)`, expanded layout scatter-add by original token index, batched layout scatter-add by `(expert, slot)`.
4. If EP: reverse all-to-all the reduced rows (or the weighted routes) back to the sender; DeepEP's combine takes the dispatch handle and the same `topk_idx`/`topk_weights`.
5. Add shared-expert output and run the TP/EP all-reduce if the layer owns it.

The dispatch handle is single-use: `combine` must be called exactly once per
`dispatch`, which is what makes the reverse exchange well-defined.

## 5. Data Structures / Tensor Layout

- Token-major: `fused_expert_output [T, k, H]`, `topk_weights [T, k]`, `topk_ids [T, k]`; reduction writes `[T, H]`.
- Contiguous/permuted: `[R, H]` plus `inv_permuted_idx` mapping each route back to `(token, slot)`; reduction scatters into `[T, H]`.
- Batched: `[E_local, capacity, H]` plus `ExpertTokensMetadata`; reduction scatters by expert slot.
- vLLM `UnfinalizedMoEOutput` carries `gemm2_permuted [R,H]`, `expert_weights [T,k]`, and `expanded_idx_to_permuted_idx [T,k]` (`-1` for non-local) so a downstream kernel can fuse weighting, shared-expert add, and all-reduce `vllm/model_executor/layers/fused_moe/moe_output.py:11-80`.
- SGLang combine inputs are typed per backend (`StandardCombineInput`, `DeepEPNormalCombineInput`, `DeepEPLLCombineInput`, `DeepEPv2CombineInput`); `RoutewiseCombineInput` additionally declares `TOKEN_TOPK` or `EXPANDED` `python/sglang/srt/layers/moe/token_dispatcher/base.py:268-311`.
- DeepEP low-latency combine reads `[E_local, M_cap, H]` back into a token-major `[T, H]` using the dispatch handle and per-expert counts `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:931-978`.

## 6. Cost Model

- Compute: `2*T*k*H` FLOPs for the weighted sum; negligible versus the expert GEMM but not versus a decode step's memory traffic.
- Memory: `(k+1)*T*H*bpp` bytes in the unfused path; a fused epilogue removes the extra route write plus the weighted read, saving `2*T*k*H*bpp`.
- Communication: `T*k*H*bpp` bytes for the reverse all-to-all; if the weights are applied before the send, the payload is the same size but the receiver avoids a weight read.
- When it helps: decoding with small `T`, where the reduction kernel's fixed launch cost and the extra activation copy are visible.
- When it does not: prefill with large `T` and `k` already folded into the expert GEMM epilogue, where the reduction is a small fraction of GEMM time.

## 7. When It Helps / When It Does Not

- Helps: low-latency decode where combine can be overlapped with the down GEMM (SGLang splits SMs between the combine and GEMM `python/sglang/srt/batch_overlap/single_batch_overlap.py:32-60`), and any deployment where the expert kernel can defer finalization so the tail is one fused kernel.
- Helps: EP where the reverse all-to-all is the only wide-area step left in the layer.
- Does not help: when the expert kernel already reduced internally (AITER / MegaMoE / monolithic kernels) and the correct combine is a no-op; adding a second weighted sum would double-apply the weight.
- More `k` increases both the reduction and the combine payload linearly; group-limited routing and top-k choices are the lever, not the combine kernel.

## 8. vLLM Implementation

- `TopKWeightAndReduce` has four implementations: `TopKWeightAndReduceNoOP` (fused experts already applied weights and reduced), `TopKWeightAndReduceContiguous` (`[m,k,K]` -> `mul_` by `topk_weights` -> `ops.moe_sum`), `TopKWeightAndReduceNaiveBatched` (`[E,B,K]` -> scatter-add per expert slot), and `TopKWeightAndReduceDelegate`, which a batched expert hands to the prepare/finalize backend so DeepEP-LL can weight and reduce inside its combine `vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py:11-179`.
- `TopKWeightAndReduceNaiveBatched` uses a vectorized `[E_local, T]` hit mask plus a cumulative slot index rather than a per-expert Python loop `vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py:160-179`.
- `moe_fused_mul_sum_kernel` is the fused reduction: one CTA per token, a static loop over `k`, skip slots whose id is `-1` or whose `expert_map` entry is negative, and early-return rows past `num_valid_tokens` `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py:13-75`.
- Its launch configuration is heuristically tuned per hidden size and device capability (BLOCK_K up to 4096, 8-16 warps on SM75+), which matters because the kernel is bandwidth-bound. [9cf087fd14](https://github.com/vllm-project/vllm/commit/9cf087fd14bf2219a24cfc1de728e5cebe5d59d4) `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py:79-140`
- A pad-aware reduce path skips the rows the alignment dropped instead of loading zeros for them (`ops.moe_sum(input, output, topk_ids, expert_map)`). [f7aadae5e5](https://github.com/vllm-project/vllm/commit/f7aadae5e565c9a6cf85b8aa74280393fb8b6f28) `vllm/model_executor/layers/fused_moe/experts/triton_moe.py:824-836`
- The MoE output contract lets an expert stop after GEMM2 and return `UnfinalizedMoEOutput`; the consumer then fuses weight application, the shared-expert add, and the all-reduce instead of running a separate finalize. [dd7cc85f17](https://github.com/vllm-project/vllm/commit/dd7cc85f1720ebcb65b1822cbc5054af66ae292d) `vllm/model_executor/layers/fused_moe/moe_output.py:11-80`
- TRT-LLM-Gen experts can defer their top-k finalize on the modular path and hand the permuted rows to the same fused tail. [378504a544](https://github.com/vllm-project/vllm/commit/378504a5442b8a9240b359dae3e6f75f35c38f19) `vllm/model_executor/layers/fused_moe/modular_kernel.py:1550-1660`
- Under MegaMoE the combine is fused into the expert kernel: `deep_gemm_mega_moe` performs "fused EP dispatch, expert GEMMs and combine" in one launch, and the FlashInfer MoE-EP megakernels do the same, so no standalone finalize runs `vllm/model_executor/layers/fused_moe/deep_gemm_mega_moe.py:1-10`, `vllm/config/kernel.py:219-255`; SGLang's `forward_mega_moe` likewise returns the combined routed output `python/sglang/srt/layers/moe/mega_moe.py:278-336`.
- DeepEP low-latency finalize is a no-op because the combine kernel performs the weight application and reduction; the code asserts the delegate to make this explicit `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py:387-404`.
- DeepEP high-throughput finalize calls `prepare_finalize.finalize` with the expert's `TopKWeightAndReduce` implementation after the async receive hook `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ht.py:436-470`.
- `FusedMoEKernelModularImpl._finalize` overlaps shared-expert compute with the async finalize and, under DBO, registers the recv hook with the ubatch context instead of calling it inline `vllm/model_executor/layers/fused_moe/modular_kernel.py:1558-1640`.

## 9. SGLang Implementation

- The Triton runner's `_fused_moe_kernel_sequence` supports three tail modes: normal (weight + sum in the kernel), `no_combine` (leave the top-k sum to the caller), and `no_combine_keep_router_weight` (apply the weight but leave the sum) `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:547-670`, `python/sglang/srt/layers/moe/moe_runner/base.py:52-62`.
- `no_combine` was fixed so the down projection does not re-apply the router weight when the caller owns the weighting. [bb962b0046](https://github.com/sgl-project/sglang/commit/bb962b0046ee366de624150b40b56c0d2bcb5a0a) `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:1002-1035`
- The permute hooks `post_permute_triton_to_standard` / `post_permute_*_to_*` convert a backend-specific expert output back to the standard combine input, including the inverse index map. [3fa62da78c](https://github.com/sgl-project/sglang/commit/3fa62da78c120be7103bfcb6fd1405d3630d6c98) `python/sglang/srt/layers/moe/moe_runner/triton.py:333-346`, `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:1260-1311`
- Deferred finalize is supported on the FlashInfer TRT-LLM runner for NVFP4 (standard, on by default via `SGLANG_ENABLE_MOE_DEFERRED_FINALIZE`, plus packed MiniMax NVFP4 experts), Qwen3.5 block-FP8 (per-layer `enable_qwen35_fp8_deferred_finalize`), and a Qwen4 BF16 shape (`hidden_size=2560`, `E=512`, `k=10`); on the `flashinfer_trtllm_routed` runner it also covers NVFP4 when no A2A backend is set. The expert kernel returns unweighted rows plus the route map and the model layer performs the tail fusion. [7cad887d53](https://github.com/sgl-project/sglang/commit/7cad887d53981664cac5984ec1bb02c01fe67aaa) `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:580-655`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:1819-1838`
- DeepEP normal combine calls `buffer.combine(x, handle, async_finish=...)` with a preallocated output when DeepGEMM/AITER/NPU is active `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:708-742`.
- DeepEP low-latency combine calls `buffer.low_latency_combine(x, topk_idx, topk_weights, handle, ...)`; it can run on a separate stream with SBO overlap arguments (`overlap`, `num_sms`, `signal`, `threshold`) and waits on the compute stream via an event `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:931-978`, `python/sglang/srt/batch_overlap/single_batch_overlap.py:63-73`.
- DeepEP v2 combine consumes the single-use dispatch handle and supports an expanded layout whose metadata lives in the handle rather than in a `recv_topk_idx` tensor `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:463-489`.
- After dispatcher combine, `FusedMoE.forward_impl` slices the hidden dimension back to the model width and runs the TP/EP all-reduce when the layer owns it `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:1780-1796`.

## 10. Comparison

- vLLM makes the reduction strategy an object (`TopKWeightAndReduce`) chosen by the expert kernel, and can skip finalization entirely; SGLang makes it a runner flag (`no_combine`, `no_combine_keep_router_weight`) plus a backend combine method `vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py:43-179`, `python/sglang/srt/layers/moe/moe_runner/base.py:52-62`.
- vLLM DeepEP-LL combines inside the DeepEP kernel and asserts finalize is a no-op; SGLang DeepEP-LL likewise passes `topk_weights` into `low_latency_combine`, but exposes overlap arguments for SBO `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py:387-404`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:931-978`.
- vLLM's fused tail can absorb the shared-expert add and all-reduce; SGLang keeps the all-reduce in `forward_impl` after combine (unless a fused runner owns it) `vllm/model_executor/layers/fused_moe/modular_kernel.py:1558-1640`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:1780-1796`.
- Both use a `-1` sentinel to skip non-local/padding routes during reduction; vLLM's `moe_fused_mul_sum` also takes `num_valid_tokens` for static CUDA-graph grids, while for DeepEP backends SGLang's weighted reduction happens inside the combine kernel `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py:98-140`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:931-978`.
- SGLang exposes `RoutewiseLayout` to describe whether the model layer or the dispatcher owns the top-k reduction; vLLM's `UnfinalizedMoEOutput` plays the same role on the modular path `python/sglang/srt/layers/moe/token_dispatcher/base.py:277-311`, `vllm/model_executor/layers/fused_moe/moe_output.py:11-40`.

## 11. Configuration / Compatibility

- vLLM: deferred finalize is a property of the prepare/finalize backend (`supports_deferred_moe_finalize`; the experts advertise `activation_format()` and `finalize_weight_and_reduce_impl()` instead); `UnfinalizedMoEOutput` consumers must accept permuted rows `vllm/model_executor/layers/fused_moe/modular_kernel.py:329-338`, `vllm/model_executor/layers/fused_moe/moe_output.py:11-40`.
- vLLM: DBO changes the finalize schedule through `dbo_register_recv_hook` / `dbo_yield`, so a combine that blocks inline defeats the overlap `vllm/model_executor/layers/fused_moe/modular_kernel.py:1615-1638`.
- SGLang: `inplace=True` and `no_combine` are mutually exclusive (no combine + in-place makes no sense) `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:345-346`.
- SGLang: combine overlap is gated by `--enable-single-batch-overlap` and the runner backend (CuteDSL, or DeepGEMM on non-Blackwell); `SGLANG_DEEPEP_LL_COMBINE_SEND_NUM_SMS` controls the SM split `python/sglang/srt/batch_overlap/single_batch_overlap.py:32-60`, `python/sglang/srt/environ.py:1747`.
- Both require the dispatch handle to be consumed exactly once; reusing or dropping it is an error, not a fallback `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:463-470`.

## 12. Failure Modes / Diagnostics

- Output magnitude is scaled by `routed_scaling_factor^2` -> scale applied in both router and epilogue; check `apply_routed_scaling_factor_on_output` and the runner's `routed_scaling_factor` `python/sglang/srt/layers/moe/topk.py:2531-2545`.
- Combine sum includes zeros for remote experts but the count is right -> performance bug, not correctness; `-1`/`expert_map` skipping disabled `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py:40-75`.
- NaN in decode rows -> capacity padding was summed; check `masked_m`, `num_valid_tokens`, and the `-1` guard `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py:40-75`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:834-882`.
- Hang after dispatch -> combine was skipped on a rank with zero local tokens; DeepEP requires every rank to consume the handle `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:463-470`.
- Combine/GEMM overlap produces wrong results -> the event/stream wait is missing (SBO `wait_event`, `stream.wait_stream`) `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:919-930`.
- Throughput drops with deferred finalize active (the NVFP4 default) -> the consumer did not actually fuse the tail and now pays an extra permuted buffer; inspect kernel count per MoE layer `vllm/model_executor/layers/fused_moe/moe_output.py:11-40`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py:1819-1838`.

## 13. Performance Evidence

- No measured combine numbers with `gpu/dtype/shape` were produced for this page. The cited PRs are 提交口径 only: a weighted-sum launch-config tune [9cf087fd14](https://github.com/vllm-project/vllm/commit/9cf087fd14bf2219a24cfc1de728e5cebe5d59d4), a pad-aware reduce path [f7aadae5e5](https://github.com/vllm-project/vllm/commit/f7aadae5e565c9a6cf85b8aa74280393fb8b6f28), and a deferred-finalize path [7cad887d53](https://github.com/sgl-project/sglang/commit/7cad887d53981664cac5984ec1bb02c01fe67aaa).
- Time spent in combine as a fraction of decode MoE time: 待验证.
- Fused vs unfused weighted sum bandwidth: 待验证.
- SBO combine/down-GEMM overlap speedup: 待验证 (needs `gpu`, `EP`, `T`, hidden size, `k`).

## 14. Related Mechanisms

- alternative_to: [Token Dispatch](token-dispatch.md) — the inverse exchange.
- requires: [Expert Compute](expert-compute.md) — produces the route rows.
- uses: [Communication/Compute Overlap](../communication/communication-overlap.md) — SBO/DBO overlap combine with the down GEMM.
- requires: [Router and Expert Selection](router-expert-selection.md) — `topk_weights` and the routed scale.
- measured_by: [Communication Metrics](../observability/communication-metrics.md).
- failure_mode: [Numerical Quality](../quantization/numerical-quality.md) for double-applied scaling.

## 15. Sources

- vLLM pinned code: `vllm/model_executor/layers/fused_moe/topk_weight_and_reduce.py`, `moe_fused_mul_sum.py`, `moe_output.py`, `prepare_finalize/deepep_ll.py`, `prepare_finalize/deepep_ht.py`, `modular_kernel.py`.
- SGLang pinned code: `python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py`, `python/sglang/srt/layers/moe/fused_moe_triton/layer.py`.
- Commit URLs are inline in sections 8 and 9.
