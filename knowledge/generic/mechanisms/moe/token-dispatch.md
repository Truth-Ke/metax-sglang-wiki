---
id: mechanism.moe.dispatch
type: mechanism
domain: moe
family: moe-dispatch
title: Token Dispatch
aliases: [MoE Dispatch, Token Permutation, All-to-All Dispatch, DeepEP, Allgather ReduceScatter, Token 分发, 令牌分发]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [network, kernel-launch, hbm-bandwidth, synchronization]
scope: [gpu, rank-group, layer]
model_patterns: [moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'After routing, a token''s `k` expert rows are scattered: within a rank they are interleaved with every other token''s routes, and across ranks they live on the EP owners of those experts.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Token Dispatch

## 1. Problem

After routing, a token's `k` expert rows are scattered: within a rank they are
interleaved with every other token's routes, and across ranks they live on the
EP owners of those experts. Expert GEMMs need contiguous per-expert rows.
Dispatch is the step that turns `topk_ids` into either a locally permuted
token-major buffer or a received expert-major buffer, and it is where the
all-to-all cost lands. Operator symptoms: one all-to-all dominates decode
latency, expert blocks start at unaligned offsets, or a CUDA graph replay
diverges because the dispatch issued host-side count reads.

## 2. First Principles

- Local permutation moves `T*k*H*bpp` bytes through HBM: one gather read and one permuted write. It is pure bandwidth when the expert GEMM is not fused with the scatter.
- All-to-all volume is `T*k*H*bpp` bytes per direction (each route is sent to the rank owning its expert); there is no algebraic reduction as in a TP all-reduce, so dispatch cost scales with `k`, not with `1/TP`.
- Block alignment: a grouped GEMM wants each expert's row count to be a multiple of `block_size`. Padding every expert to that multiple gives an upper bound `T*k + E*(block_size-1)` sorted rows; the waste ratio is `E*block_size/(2*T*k)` on average. Small `T` (decode) makes this ratio large, which is why low-latency kernels use fixed-capacity per-expert batches instead of one sorted vector.
- Padding-free layouts pay a different cost: grouped GEMM must handle variable `m` per expert (contiguous layout with an `m_indices` array), or run a masked kernel over `[E_local, M_cap, H]` where `M_cap` is the capacity.
- Count exchange: high-throughput all-to-all needs per-rank/per-expert counts before the payload, adding a small collective and a device sync; low-latency all-to-all uses fixed capacity and avoids the host-visible count.

## 3. Mechanism

Dispatch chooses a layout and an exchange. Layouts are token-major permuted
rows (the sender reorders and the receiver may reorder again) or expert-major
batches `[E_local, M, H]` (the receiver writes directly into per-expert slots).
The exchange is either local (no EP), an all-gather/reduce-scatter pair (DP
attention with replicated experts), or a sparse all-to-all that routes each
token only to the ranks owning its experts. The invariant: after dispatch, the
expert GEMM can read every local expert's rows contiguously (or masked), and
combine can invert the mapping exactly.

## 4. Algorithm / Dataflow

Local (no EP or after receiving):

1. Flatten `topk_ids` to `T*k` routes.
2. Count routes per expert and compute prefix offsets (`expert_first_token_offset` or `sorted_token_ids` + `expert_ids`).
3. Scatter/gather hidden rows into the permuted buffer; record `inv_permuted_idx` for the reverse map.
4. Optionally pad each expert block to `block_size`, emitting `expert_ids` per block and `num_tokens_post_padded`.

EP high-throughput:

1. Exchange `num_tokens_per_rank`, `num_tokens_per_rdma_rank`, `num_tokens_per_expert`, `is_token_in_rank`.
2. Send tokens and their `topk_ids`/`topk_weights`; receive in token-major order with `num_recv_tokens_per_expert`.

EP low-latency / masked:

1. All ranks allocate the same per-local-expert capacity.
2. Send with a one-sided kernel; receiver gets `[E_local, M_cap, H]` plus a device-side per-expert count (`masked_m` / `psum_num_recv_tokens_per_expert`).
3. The expert kernel iterates `masked_m[e]` rows per expert.

Synchronization boundary: dispatch is split into `dispatch_a` (prepare,
quantize, issue) and `dispatch_b` (wait for the receive event / run the recv
hook). That split is what lets shared-expert compute or another microbatch run
between issue and wait. Combine is the matching `combine_a`/`combine_b` pair.

## 5. Data Structures / Tensor Layout

- vLLM `moe_align_block_size` returns `sorted_token_ids [padded_routes]` (`int32`, token index `T*k` means padding), `expert_ids [num_m_blocks]`, and `num_tokens_post_padded [1]`; with an `expert_map`, non-local experts become `-1` so the GEMM can skip those blocks `vllm/model_executor/layers/fused_moe/moe_align_block_size.py:55-169`.
- vLLM `MoEPermuteScratch` reuses `token_expert_indices`, an `int64` `expert_first_token_offset [n_local_expert+1]`, `permuted_idx`, and `inv_permuted_idx [T,k]` across launches `vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py:145-282`.
- vLLM activation formats: `Standard [T,H]`, `BatchedExperts [E,M,H]`, and `PaddedStandard`, which is `Standard` with an upper-bound row count where padding rows carry `topk_id=-1` `vllm/model_executor/layers/fused_moe/modular_kernel.py:94-145`.
- SGLang dispatch outputs are typed per backend: `DeepEPNormalDispatchOutput` (token-major + `num_recv_tokens_per_expert`) and `DeepEPLLDispatchOutput` (packed `[E_local, M_cap, H]` + `masked_m` + `expected_m`) `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:115-175`.
- SGLang DeepEP v2 emits either an expanded route-major layout or a masked per-expert layout, together with `psum_num_recv_tokens_per_expert`, `expected_m`, `masked_max_m`, and `expert_alignment` `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:58-75`.
- Combine inputs declare their own layout; `RoutewiseLayout.TOKEN_TOPK` is `[T,K,H]` and `EXPANDED` is `[R,H]` `python/sglang/srt/layers/moe/token_dispatcher/base.py:277-311`.

## 6. Cost Model

- Compute: local sort/count is `O(T*k + E)` with a counting sort; the permute gather is bandwidth-bound.
- Memory: sorted ids `~(T*k + E*block)*4` bytes, permuted activation `T*k*H*bpp`, plus `[T,k]` inverse indices.
- Communication: `T*k*H*bpp` bytes sent and received per MoE layer; DeepEP normal adds per-rank/per-expert count arrays; low-latency pads to `E_local * M_cap * H * bpp` and ignores the unused capacity.
- When it helps: EP with sparse routing, where each token reaches only `k` of `E` ranks; the alternative all-gather moves every token to every rank.
- When it does not: `EP=1` (local permutation only), or DP attention with replicated experts where a single all-gather is cheaper than sparse sends.

## 7. When It Helps / When It Does Not

- High-throughput all-to-all helps prefill: large `T` amortizes the count exchange and saturates the fabric.
- Low-latency masked dispatch helps decode: fixed capacity removes a host sync and lets the kernel run under CUDA graphs; the price is capacity padding.
- Contiguous grouped layout (DeepGEMM `m_indices`) avoids per-expert block padding and is the right choice for prefill with uneven experts.
- All-gather/reduce-scatter is vLLM's `auto` fallback for every topology that
  one-sided NVLink A2A does not cover, including non-Blackwell GPUs and
  multi-node HGX deployments; it moves every token to every rank, so a sparse
  all-to-all wins when the fabric is the bottleneck
  `vllm/config/parallel.py:129-170`. It is also the correct path when experts
  are replicated (pure DP/TP, EP=1).
- More EP ranks reduce per-rank expert count but increase the number of destination ranks and the chance of a hot rank becoming the straggler.

## 8. vLLM Implementation

- `moe_align_block_size` computes the padded bound `T*k + E*(block_size-1)`, allocates `sorted_ids`/`expert_ids`, and calls the `_moe_C` kernel; when `expert_map` is given it is applied to `expert_ids` after the kernel, unless `ignore_invalid_experts` passes it into the kernel. [879ddb09c3](https://github.com/vllm-project/vllm/commit/879ddb09c3b7b5a21f75e46ded148ce70f1c486e) `vllm/model_executor/layers/fused_moe/moe_align_block_size.py:128-169`
- The single C++/CUDA `_moe_C` op owns the layout; there is no Triton align fallback. [56e544f24b](https://github.com/vllm-project/vllm/commit/56e544f24b62d647ba05cccf51756c2ebebae66f) `vllm/model_executor/layers/fused_moe/moe_align_block_size.py:153-162`
- `moe_permute` expands `T` tokens to `T*k` rows: it builds `expert_first_token_offset` for grouped GEMM and `inv_permuted_idx` for the inverse; the scratch path reuses persistent buffers and requires the hidden dimension to be 16-byte aligned. [64e1218673](https://github.com/vllm-project/vllm/commit/64e121867382d0d8f34b10fce194492be9b36745) `vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py:145-282`
- The modular MoE contract splits `[quantize-]prepare` and `finalize` into a separate object; `prepare` returns activation, scale, and `ExpertTokensMetadata`, and `prepare_async` returns a recv hook plus a receiver for overlap `vllm/model_executor/layers/fused_moe/modular_kernel.py:244-498`.
- `BatchedPrepareAndFinalize` is the reference batched layout: it allocates `[num_local_experts, capacity, H]` where `capacity = min(max_num_tokens, T)`, computes a vectorized `[E_local, T]` hit mask, and scatters each token into its expert slot `vllm/model_executor/layers/fused_moe/prepare_finalize/batched.py:53-166`.
- DeepEP low-latency prepare maps global ids to physical ids, quantizes if enabled, and calls `low_latency_dispatch` with `max_tokens_per_rank`, then receives `expert_x` plus `expert_num_tokens` `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py:242-357`.
- DeepEP high-throughput prepare uses `prepare_async`/`_do_dispatch` and installs a receiver that waits on the DeepEP event before the expert kernel reads the buffer `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ht.py:291-369`.
- DeepEP v2 cannot report the received token count without a sync, so it produces `PaddedStandard` activations where padding rows are marked by `-1` top-k ids and the real boundary is carried on device. [24a49203ee](https://github.com/vllm-project/vllm/commit/24a49203eeb9f2d61ef8d7b86e89470d26e45dea) `vllm/model_executor/layers/fused_moe/modular_kernel.py:102-121`
- Default selection: `all2all_backend="auto"` picks FlashInfer NVLink one-sided
  on GB200/GB300/VR200 or a single HGX B200/B300 node when EP is enabled
  without elastic EP or a MoE-EP backend, and the model is BF16/FP16, ModelOpt
  NVFP4, or 128x128 block FP8 without LoRA; every other topology falls back to
  allgather+reduce-scatter
  [cf0a516f95](https://github.com/vllm-project/vllm/commit/cf0a516f95cf2ad6f63c11980123d288790b7f4f)
  `vllm/config/parallel.py:129-170`, `vllm/config/parallel.py:339-365`.
- `maybe_make_prepare_finalize` maps the resolved backend to passthrough,
  batched (XPU opt-in), no-DP/EP, naive DP-EP all-gather, DeepEP HT/LL/v2,
  MoonEP, MoRI EPv1/v2, Mooncake, NIXL, or FlashInfer one-sided/two-sided
  `vllm/model_executor/layers/fused_moe/all2all_utils.py:198-544`,
  `vllm/model_executor/layers/fused_moe/config.py:1088-1174`. DeepEP HT/LL are
  the multi-node prefill/decode choices, `mooncake_ep` the CUDA decode/elastic
  choice, `mori` the ROCm choice, and `nixl_ep` the NIXL elastic/FT choice
  (with `deepep_low_latency` also FT-capable); `deepep_v2` (non-expanded
  dispatch, no host sync) and `alltoall_batched` are fallback / compatibility
  paths `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_v2.py:71-82`.
- Mooncake EP is a low-latency prepare/finalize backend with elastic buffers for CUDA decode. [944ec109da](https://github.com/vllm-project/vllm/commit/944ec109da42f696cab16d67a977cf4f26e6d263) `vllm/model_executor/layers/fused_moe/prepare_finalize/mooncake_ep.py:22`
- With `dp_size>1` and no EP, vLLM falls back to an all-gather plus reduce-scatter dispatch instead of a sparse all-to-all `vllm/model_executor/layers/fused_moe/all2all_utils.py:222-240`.

## 9. SGLang Implementation

- `StandardDispatcher.dispatch` handles the local/no-A2A path: optional DP all-gather of `topk_weights`, `topk_ids`, and hidden states, then `_map_topk_ids_to_local_experts`, which preserves the `-1` drop sentinel `python/sglang/srt/layers/moe/token_dispatcher/standard.py:94-117`, `python/sglang/srt/layers/moe/token_dispatcher/standard.py:183-300`.
- The layer decides whether a runner keeps global ids via `skip_local_expert_mapping` / `_keeps_global_expert_ids`, with a LoRA+EP guard enforcing the choice. [e2e1a97fc3](https://github.com/sgl-project/sglang/commit/e2e1a97fc3e057f00ba464d49b46e723403811e6) `python/sglang/srt/layers/moe/token_dispatcher/standard.py:105-139`
- The local expert map is prebuilt once per layer (`_build_local_expert_mapping`) and cached; it drives both the local-id rewrite and the AITER expert mask `python/sglang/srt/layers/moe/token_dispatcher/standard.py:161-183`, `python/sglang/srt/layers/moe/token_dispatcher/standard.py:252-285`.
- DeepEP normal mode exchanges the layout first: `buffer.get_dispatch_layout` returns `num_tokens_per_rank`, `num_tokens_per_rdma_rank`, `num_tokens_per_expert`, and `is_token_in_rank`, then `buffer.dispatch` returns token-major `recv_x`, `recv_topk_ids`, `recv_topk_weights`, and `num_recv_tokens_per_expert` `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:644-707`.
- DeepEP low-latency mode calls `buffer.low_latency_dispatch` with the compile-time `num_max_dispatch_tokens_per_rank`, receiving `packed_recv_hidden [E_local, M_cap, H]` and `packed_recv_count`; `masked_m` is the per-expert live row count and `expected_m` the padded GEMM bound `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:756-882`.
- Normal and low-latency are two implementations selected per forward: `AUTO` resolves to normal for an extend/prefill batch and low-latency for decode `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:1124-1132`, `python/sglang/srt/layers/moe/utils.py:344-363`.
- SGLang deployment guidance: `--moe-a2a-backend deepep` with `--deepep-mode auto` is the general EP choice (normal prefill, low-latency decode); `deepep_v2` is the newer ElasticBuffer path and requires the DeepGEMM runner `python/sglang/srt/layers/moe/moe_runner/runner.py:81-93`; `megamoe` / `flashinfer_megamoe` are the fused alternatives on supported Blackwell, SM90 block-FP8, and ROCm Aiter MegaMoEv2 checkpoints; `mooncake` / `nixl` serve elastic/RDMA, `mori` ROCm, and `ascend_*` NPU compatibility `python/sglang/srt/arg_groups/fields/exec_.py:983-1031`.
- DeepEP v2 uses an ElasticBuffer. Decode dispatches expanded activations with masked-GEMM metadata (`use_masked` and `use_expand_layout` both set); prefill uses the expanded route-major layout when `SGLANG_DEEPEP_V2_ENABLE_PREFILL_EXPAND` is set, or when it is unset and the scales are non-UE8M0 (Hopper), and otherwise uses non-expanded dispatch with a device-side count; the dispatch output carries `psum_num_recv_tokens_per_expert` [a3ae667d67](https://github.com/sgl-project/sglang/commit/a3ae667d67a4ca37e9a4d1348dd3eaa09062a757) `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:343-345`, `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:250-255`, `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:58-75`.
- DeepEP v2's opt-in expanded prefill dispatch (`do_expand=True`, gated by `SGLANG_DEEPEP_V2_ENABLE_PREFILL_EXPAND`) produces the route-major layout for prefill. [438d9d2074](https://github.com/sgl-project/sglang/commit/438d9d2074a2abfaf67b7247f2a8e5f87ff09ac8) `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:344-346,395`
- The dispatcher facade enforces a strict stage order `INITIAL -> AFTER_DISPATCH_A -> AFTER_DISPATCH_B -> AFTER_COMBINE_A`, and `dispatch()`/`combine()` are just `a` then `b`; the split is the hook for overlap schedules `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:999-1166`, `python/sglang/srt/layers/moe/token_dispatcher/base.py:316-447`.

## 10. Comparison

- vLLM's layout contract is explicit (`Standard`/`BatchedExperts`/ `PaddedStandard`) and checked by `is_superset`; SGLang encodes the layout in the dispatch-output type (`DeepEPNormal`/`DeepEPLL`/`DeepEPv2`) and the combine-input `RoutewiseLayout` `vllm/model_executor/layers/fused_moe/modular_kernel.py:94-145`, `python/sglang/srt/layers/moe/token_dispatcher/base.py:199-311`.
- vLLM keeps permutation and block alignment as separate ops (`moe_permute`, `moe_align_block_size`); SGLang's backend dispatchers own the layout end to end, and the DeepGEMM runner consumes either contiguous `m_indices` or masked `masked_m` `vllm/model_executor/layers/fused_moe/moe_permute_unpermute.py:145-282`, `python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:272-289`.
- vLLM maps global to local expert ids at prepare time (`expert_map`/`_map_global_to_physical_ids`); SGLang rewrites global ids to local ids in the standard dispatcher, while the EPLB logical-to-physical map is applied earlier in the router's post-processing `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py:152-157`, `python/sglang/srt/layers/moe/token_dispatcher/standard.py:94-117`.
- vLLM splits prepare/finalize from experts through an abstract interface; SGLang splits dispatch/combine from the runner through `BaseDispatcher` and a runner-backend registry `vllm/model_executor/layers/fused_moe/modular_kernel.py:244-498`, `python/sglang/srt/layers/moe/moe_runner/runner.py:37-140`.
- Both use fixed-capacity masked dispatch for low-latency decode and a count-exchanged token-major all-to-all for high-throughput prefill `vllm/model_executor/layers/fused_moe/prepare_finalize/deepep_ll.py:242-357`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:756-882`.

## 11. Configuration / Compatibility

- vLLM: `--all2all-backend` with `auto`, `allgather_reducescatter`, `alltoall_batched`, `deepep_high_throughput`, `deepep_low_latency`, `deepep_v2`, `moonep`, `mori`, `nixl_ep`, `mooncake_ep`, `flashinfer_nvlink_one_sided`, `flashinfer_nvlink_two_sided`; `auto` is the deployed default and `alltoall_batched` / `deepep_v2` are compatibility paths, while `passthrough` is an internal value bound by MoE backends that dispatch themselves, not a CLI choice. `mori_high_throughput` / `mori_low_latency` are deprecated aliases of `mori`, and the removed `pplx` / `naive` values log and fall back to `allgather_reducescatter` `vllm/config/parallel.py:136-143`, `vllm/config/parallel.py:339-365`, `vllm/engine/arg_utils.py:1165-1170`, `vllm/config/parallel.py:1088-1174`.
- vLLM: `VLLM_DEEPEPLL_NVFP4_DISPATCH` enables NVFP4 low-latency dispatch, and `max_num_tokens` sizes the batched capacity `vllm/envs.py:210`, `vllm/model_executor/layers/fused_moe/prepare_finalize/batched.py:93-101`.
- SGLang: `--moe-a2a-backend` (`none` is the default; at EP=1 there is no all-to-all to name; choices: `none`, `deepep`, `mooncake`, `nixl`, `mori`, `ascend_fuseep`, `flashinfer_nvlink_one_sided`, `megamoe`, `deepep_v2`, `ascend_ops`, `pplx`, `flashinfer_megamoe`); the NVIDIA EP choices are `deepep` / `deepep_v2` / `megamoe` / `flashinfer_megamoe` / `flashinfer_nvlink_one_sided`, `mooncake` and `nixl` serve elastic/RDMA, `mori` is the ROCm path, and `pplx` / `ascend_*` are partner/NPU compatibility `python/sglang/srt/arg_groups/fields/exec_.py:983-1031`.
- SGLang: `--deepep-mode auto|normal|low_latency`, `--deepep-dispatcher-output-dtype auto|bf16|fp8|int8|nvfp4`, and `--deepep-config` for tuned DeepEP configs `python/sglang/srt/arg_groups/fields/exec_.py:1053-1056`, `python/sglang/srt/arg_groups/fields/exec_.py:1061-1064`, `python/sglang/srt/arg_groups/fields/exec_.py:1102`, `python/sglang/srt/layers/moe/token_dispatcher/deepep.py:338-365`.
- SGLang: `--deepep-v2-mode direct|hybrid` fixes the ElasticBuffer topology at startup; layout and grouped-GEMM are still chosen per phase `python/sglang/srt/arg_groups/fields/exec_.py:1017-1031`.

## 12. Failure Modes / Diagnostics

- Expert GEMM reads unaligned rows or produces wrong block ids -> mismatch between `sorted_token_ids` and `expert_ids`; check the alignment kernel output for one layer (`vllm/model_executor/layers/fused_moe/moe_align_block_size.py:55-169`).
- Hang in DeepEP dispatch/combine -> one rank skipped the collective (idle rank early-return, or a divergent expert count); check that every EP rank calls `dispatch`/`combine` even with zero local tokens `python/sglang/srt/layers/moe/token_dispatcher/deepep_v2.py:331-360`.
- CUDA-graph replay differs from eager -> a host count read inside dispatch; DeepEP normal is documented as not capturable in SGLang and is run as an eager node `python/sglang/srt/layers/moe/ep_moe/layer.py:189-201`.
- Garbage rows in decode output -> masked dispatch capacity rows were combined without honoring `masked_m`/`-1`; check `moe_fused_mul_sum`'s `num_valid_tokens` guard `vllm/model_executor/layers/fused_moe/moe_fused_mul_sum.py:13-75`.
- Wrong expert receives a token -> global vs local expert id confusion; in SGLang only runners that keep global ids may skip the local map `python/sglang/srt/layers/moe/token_dispatcher/standard.py:105-114`.
- All-to-all throughput collapse -> hot rank / incast; see [Expert Load Balance](expert-load-balance.md) and [Interconnect and Network](../communication/interconnect-network.md).

## 13. Performance Evidence

- vLLM's permute pre-allocation PR claims "9~14% kernel performance improvement" in its title; this is 提交口径, not a measurement with `gpu/dtype/shape` attached. [64e1218673](https://github.com/vllm-project/vllm/commit/64e121867382d0d8f34b10fce194492be9b36745)
- DeepEP normal vs low-latency dispatch latency for decode: 待验证 (needs `gpu`, `EP`, `T`, `k`, dtype, and interconnect recorded).
- Effect of contiguous vs padded layout on prefill expert GEMM: 待验证.
- PaddedStandard vs Standard on DeepEP v2: 待验证.

## 14. Related Mechanisms

- requires: [Router and Expert Selection](router-expert-selection.md) — provides `topk_ids`, `topk_weights`, and the `-1` padding sentinel.
- requires: [Expert Parallelism](../parallelism/expert-parallelism.md) — rank ownership of experts defines the all-to-all destinations.
- feeds: [Expert Compute](expert-compute.md) — dispatch chooses the layout the GEMM consumes.
- alternative_to: [Combine](combine.md) — the reverse exchange and reduction.
- measured_by: [Communication Metrics](../observability/communication-metrics.md).
- extends: [Communication/Compute Overlap](../communication/communication-overlap.md) — `dispatch_a`/`dispatch_b` split exists to overlap.

## 15. Sources

- vLLM pinned code: `vllm/model_executor/layers/fused_moe/moe_align_block_size.py`, `moe_permute_unpermute.py`, `prepare_finalize/`, `all2all_utils.py`, `modular_kernel.py`.
- SGLang pinned code: `python/sglang/srt/layers/moe/token_dispatcher/`, `python/sglang/srt/layers/moe/ep_moe/layer.py`.
- Commit URLs are inline in sections 8 and 9.
