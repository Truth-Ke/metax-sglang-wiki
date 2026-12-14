---
id: mechanism.kernel-gpu.memory-access
type: mechanism
domain: kernel-gpu
family: memory-access
title: Memory Access
aliases: [Coalesced Access, Vectorized Load, Shared Memory Swizzle, Bank Conflict, TMA, 访存优化]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-bandwidth, kernel-launch]
scope: [operator, layer, gpu]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Most inference kernels are memory-bound: the arithmetic is simple, and the achieved HBM bandwidth is set by how the warps touch memory.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Memory Access

## 1. Problem

Most inference kernels are memory-bound: the arithmetic is simple, and the
achieved HBM bandwidth is set by how the warps touch memory. An uncoalesced
access reads 32-byte sectors to use 4 bytes; a strided KV write touches one
sector per element; a shared-memory tile with a bad stride serializes on bank
conflicts; a TMA-unfriendly scale layout forces a separate permutation pass.
The operator sees achieved bandwidth far below the device peak, a kernel whose
time scales with the number of sectors rather than useful bytes, or a layout
conversion kernel that appears between two compute kernels in the profile.

## 2. First Principles

- A warp's 32 lanes should touch one contiguous, naturally aligned segment.
  A 32-byte sector fetched for 4 useful bytes wastes 7/8 of the transaction.
- Vector width: 128-bit (`int4`/`uint4`) is the portable maximum for a thread;
  256-bit LDG/STG exists on newer NVIDIA parts but must be gated by compiler
  and architecture support.
- Shared memory is banked (32 banks, 4 bytes each). A stride that maps two
  lanes to the same bank serializes the access; swizzling XORs the column
  index with the row to spread banks.
- TMA moves a multidimensional tile from global to shared memory with one
  descriptor and no per-thread address computation; it requires aligned
  shapes and a descriptor-compatible layout (e.g. TMA-aligned scale rows).
- Prefetch/async copy overlaps the next tile's load with the current tile's
  MMA; a synchronous load leaves the pipeline empty.
- Layout transformations should happen once at load (`process_weights_after_loading`)
  or be folded into the producer; doing them per forward adds a full pass.
- Register spill is a memory-access failure: a kernel that spills reads/writes
  local memory (which lives in HBM/L2) and loses the benefit of fusion.

## 3. Mechanism

Arrange every global access so a warp reads/writes contiguous aligned
segments, use the widest vector the architecture supports, stage reused tiles
in shared memory with a swizzled layout, and move tiles with TMA/async copy
when available. Keep the runtime layout identical to the kernel's expected
layout by converting once at load. The invariant: the bytes the kernel asks
for are the bytes it uses, and the layout it reads is the layout the loader
produced.

## 4. Algorithm / Dataflow

1. At load: transform weights/scales into the kernel's preferred layout
   (packing axis, swizzle, TMA alignment) once.
2. At launch: each warp computes a contiguous segment; vectorize when the
   pointer and length satisfy the alignment.
3. Stage the tile into shared memory with an async copy; swizzle the store
   index to avoid bank conflicts.
4. Mainloop: consume the staged tile; prefetch the next stage.
5. Epilogue: write the output with the same coalescing/vector rules; for KV,
   scatter by slot mapping into the paged layout.

The parallel boundary is the tile/warp; the only implicit synchronization is
the async-copy barrier between stages.

## 5. Data Structures / Tensor Layout

- vLLM vector containers: `vec_n_t<scalar_t, vec_size>` and
  `q8_n_t<quant_type_t, vec_size>` with `__align__(vec_size*sizeof(T))`;
  4-element FP8/INT8 vectors and wider BF16 vectors are the building blocks
  `csrc/quantization/vectorization.cuh:11-30`.
- vLLM paged KV (legacy): K cache `[num_blocks, num_heads, head_size/x,
  block_size, x]`, V cache `[num_blocks, num_heads, head_size, block_size]`;
  `slot_mapping` is `[num_tokens]` and the kernel scatters one token per
  block `csrc/cache_kernels.cu:266-335`.
- vLLM flash KV: `reshape_and_cache_flash_kernel` writes one token's K/V row
  contiguously into the page, which is the layout FlashAttention-style
  backends read `csrc/cache_kernels.cu:336-427`.
- vLLM block table: `BlockTables` holds per-group `StagedWriteTensor` block
  tables plus `block_table_ptrs`/`block_table_strides` for device-side
  gather `vllm/v1/worker/gpu/block_table.py:34-136`.

## 6. Cost Model

- Transferred bytes: useful bytes plus sector waste. A stride-`s` access
  touches `ceil(32/s)` sectors per 4-byte element; only `s >= 32` bytes is
  fully coalesced for 4-byte elements.
- Vector width: 16 bytes/thread gives 512 bytes per warp per instruction;
  32 bytes/thread doubles that but needs alignment and arch support.
- Bank conflicts: an `n`-way conflict multiplies shared-memory latency by
  `n`; swizzle makes the effective stride coprime with the bank count.

## 7. When It Helps / When It Does Not

- Helps: KV-cache writes with contiguous head-dim rows; activation kernels
  with 16/32-byte vectors; block-scaled GEMMs with TMA-aligned scale tiles;
  MoE expert weights swizzled at load.
- Helps: decode, where every kernel is bandwidth-bound and sector waste
  translates directly into TPOT.

## 8. vLLM Implementation

- Activation kernels use 16-byte vectorized loads/stores with a scalar
  fallback for unaligned pointers or small `d`; the alignment check is
  explicit `csrc/activation_kernels.cu:428-470`.
- 256-bit LDG/STG was applied to the activation kernels for higher
  bytes-per-instruction, and later gated to CUDA 12.9+ so older toolchains do
  not emit an unsupported instruction
  [1485396abb](https://github.com/vllm-project/vllm/commit/1485396abb7c575d0196c2f52f4cdff7f9280a19),
  [272b535ab3](https://github.com/vllm-project/vllm/commit/272b535ab3315a2ed3cd1a5e9803df2b86da4f07)
  `csrc/activation_kernels.cu:16-53,146-160`.
- A global vectorized-memory helper deduplicates the load/store patterns
  across activation and quantization kernels, so alignment and predication
  are implemented once
  [a201ad72d8](https://github.com/vllm-project/vllm/commit/a201ad72d87eaaa1fe20e2f42378be4ddbc867f4)
  `csrc/quantization/vectorization.cuh:11-30`.
- The legacy paged KV writer scatters one token with `VEC_SIZE = 8` for
  16-bit types and `4` for FP8, and uses `vectorize_with_alignment` to handle
  the head-dim block stride `csrc/cache_kernels.cu:266-335`.
- The flash KV writer stores contiguous K/V rows and supports FP8 with
  per-tensor scales; FP8 support was added to `reshape_and_cache_flash`
  [0e63494cf3](https://github.com/vllm-project/vllm/commit/0e63494cf334497148ee4203b59e34b2dd53e50e)
  `csrc/cache_kernels.cu:336-427`, `vllm/_custom_ops.py:2682-2702`.
- CUDA kernels widened int32 pointer arithmetic to int64 so large caches and
  token counts do not wrap the address computation
  [bafe5cc3e8](https://github.com/vllm-project/vllm/commit/bafe5cc3e803601b490ea6090c52b9b1e4e53497)
  `csrc/layernorm_quant_kernels.cu:1-30`.
- Per-token-group scales can be emitted column-major and TMA-aligned, so
  DeepGEMM's scale load is a TMA tile instead of strided scalar loads
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py:682-719`.
- MXFP4 scales are swizzled at load for the OAI/CDNA4/gfx1250 kernels; the
  swizzle predicate is shared by the loader and the AITER call so both sides
  agree `vllm/model_executor/layers/quantization/utils/mxfp4_utils.py:17-100`.
- The GPU block table keeps `block_table_ptrs` and `block_table_strides` on
  device, so the attention kernel gathers page ids without a host-side
  rebuild `vllm/v1/worker/gpu/block_table.py:118-170`.

## 9. SGLang Implementation

- `store_cache` is a JIT kernel specialized by row bytes and threads per row:
  it doubles the thread count while K and V row bytes stay divisible by 8,
  which keeps each warp's stores vectorized
  `python/sglang/kernels/ops/kvcache/kvcache.py:26-110`.
- The SHUFFLE 5D writer exists because AITER's CK prefill and Gluon decode
  read the `(…, head_size//X, block_size, X)` layout; the kernel fuses RoPE
  output, FP8 quantization, and the scatter
  `python/sglang/kernels/ops/kvcache/shuffle_5d_cache.py:6-60`.
- Page copies operate on whole page envelopes by page id, so a compaction
  move is one contiguous copy instead of per-token gathers
  [36cf028346](https://github.com/sgl-project/sglang/commit/36cf0283460cda42fcb054a1d2b7b604a82f8c73)
  `python/sglang/kernels/ops/memory/page_pack.py:56-210`.
- Unified-memory compaction was changed to avoid host reads, keeping the
  move entirely on device and therefore CUDA-graph safe
  [fd510c505f](https://github.com/sgl-project/sglang/commit/fd510c505f95d6b7b1b13740a50d3e1c49816053)
  `python/sglang/kernels/ops/kvcache/copy_pages.py:14-60`.
- `memcpy_triton` provides a strided device copy with an offset, used where a
  page/row move is not contiguous
  `python/sglang/kernels/ops/memory/memcpy_triton.py:12-49`.
- TMA is used in the CuTe-DSL NVFP4 GEMM: the kernel builds TMA descriptors
  for A, B, scale A, scale B, and C, and prefetches the descriptors before
  the mainloop `python/sglang/kernels/kda_kernels/qwen3x_nvfp4_gemm_sm120.py:840-880`.
- GPU-architecture queries were centralized in `sglang.kernels.arch`, so a
  memory-layout choice (swizzle on/off, vector width) is made from one cached
  arch fact rather than scattered env checks
  [a133231d31](https://github.com/sgl-project/sglang/commit/a133231d3140e081424d833caa0187f15d40dc3c)
  `python/sglang/kernels/arch/`.

## 10. Comparison

- vLLM keeps its vector primitives in `csrc/quantization/vectorization.cuh`
  and uses explicit `is_16byte_aligned` checks; SGLang generates the KV
  writer per row width and lets the JIT compiler pick the vector width.
- vLLM's paged KV keeps the legacy 5D K layout for the ROCm Triton
  attention backend and the CPU path, and the flash contiguous-row layout
  for the NVIDIA backends, which is the CUDA default
  `vllm/v1/attention/ops/paged_attn.py:14-45`,
  `vllm/v1/attention/backends/rocm_attn.py:429-512`;
  SGLang supports NHD, the SHUFFLE 5D AITER layout, and MXFP8-interleaved
  scales as separate kernels.

## 11. Configuration / Compatibility

- vLLM: vector width and 256-bit instructions are compile-time/arch-gated
  (`CUDA 12.9+`); a mismatch falls back to 128-bit or scalar
  `csrc/activation_kernels.cu:428-470`.
- vLLM: KV layout is chosen by the attention backend (`reshape_and_cache` vs
  `reshape_and_cache_flash`), not by a user flag; `kv_cache_dtype` selects the
  element type `vllm/_custom_ops.py:2682-2702`.

## 12. Failure Modes / Diagnostics

- Achieved bandwidth ~1/8 of peak -> strided/uncoalesced access; inspect the
  memory transactions per request in Nsight Compute.
- KV write kernel is slow only for one backend -> layout mismatch (NHD vs
  shuffle 5D) or a non-vectorizable head dim; check the selected writer.

## 13. Performance Evidence

- No measured memory-access number with `gpu/dtype/shape/metric/value` was
  produced for this page. The commit titles below are 提交口径 only.
- vLLM 256-bit activation loads/stores
  [1485396abb](https://github.com/vllm-project/vllm/commit/1485396abb7c575d0196c2f52f4cdff7f9280a19);
  vectorized-memory helper
  [a201ad72d8](https://github.com/vllm-project/vllm/commit/a201ad72d87eaaa1fe20e2f42378be4ddbc867f4).

- Achieved HBM bandwidth for the KV writer, 128-bit to 256-bit speedup, and
  bank-conflict rate/occupancy: 待验证.

## 14. Related Mechanisms

- uses: [Memory Hierarchy](../../concepts/memory-hierarchy.md) — the
  bandwidth/latency model behind these choices.
- uses: [KV Layout and Addressing](../kv-cache-state/kv-layout-addressing.md)
  — the paged layout the KV writers target.
- feeds: [GEMM and GEMV](gemm-gemv.md) — tiling and TMA staging.
- feeds: [Kernel Fusion](kernel-fusion.md) — a fused pass is only a win if
  its accesses stay coalesced.
- measured_by: [GPU and Kernel Metrics](../observability/gpu-kernel-metrics.md).
- failure_mode: [Numerical Quality](../quantization/numerical-quality.md) for
  scale-layout mismatches.

## 15. Sources

- vLLM pinned code: `csrc/quantization/vectorization.cuh`,
  `csrc/activation_kernels.cu`, `csrc/cache_kernels.cu`,
  `csrc/layernorm_quant_kernels.cu`, `vllm/v1/worker/gpu/block_table.py`,
  `vllm/model_executor/layers/quantization/utils/fp8_utils.py`,
  `mxfp4_utils.py`, `vllm/_custom_ops.py`.
- SGLang pinned code: `python/sglang/kernels/ops/kvcache/` (`kvcache.py`,
  `shuffle_5d_cache.py`, `copy_pages.py`, `mxfp8_interleave_sf.py`),
  `python/sglang/kernels/ops/memory/` (`memcpy_triton.py`, `page_pack.py`),
  `python/sglang/kernels/ops/quantization/mxfp8_swizzled_triton.py`,
  `python/sglang/kernels/kda_kernels/qwen3x_nvfp4_gemm_sm120.py`.
- Commit URLs are inline in sections 8 and 9.