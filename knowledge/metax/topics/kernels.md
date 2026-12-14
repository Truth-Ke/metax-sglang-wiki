---
id: topic-maca-kernels
title: MACA 内核/算子约束（框架可见）
type: topic
scope:
  knowledge: metax
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [architecture, maca, wave64, pdl, jit, aot, triton, tilelang, mctlassex, deepgemm, mcoplib, cr1, v0522]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-platform, topic-maca-build, topic-maca-differences, hw-c500, hw-c550, hw-c600u]
sources: [src-metax-docs, doc-main-guide, upstream-metax-build, upstream-metax-misc]
---

# MACA 内核/算子约束（框架可见）

MACA 的 warp 是 64 线程、没有 PTX/NVRTC；JIT PDL 在本 fork 恒关，AOT PDL 要求 SM≥90，MACA SM8.0 不满足。这些差异决定哪些 upstream 后端不可用、哪些参数被平台改写、哪些开关会改变框架可见行为。kernel 内部实现不在本 wiki 范围。

## 平台约束

- **64-lane warp**：按 32-lane ballot 写的 kernel 在 MACA 上要显式只使用 32 线程，或改用 64 位掩码。cr1 的 MiniMax decode topk 落 32-lane 通用分支，0522 才补 `__MACACC__` 64-lane（cr1 `kernels/jit/csrc/minimax/minimax_decode_topk.cuh:600-621`；0522 `:615-629`）；cr1 在 MACA 上是否与 0522 等价，待验证。
- **无 PTX/NVRTC**：TMA、wgmma、cluster、FA3/FA4、Marlin 等 PTX 级特性不可用，MACA 只能按 sm_80 预编译（指南 §1.2）。
- **PDL**：JIT 的 PDL 在非 ROCm 分支恒关（`python/sglang/kernels/jit/include/sgl_kernel/utils.cuh:464-477`）；AOT 的 `TRTLLM_ENABLE_PDL` 要求 SM≥90（`python/sglang/kernels/aot/include/utils.h:285-295`），MACA SM8.0 不满足。不要按上游 PDL 依赖写时序；MACA 上 PDL 关闭的性能影响未测。
- **shared memory**：C500x/C588 有 64 KiB block 上限；tilelang DSA 按 `shared_memory_per_block` 降 `num_stages`/`block_I`/`threads`，必要时降 `head_tile`（`python/sglang/kernels/ops/attention/dsa/tilelang_kernel.py:283-288`、`:313-318`）。这是框架选择后端与参数的依据。
- **Triton**：MetaX Triton 只接受 `num_warps` ∈ {2,4,8,16}（指南 §1.2）；bitmask kernel 封顶 16（`python/sglang/kernels/ops/grammar/bitmask_ops.py:139`）。
- **mcoplib**：layernorm 无条件 import `mcoplib`，镜像缺包即 ImportError（`python/sglang/srt/layers/layernorm.py:49-51`）；见 `pitfall-mcoplib-import`。

## mctlassEx 接口（框架可见）

- DeepGEMM wrapper 在 MACA 上优先 `backend="mctlassEx"`，导入失败才退 `"torch_bf16"`（`python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:55-62`）。
- W4A8 masked 路径要求 MACA + SiLU（`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:505-520`）；0522 把激活扩到 SiLU/SiTU（0522 tip 的 `deep_gemm.py:518-521`）。
- down-GEMM 的 `num_blocks` 取 `MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS`，≤0 时用运行时 SM 数（`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:594-600`；env 定义 `python/sglang/srt/environ.py:750-752`）。
- 融合 MoE 的 mctlassEx Python API 由 `ENABLE_MCTLASS_FUSED_MOE_PYTHON_API`（默认 `"1"`）与 `is_maca()` 共同门控（`python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:163-171`）。
- mctlassEx 扩展的 kwarg（`signal`/`single_batch_overlap`/`num_blocks`/`backend`/`workers_per_sm`）是 MetaX 私有接口，上游 DeepGEMM 不接受；调用上游 API 时不能带（dev-differences §4.4）。

## 迁移检查

1. 选后端前先确认该后端是否依赖 PTX 级特性；依赖者（FA3/FA4、Marlin、TMA/wgmma）在 MACA 不可用。
2. 涉及 32-lane ballot 的 kernel 要么显式 32 线程，要么按 64-lane 改写并验证等价性。
3. 不依赖 PDL 时序；MACA 上 JIT 与 AOT 都恒关。
4. tilelang/Triton 先按 64KB shared 与 `num_warps<=16` 估算资源。
5. 调用 mctlassEx 扩展 kwarg 前确认目标分支与包版本；上游 API 不接受它们。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md), [metax/commit-build](../../../sources/metax/commit-build.md), [metax/commit-misc](../../../sources/metax/commit-misc.md)
<!-- commit-provenance:end -->
