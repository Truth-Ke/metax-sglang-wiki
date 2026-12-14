---
id: topic-maca-platform
title: MACA 平台判定：is_maca / is_cuda / runtime_context
type: topic
scope:
  knowledge: metax
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [platform, architecture, maca, compatibility, cr1, v0522]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-build, topic-maca-kernels, topic-maca-differences, hw-c500, hw-c550, hw-c600u]
sources: [src-metax-docs, doc-main-guide, upstream-metax-build]
---

# MACA 平台判定：is_maca / is_cuda / runtime_context

结论：MACA 上 `is_cuda()` 为真、`is_hip()` 为假，唯一能识别沐曦的判据是 `is_maca()`；而它的本体是 `torch.__version__` 里的 `"metax"` 子串，不是设备查询。平台分支在 cr1 与 0522 语义相同，但行号不同（本页按 cr1 tip）。

## is_cuda() 在 MACA 上为真

- `is_cuda()` 只检查 `torch.cuda.is_available() and torch.version.cuda is not None`（`python/sglang/srt/utils/common.py:156-158`），`is_cuda_alike()` 再并上 `is_hip()`（`:161-163`）。MACA 的 torch 暴露 `version.cuda=11.6`，两条都成立。
- 后果：所有 `_is_cuda` 门控在 MACA 上是打开的。例如 MiniMax TP QKNorm 的启用条件是 `world_size > 1 and _is_cuda and use_fused_norm`（`use_fused_norm` 读 `SGLANG_USE_FUSED_PARALLEL_QKNORM`；`python/sglang/srt/models/minimax_m2.py:408-411`，`_is_cuda` 定义在 `:108`），不能把 `is_cuda` 当“仅 NVIDIA”。

## is_maca() 的判据是版本串

- 定义只有一行：`"metax" in torch.__version__`（`python/sglang/srt/utils/common.py:187-188`）。
- 同一判据在本仓有三份拷贝：srt 侧（`python/sglang/srt/utils/common.py:187-188`）、JIT 侧 `is_maca_runtime()`（`python/sglang/kernels/jit/utils/common.py:64-66`）、多模态侧 `Platform.is_maca`（`python/sglang/multimodal_gen/runtime/platforms/interface.py:277-279`）。
- 风险：自编/改名 torch 版本串会让整条 MACA 分支静默失效，即使设备确实是沐曦卡；排查先打印 `torch.__version__`。

## runtime_context 的平台探针

- `_PLATFORM_PROBES` 把 `is_maca` 注册成平台事实（`python/sglang/srt/runtime_context.py:1816-1830`），`PlatformContext.__getattr__` 按名字回落到 `utils.common` 的探针（`:1855-1867`），`get_platform()` 返回进程单例（`:1896`）。
- 探针可被 scoped override 覆盖，用于单测/模拟（`python/sglang/srt/runtime_context.py:1876-1946`，入口 `override_platform`）。
- 新代码应读 `get_platform().is_maca`：DSV4 hook 就是这样做的（`python/sglang/srt/arg_groups/deepseek_v4_hook.py:53`）。直接 `is_maca()` 会绕过 override。

## import-time 分流：同一进程不能切平台

- 索引器在模块导入时定型：`_is_maca = is_maca()` 后直接选 `fp4_indexer_maca` 或通用实现（`python/sglang/srt/layers/attention/dsv4/v41_indexer/scoring.py:14-18`）。
- 量化注册表按平台裁剪：非 MACA 才导入 mxfp4/nvfp4/quark 等 Config（`python/sglang/srt/layers/quantization/__init__.py:56-63`）。
- DeepGEMM 开关也在模块加载时缓存（`python/sglang/srt/layers/deep_gemm_wrapper/configurer.py:16-20`）；同类模块级常量还有 `models/deepseek_v2.py:241`、`models/deepseek_common/attention_forward_methods/forward_mla.py:75`、`layers/engram.py:65`。
- 这些常量不经过 `runtime_context`，`override_platform` 改不到；单测需 monkeypatch `is_maca` 或重新导入模块。

## 设备名白名单：SBO 的 C550/C500 限制

- SBO combine-down-GEMM 双流重叠在非 Blackwell 路径检查 `torch.cuda.get_device_name(0)` 必须是 `("MetaX C550", "MetaX C500")`，否则 `raise ValueError("Current sbo only support C550/C500")`（`python/sglang/srt/batch_overlap/single_batch_overlap.py:118-124`）。
- 检查在 `compute_overlap_args()` 里（`python/sglang/srt/batch_overlap/single_batch_overlap.py:81` 起，`:115-124`），首次 forward 走到该路径才触发，不是启动期；C600U、OAM、vGPU 的设备名未进白名单，需实测（推断，待验证），未确认前应关闭该重叠。
- 该白名单是设备名字符串，不是 `is_maca()`；改卡型/驱动显示名都会影响判定。

## 可见性变量不是平台判定

- sglang 侧主要用 `CUDA_VISIBLE_DEVICES`，MACA 运行时同时认 `MACA_VISIBLE_DEVICES`（指南 §9.2 对照表）。两者只改变进程可见的卡集合。
- 可见性变量不改 `torch.__version__`，因此不会把 `is_maca()` 打开或关掉；不要用“设了 MACA_VISIBLE_DEVICES”当作平台判据。

## 判定检查清单

1. 启动前确认 `torch.__version__` 含 `metax`，否则一切 `is_maca()` 分支都不会走。
2. 不要用 `is_cuda()`/`torch.version.cuda` 推断 NVIDIA；MACA 两者都为真。
3. 模块级 `_is_maca` 常量只反映导入时状态；测试里切换平台必须在导入前 monkeypatch `is_maca` 或重载相关模块。`override_platform` 只对 `get_platform()` 的读者生效，改不到这些模块级常量。
4. 用 SBO 前打印 `torch.cuda.get_device_name(0)`，对照 C550/C500 白名单；C600U 待验证。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md), [metax/commit-build](../../../sources/metax/commit-build.md)
<!-- commit-provenance:end -->
