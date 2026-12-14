---
id: upstream-metax-build
title: MetaX 构建与工具链提交（108 条）
type: source-upstream
repo: metax-sglang
commit_count: 108
date_range: 2026-01-06..2026-11-24
commits:
  - 5e6ce8f91
  - 009f47740
  - cf79ee12d
  - 324db46da
  - ac489a7d8
  - e65892365
  - 9d9913570
  - 37a96e72a
  - 6638209ce
  - 4419b1151
tags: [source, commit-corpus, build, platform, compatibility, cr1, v0522, maca, jit, aot]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91
  - https://github.com/MetaX-MACA/sglang/commit/009f47740
  - https://github.com/MetaX-MACA/sglang/commit/cf79ee12d
  - https://github.com/MetaX-MACA/sglang/commit/324db46da
  - https://github.com/MetaX-MACA/sglang/commit/ac489a7d8
  - https://github.com/MetaX-MACA/sglang/commit/e65892365
  - https://github.com/MetaX-MACA/sglang/commit/9d9913570
  - https://github.com/MetaX-MACA/sglang/commit/37a96e72a
  - https://github.com/MetaX-MACA/sglang/commit/6638209ce
  - https://github.com/MetaX-MACA/sglang/commit/4419b1151
---
# MetaX 构建与工具链提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=build`） 的 108 条沐曦提交归并 32 族后保留 7 条、丢弃 101 条；AOT、FlashMLA、FlashInfer workspace 三个构建提交分在 quant/misc 簇，不计入本表。

## 保留主线

- **rust + torch 2.10（cr1 独占）**：build-system 改为 `torch>=2.9`（`python/pyproject.toml:6`），Rust 门限 `_MIN_SUPPORTED_TORCH=(2,9)`（`python/sglang/srt/rust_extensions/torch_build.py:15-16`），`tch=0.23`（`rust/sglang-radix-tree/Cargo.toml:27`）。
- **MACA 依赖基线**：依赖表改为镜像供算子库；两分支的 `[project].dependencies` 都不直接声明 torch，cr1 的 build-system 改为 `torch>=2.9`；版本串固定为 `{ver}+{commit}-maca{MACA_AI_VERSION}`（`python/sglang/_build_version.py:22-29`）。
- **Rust 扩展构建**：`SGLANG_BUILD_RUST_EXTS` 控制全建、裁剪或 `none`（`python/setup.py:188-210`）；`CXXFLAGS` 必须含 `-DUSE_MACA -I/opt/maca/include`。
- **SBO 派发开关**：`MX_ENABLE_SBO_OVERLAP_DISPATCH=False`（`python/sglang/srt/environ.py:748`），只额外打开 dispatch 重叠，原 SBO 开关保留。
- **启动上限与 QK-norm**：bitmask `num_warps` 封顶 16（`python/sglang/kernels/ops/grammar/bitmask_ops.py:139`），`OVERLAP_QK_NORM=False`（`python/sglang/srt/environ.py:1010`）。
- **平台与 dense RS**：`is_maca` 进入 runtime_context 平台探针（`python/sglang/srt/runtime_context.py:1822`）；`MX_DISABLE_DENSE_REDUCE_SCATTER=False`（`python/sglang/srt/environ.py:917`）。

## 分支边界

- **只在 cr1**：torch 2.10 支持（tch 0.23、门限 2.9）；0522 仍 `torch==2.14.1`、`tch=0.24`、门限 2.11，不支持 2.10。
- 两线共享依赖表改写、torchcodec 0.15.0 与 SBO 派发开关；第 8/9/10 条代表 commit（`37a96e72a`/`6638209ce`/`4419b1151`）来自 0.5.19，第 5/6/7 条（`ac489a7d8`/`e65892365`/`9d9913570`）是 pinned cr1/0522 提交。
- 打包必须 `--no-build-isolation`，否则会从 PyPI 拉 CUDA torch；Rust 扩展的 `CXXFLAGS` 需手工带 `-DUSE_MACA -I/opt/maca/include`，AOT 的 `-DUSE_MACA=1` 写死在 `kernels/aot/setup.py:89`；平台判定仍看 `"metax" in torch.__version__`。

## 相关页面

- 能力：`topic-maca-build`、`topic-maca-platform`、`topic-maca-differences`。
- 坑：wheel build isolation、CXXFLAGS 指向 MACA 工具链、torch 版本探测三类构建问题的机制见 `topic-maca-build` 与 `topic-maca-deploy-checklist`；本 wiki 未为它们单列 pitfall 页。
