---
id: upstream-metax-quant
title: MetaX 量化与 KV 相关提交（306 条）
type: source-upstream
repo: metax-sglang
commit_count: 306
date_range: 2026-01-09..2026-11-19
commits:
  - 59281144b
  - daef0f98
  - d4e358d1
  - 33693f17
  - f983c111
  - b69595b8
  - 3fc6088f
  - 525b2f62
tags: [source, commit-corpus, quantization, w4a8, w8a8, fp8, int8, fp4, index-cache, kv-quant]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/59281144b
  - https://github.com/MetaX-MACA/sglang/commit/daef0f98
  - https://github.com/MetaX-MACA/sglang/commit/d4e358d1
  - https://github.com/MetaX-MACA/sglang/commit/33693f17
  - https://github.com/MetaX-MACA/sglang/commit/f983c111
  - https://github.com/MetaX-MACA/sglang/commit/b69595b8
  - https://github.com/MetaX-MACA/sglang/commit/3fc6088f
  - https://github.com/MetaX-MACA/sglang/commit/525b2f62
---
# MetaX 量化与 KV 提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=quant`） 的 306 条沐曦提交，按 26 族归并后保留 20 条（19 个特性，PAE-16943 的两条合为一条）。逐条 triage 与证据在 `data/commit-ledger-metax.tsv`（`primary_topic=quant`）。

## 保留主线

- **W4A8 masked GEMM**：两次 masked GEMM 走 `mctlassEx.MaskedGroupedGEMM`，SBO 时可带 `signal` 与独立 MoE 流；网格覆盖由 `MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS` 控制。
- **DeepEP low_latency**：W8A8 与 W4A8 的 DeepGEMM 路径都要求 masked 专家布局，normal 对 DeepGEMM runner 直接 NotImplementedError；normal 另有未验证的 GroupedGemmRunner 路径。
- **JIT DeepGEMM 自动开启**：MACA + fp8 checkpoint 的 DSV4 由 `arg_groups/deepseek_v4_hook.py:53-62` 置 `SGLANG_ENABLE_JIT_DEEPGEMM=True`，并关闭预编译；用户显式设置优先。
- **索引缓存四格式**：`SGLANG_DSV4_INDEX_CACHE_TYPE` 支持 int8/fp8/fp4/bf16；0522 新增 `dsv4_index_cache_kind()`，非 MACA 的 int8 会解析成 FP4。
- **INT8 主 KV**：DSV4 为 608 B/token；0522 扩到 GLM DSA（656 B/行）与 Kimi-K3（656 B/行 = 528 B nope + 128 B RoPE）。
- **compress plan 的 pinned 生命周期（0522）**：0522 的 `_retain_plan_copy_source` 用 deque + event 把 pin_buffer 保留到 H2D 完成（0522 `compress.py:275-287`，调用点 `:362/:400/:442`，提交 `8675f691f`）；cr1 没有这段保留逻辑，只有调用方的 NamedTuple 引用。
- **Kimi-K3 专属**：W4A8 SiTU、FP4 W4A16、TP 切分开关只在 0522。

## 分支边界

cr1 与 0522 互不为祖先。GLM/Kimi INT8 KV、`SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT`、Engram Hadamard 旋转、compress plan 的 pinned 生命周期处理只在 0522；`MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS` 只在 cr1；int4 W4A8 normal 两线同改动（cr1 `5d064898` / 0522 `bff4f5130`，同 Change-Id）。

## 相关页面

- 能力与开关：`topic-maca-quant`、`topic-maca-kv-memory`。
- 坑：`pitfall-int8-kv-not-smaller`。
