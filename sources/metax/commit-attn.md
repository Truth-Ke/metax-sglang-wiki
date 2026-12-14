---
id: upstream-metax-attn
title: MetaX attention 与 indexer 提交（226 条）
type: source-upstream
repo: metax-sglang
commit_count: 226
date_range: 2025-12-09..2026-11-19
commits:
  - b1872104f
  - 3361055c2
  - d3f50a841
  - 0a8c95c0e
  - d36ddab96
  - 070d4a2c7
  - 910943f58
  - a5e977148
tags: [source, commit-corpus, attention, kv-cache, index-cache, cr1, v0522, deepseek-v4, deepseek-v41, minimax-m3, glm-5.3, flashmla, tilelang, mctlassex]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/b1872104f
  - https://github.com/MetaX-MACA/sglang/commit/3361055c2
  - https://github.com/MetaX-MACA/sglang/commit/d3f50a841
  - https://github.com/MetaX-MACA/sglang/commit/0a8c95c0e
  - https://github.com/MetaX-MACA/sglang/commit/d36ddab96
  - https://github.com/MetaX-MACA/sglang/commit/070d4a2c7
  - https://github.com/MetaX-MACA/sglang/commit/910943f58
  - https://github.com/MetaX-MACA/sglang/commit/a5e977148
---
# MetaX attention 与 indexer 提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=attn`） 的 226 条沐曦提交按 subject 归并后保留 10 族 / 10 条、丢弃 216 条；逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=attn`）。

## 保留主线

- **DSV4 四个 MX 开关**：paged topk 走 `sgl_kernel.topk_transform_v1`，mHC pre/post 走 TileLang/mcoplib，BF16 sparse prefill 走 flash MLA v2；`MX_OPT_TOPK_TRANSFORM`、`MX_OPT_MHC_PRE`、`MX_OPT_MHC_POST`、`MX_OPT_DSV4_PREFILL_ATTN` 默认 True（`python/sglang/srt/environ.py:755-758`）。
- **DSA/sparse 默认后端**：MACA 未显式指定时 `prefill=flashmla_sparse`、`decode=flashmla_kv`（`python/sglang/srt/arg_groups/overrides.py:720-730`）；索引缓存 dtype 由 `MX_NSA_INDEXER_CACHE_DTYPE=int8` 控制（`python/sglang/srt/environ.py:1797`）。
- **PP scattered proxy**：`--enable-attn-tp-input-scattered` 下 proxy 保持 rank-local，接收端按 `__msg_type__` 选 all-gather 组（`python/sglang/srt/distributed/parallel_state.py:1874-1881`）。
- **DSV4 DP attention**：idle/pad 批次跳过 attention，eagle TP 广播移出 spec 分支；`SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION=False`（`python/sglang/srt/environ.py:1461`）。
- **index cache kind（0522）**：`SGLANG_DSV4_INDEX_CACHE_TYPE=int8`（0522 `environ.py:1721`），统一 FP4/FP8/INT8 slot 字节与 buffer dtype；v41 indexer 默认 DeepGEMM（`SGLANG_DSV41_FORCE_DEEPGEMM_INDEXER=True`）。
- **MiniMax-M3 sparse decode（0522）**：C++ topk 走 64-lane 分支，Triton decode 用 `SUB_K` 分块（`python/sglang/kernels/jit/csrc/minimax/minimax_decode_topk.cuh:615-628`）。

## 分支边界

- **两线同实现**：DSA 默认 backend（0522 `arg_groups/overrides.py:750-754` 同样按 is_maca 设默认）、PP scattered、tilelang 128 线程对齐（0522 有同 patch-id 副本 `06b214d85`/`e8978a7e6`）。
- **只在 0522**：`DSV4IndexCacheKind`（cr1 无 `index_cache_kind.py`）、v41 indexer DeepGEMM、PCP tail_layer、MiniMax-M3 64-lane decode。
- `SGLANG_OPT_USE_TOPK_V2` 两分支都有且 `environ.py` 默认 False；0522 仅对 `deepseek_v41` 自动置 True，不是分支独占。cr1 无 `has_dense_int8_indexer`、无 `_cp_late_layer_tail`；四个 `MX_OPT_*` 两条分支都有且默认 True（cr1 `environ.py:755-758`、0522 `:751-754`）。

## 相关页面

- 能力：`topic-maca-attention`、`topic-maca-kv-memory`、`topic-maca-moe`。
- 坑：`pitfall-mcoplib-import`。
