---
id: topic-maca-overview
title: MetaX MACA sglang 总览与分支基线
type: topic
scope:
  knowledge: branch
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [architecture, maca, cr1, v0522, branch-split, compatibility]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-differences, topic-maca-build, topic-maca-platform, topic-maca-deploy-checklist]
sources: [upstream-metax-build, upstream-metax-attn, upstream-metax-quant, upstream-metax-misc, src-metax-docs]
capability_ids: [cap-jit-deepgemm, cap-index-cache, cap-pd-peer-draft]
---

# MetaX MACA sglang 总览与分支基线

本 wiki 只描述 `MetaX-MACA/sglang` 在当前最佳状态下的实现、差异、坑与验证方法。主线是 `release/v0.5.22-cr1`（下称 cr1，HEAD `5e6ce8f9`），并标注 `release/v0.5.22`（下称 0522，`dab23465`）的分叉能力。

## 两条分支不是父子关系

- cr1 与 0522 互不为祖先，**cr1 不是 0522 的超集**。部署前先确认目标分支是否包含某能力。
- 只在 0522：GLM DSA / Kimi-K3 INT8 KV、`SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT`、Engram Hadamard 旋转、compress plan 的 pinned 生命周期修复（`compress.py:275-287`，见 `upstream-metax-quant`）、`dsv4_index_cache_kind()`、K3 TP 切分。
- 只在 cr1：rust + torch 2.10（build-system `torch>=2.9`、tch 0.23）、`MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS`、HiCache MACA host-register 重定向/标记。四个 DSV4 `MX_OPT_*` 两分支默认 True；JIT DeepGEMM 的 env 默认 False，MACA + fp8 checkpoint 由 hook 自动置 True（cr1 任意 fp8 关预编译；0522 仅 `deepseek_v41` 关预编译并开 TOPK_V2）。
- 详细差异见 `topic-maca-differences`。

## 阅读路径

1. 硬件与平台：`hw-c500`、`hw-c550`、`topic-maca-platform`。
2. 部署前：`topic-maca-build`、`topic-maca-deploy-checklist`。
3. 按子系统：`topic-maca-attention`、`topic-maca-kv-memory`、`topic-maca-quant`、`topic-maca-moe`、`topic-maca-spec`、`topic-maca-pd-hicache`、`topic-maca-serving`、`topic-maca-distributed`。
4. 按症状：`queries/by-symptom.md`，或直接查 `pitfall-*`。

## 证据口径

- 代码结论都带 `file:line`，行号按所写分支的 tip 取得；未跑 GPU 的结论标“待验证”。
- 提交层面的证据在 `sources/metax/commit-*.md`；全量 1,522 条台账在 `data/metax_commits.tsv` 与 `data/commit-ledger-metax.tsv`。
- 性能数字只来自提交说明或注释时会保留原始口径，不当作实测。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Source pages: [metax/commit-build](../../../sources/metax/commit-build.md), [metax/commit-attn](../../../sources/metax/commit-attn.md), [metax/commit-quant](../../../sources/metax/commit-quant.md), [metax/commit-misc](../../../sources/metax/commit-misc.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md)
<!-- commit-provenance:end -->
