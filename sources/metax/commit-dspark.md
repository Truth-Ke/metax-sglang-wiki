---
id: upstream-metax-dspark
title: MetaX DSpark 投机解码提交（102 条）
type: source-upstream
repo: metax-sglang
commit_count: 102
date_range: 2026-01-13..2026-11-06
commits:
  - fdbcacdaa
  - 9dc8955d4
  - c1d26f997
  - e4b91c9a5
  - 2777c043d
  - 3753f88ed
  - 73391c9e8
  - d5edf55f9
tags: [source, commit-corpus, speculative, dspark, hicache, moe, deepep, pd-disaggregation, cr1, v0522, deepseek-v4, deepseek-v4-flash]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/fdbcacdaa
  - https://github.com/MetaX-MACA/sglang/commit/9dc8955d4
  - https://github.com/MetaX-MACA/sglang/commit/c1d26f997
  - https://github.com/MetaX-MACA/sglang/commit/e4b91c9a5
  - https://github.com/MetaX-MACA/sglang/commit/2777c043d
  - https://github.com/MetaX-MACA/sglang/commit/3753f88ed
  - https://github.com/MetaX-MACA/sglang/commit/73391c9e8
  - https://github.com/MetaX-MACA/sglang/commit/d5edf55f9
---
# MetaX DSpark 投机解码提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=dspark`） 共 102 个提交，归并 26 族后保留 7 条、丢弃 95 条；7 个功能族在 0522 上有同名副本且 patch-id 一致。逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=dspark`）。

## 保留主线

- **PD ring 对齐**：prefill 不加载 draft，但 c4/c128/SWA ring 必须与 decode 端同形；`SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` 默认 5，必须等于 decode 的 `--speculative-num-draft-tokens`（γ+1），设 0 关闭（`python/sglang/srt/environ.py:727-734`、`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:92-133`）。
- **DSpark + DeepEP**：draft 构建、backend 初始化、propose、idle 参与都在 `speculative_moe_backend_context()` / `speculative_moe_a2a_backend_context()` 内（`python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py:452-458`）；draft 默认继承 target 的 A2A 后端，`deepep_v2` 在 hook 里被拒绝（`python/sglang/srt/arg_groups/moe_hook.py:548-562`）。
- **online C128**：`SGLANG_OPT_USE_ONLINE_COMPRESS` 与 `SGLANG_EXPERIMENTAL_ONLINE_C128_DSPARK` 均默认 False；投机下 ring_size=1，`--speculative-dspark-block-size` 必须 ≤7（verify 上限 8，`python/sglang/srt/model_executor/pool_configurator.py:1292-1305`）。
- **量化 draft 词表**：`SGLANG_DSPARK_SEPARATE_EMBED_AND_LMHEAD=False`（`python/sglang/srt/environ.py:553` 与 `:556` 各重复定义一条），QuaRot/W4A8 checkpoint 必须开；权重按 checkpoint owner stage 取，`*.scale` 映射成 `weight_scale_inv`（`python/sglang/srt/models/deepseek_v4_dspark.py:1186-1211`）。
- **HiSparse DSpark 传输**：C4 页固定 64 槽，BF16 行 1024B、FP8 行 584B；verify 时绑定压缩边界、接受前缀备份到 host 并提升为持久项（`python/sglang/kernels/ops/kvcache/hisparse.py:596-746`）。需 `--enable-hisparse`、`--page-size 256`、`--speculative-eagle-topk 1`。
- **W4A8 与 attn_tp**：W4A8 的 DeepGEMM 路径走 masked 专家布局并要求 `--deepep-mode low_latency`（normal 另有未验证的 GroupedGemmRunner 路径）；MoE draft 允许 attn_tp>1，MLP 用 `is_replicated` 判断 replicated 分支（`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:411-419`、`python/sglang/srt/models/deepseek_v2.py:347`）。

## 分支边界

- 7 条保留都在 cr1；0522 有同名 7 对副本，patch-id 一致，仅搬运。
- `SGLANG_DSPARK_SEPARATE_EMBED_AND_LMHEAD` 在 cr1 重复定义两条（`:553` 与 `:556`），0522 只有一条；回移时删前者。
- `deepep_v2` 不能作 draft 后端，显式 `--speculative-moe-a2a-backend` 必须与 target 相同；DP 下还需 `--enable-dp-lm-head`。

## 相关页面

- 能力：`topic-maca-spec`、`topic-maca-pd-hicache`、`topic-maca-moe`。
- 坑：`pitfall-pd-swa-mismatch`、`pitfall-dspark-deepep-v2`；重复 env 定义与 W4A8 normal 模式的机制见 `topic-maca-spec` 与 `cap-w4a8-ll`。
