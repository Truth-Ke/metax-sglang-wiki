---
id: upstream-metax-misc
title: MetaX 平台与模型适配杂项提交（162 条）
type: source-upstream
repo: metax-sglang
commit_count: 162
date_range: 2025-12-03..2026-11-17
commits:
  - 3f6e559d1
  - 4d2cb49e4
  - 95ccb4e93
  - 52b209f99
  - 834538d33
  - fa2589b2f
  - 181eb1c9f
  - 838c8a89a
tags: [source, commit-corpus, platform, model-integration, serving, moe, attention, qwen3.5, minimax-m3, mimo, glm-5.3, cr1, v0522]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/3f6e559d1
  - https://github.com/MetaX-MACA/sglang/commit/4d2cb49e4
  - https://github.com/MetaX-MACA/sglang/commit/95ccb4e93
  - https://github.com/MetaX-MACA/sglang/commit/52b209f99
  - https://github.com/MetaX-MACA/sglang/commit/834538d33
  - https://github.com/MetaX-MACA/sglang/commit/fa2589b2f
  - https://github.com/MetaX-MACA/sglang/commit/181eb1c9f
  - https://github.com/MetaX-MACA/sglang/commit/838c8a89a
---
# MetaX 平台与模型适配杂项提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=misc`） 共 162 个提交，归并 84 族后保留 23 条特性 / 24 个代表 commit、丢弃 138 条；逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=misc`）。

## 保留主线

- **NUMA 自动绑核（0522）**：MACA 的 NUMA 查询走 pymxsml `mxSmlGetNodeAffinity`，把 GPU 亲和节点交给 numactl；pymxsml 缺失时告警并返回空（`python/sglang/srt/utils/numa_utils.py:419`）。`--numa-node` 可显式覆盖。
- **权重加载线程**：`SGLANG_LOAD_MODEL_WORKERS=4`（`python/sglang/srt/environ.py:328`），值 <=0 回退 `None`，走 Python 默认线程数 `min(32, cpu+4)`，不是串行；只覆盖 DeepSeek 两个 loader。
- **IPC 共享内存回退**：multimem all-gather 的 `create_state` 全程 try/except，`multicast_ptr==0` 或异常回退 NCCL，不再抛 “Failed to attach ipc share memory handle”（`python/sglang/srt/distributed/device_communicators/triton_symm_mem_ag.py:531-552`）。
- **mcoplib 算子**：`SGLANG_USE_MCOPLIB=True`（`python/sglang/srt/environ.py:1009`）提供 sgl_kernel/FP8 量化/AWQ dequant；`layernorm.py:49` 无条件 import，未装即 ImportError。
- **GLM-5.3-flash**：`SGLANG_DSA_INDEX_CACHE_TYPE=int8` 按量化自动选 dtype，tilelang sparse attention 按 `shared_memory_per_block` 降 `num_stages/block_I/threads`（`python/sglang/srt/arg_groups/overrides.py:527-543`）；`_kpool_topk_by_row_chunks` 的 RC2 参数变体只在 0522（`dsa_indexer_kpool.py:1300`）。
- **模型适配**：MiMo qkv_proj 反交错为 `[all_Q|all_K|all_V]`（`python/sglang/srt/models/mimo_v2.py:192`）、Qwen3.6 融合 `in_proj_qkvz`+`in_proj_ba`（`python/sglang/srt/models/qwen3_5.py:693-728`）、Qwen3.5 workspace 512MB（`python/sglang/srt/layers/attention/flashinfer_backend.py:410-415`）、Nemotron 透传激活名（`python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:186`）。

## 分支边界

- **只在 0522**：NUMA 自动绑核（cr1 无 MACA 分支）、GLM-5.3-flash 的 `_kpool_topk_by_row_chunks` 参数变体（cr1 `dsa_indexer_kpool.py:1299` 传 `k_u8_or_i8`）。
- 两线都有：`SGLANG_LOAD_MODEL_WORKERS=4`、mcoplib、IPC 回退、MiniMax 适配、Qwen3.6 融合投影、Qwen3.5 workspace 512MB。
- `SGLANG_DSA_INDEX_CACHE_TYPE` 只接受 int8/fp8，与 DSV4 的 `SGLANG_DSV4_INDEX_CACHE_TYPE` 是两套独立变量；`layernorm.py:49` 的 mcoplib 硬依赖在非 MACA 会直接失败。

## 相关页面

- 能力：`topic-maca-platform`、`topic-maca-build`、`topic-maca-serving`。
- 坑：`pitfall-mcoplib-import`；cr1 无 MACA NUMA 绑核分支的机制见 `topic-maca-platform`。
