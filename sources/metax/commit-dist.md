---
id: upstream-metax-dist
title: MetaX 分布式与通信提交（227 条）
type: source-upstream
repo: metax-sglang
commit_count: 227
date_range: 2025-12-22..2026-11-20
commits:
  - 189f9b8c0
  - 9bb90490
  - d1c35bee3
  - d8ee0228a
tags: [source, commit-corpus, distributed, tp, dp, ep, deepep, cr1, v0522, maca]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/189f9b8c0
  - https://github.com/MetaX-MACA/sglang/commit/9bb90490
  - https://github.com/MetaX-MACA/sglang/commit/d1c35bee3
  - https://github.com/MetaX-MACA/sglang/commit/d8ee0228a
---
# MetaX 分布式与通信提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=dist`） 共 227 行，归并 46 族后保留 2 行 / 2 族；DeepEP 包选择一族由 cr1 跨簇提交承载（本簇 0 行），其余 225 行丢弃。逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=dist`）。

## 保留主线

- **MiniMax TP QKNorm 融合**：每 rank 的 Q/K RMSNorm 方差用自定义 all-reduce 一次完成归约与归一化，kernel 为 `python/sglang/kernels/jit/csrc/distributed/tp_qknorm.cuh`，warp 宽度走 `device::kWarpThreads`。
- **开关与启用条件**：`SGLANG_USE_FUSED_PARALLEL_QKNORM`（裸 env，未登记 `environ.py`，默认关）；只在 `world_size > 1`、`is_cuda()` 为真且 `CustomAllReduceV2` 未 disabled 时启用（`python/sglang/srt/models/minimax_m2.py:408-455`）。
- **Prefill delayer token 水位**：`--enable-prefill-delayer` 默认 False，`--prefill-delayer-token-usage-low-watermark` 默认 None，`--prefill-delayer-max-delay-passes=30`、`--prefill-delayer-max-delay-ms` 为 None 时代码内 5000ms 兜底（`python/sglang/srt/managers/prefill_delayer.py:92-94`）。
- **TP 同步六字段**：每轮把 prefillable、token_watermark_force_allow、running_batch、max_prefill_bs、waiting_queue_len、queue_timeout_expired all-gather 到 TP 组，取各 DP 组 TP0 行统一决策（`python/sglang/srt/managers/prefill_delayer.py:354-381`）；改走 NCCL 需 `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1`（`python/sglang/srt/environ.py:669`）。
- **DeepEP 包选择与线格式**：`check_deepep_package()` 按 distribution 元数据优先选 mxmesh，否则 `deep_ep`；LL 在无 `input_global_scale` 时强制 FP8，normal 走 permute + int8 GEMM（`python/sglang/srt/layers/moe/token_dispatcher/deepep.py:90-102`、`python/sglang/srt/layers/moe/ep_moe/layer.py:458-501`）。`SGLANG_DEEPEP_BF16_DISPATCH=False`（`python/sglang/srt/environ.py:1335`）。

## 分支边界

- 219 行全部落在 0.5.7~0.5.21；cr1/0522 只保留 189f9b8c 与 9bb90490 的机制，DeepEP 两族由 cr1 的 d1c35bee/d8ee0228 承载。
- **两线均无实现**：lm-head-tp、DPLB shortest_queue、`MX_SGLANG_OPT_MQA_CHUNK`、`MX_KPOOL_TOPK_TRANSFORM`、NCCL 高优先级流、device-order 工具、minilb `/get_model_info`。
- MACA 上 `is_cuda()` 为真，`SGLANG_USE_FUSED_PARALLEL_QKNORM` 的 `_is_cuda` 分支会打开，不能把 `is_cuda` 当“仅 NVIDIA”。
- DP-attention 下 delayer 的 buffer 是 DP-major 布局，`tp0_info = buffer[:,0,:]` 依赖 rank 排布，改并行拓扑时最易错。

## 相关页面

- 能力：`topic-maca-distributed`、`topic-maca-moe`、`topic-maca-serving`。
- 坑：MACA 上 `is_cuda()` 为真的机制见 `topic-maca-platform`；prefill delayer 的 TP 同步见 `topic-maca-serving`；DeepEP 包选择见 `topic-maca-distributed`。
