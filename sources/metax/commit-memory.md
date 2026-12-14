---
id: upstream-metax-memory
title: MetaX KV 与显存提交（48 条）
type: source-upstream
repo: metax-sglang
commit_count: 48
date_range: 2026-05-13..2026-11-09
commits:
  - d189813b4
  - b32f77b10
  - 4769b10ea
  - 3824359c3
  - 88efa0ba9
  - d955f83db
  - 490809be6
  - 5a1d4e8f5
tags: [source, commit-corpus, kv-cache, hicache, pd-disaggregation, attention, cr1, v0522, deepseek-v41]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/d189813b4
  - https://github.com/MetaX-MACA/sglang/commit/b32f77b10
  - https://github.com/MetaX-MACA/sglang/commit/4769b10ea
  - https://github.com/MetaX-MACA/sglang/commit/3824359c3
  - https://github.com/MetaX-MACA/sglang/commit/88efa0ba9
  - https://github.com/MetaX-MACA/sglang/commit/d955f83db
  - https://github.com/MetaX-MACA/sglang/commit/490809be6
  - https://github.com/MetaX-MACA/sglang/commit/5a1d4e8f5
---
# MetaX KV 与显存提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=memory`） 共 48 个提交，归并 16 族后保留 5 条（6 commit）+ 2 条跨簇复核、丢弃 42 条；逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=memory`）。

## 保留主线

- **Engram host table**：`SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=False`、layout 默认 `shared`（`python/sglang/srt/environ.py:1654`、`:1661`）；cr1 在 MACA 用 `torch.empty(..., pin_memory=True)` 且每 rank 一份整表（`python/sglang/srt/layers/engram.py:678-680`），v22 走 mmap + `cudaHostRegister` + `cudaHostGetDevicePointer`（`python/sglang/srt/layers/engram.py:634-666`，更精确的注册/映射落点 `:686-717`）。
- **DP-attention idle/pad 截断**：低 ratio compressor/indexer 只跑 live token 前缀，`x/q_lora/positions` 截到 `sum(extend_seq_lens_cpu)`，尾部 pad 行由既有 mask 丢弃（`python/sglang/srt/layers/attention/deepseek_v4_backend.py:3352-3369`）。
- **fallback KV 写串行化**：删除 capture 期 `alt_stream` 的 K/V 分流域写，统一 `k_cache[indices]=k; v_cache[indices]=v` 顺序写（`python/sglang/srt/mem_cache/memory_pool.py:162-208`）。
- **主 KV dtype 几何**：fp8_e4m3 584B、int8 608B、bf16 1024B/token；前两者按 576B 对齐页，bf16 不按 576B 对齐（`python/sglang/kernels/ops/attention/dsv4/kv_layout.py:30-114`）。
- **index cache 行宽**：132B=int8/fp8、256B=bf16、68B=fp4（仅 V4.1）；bf16 与 FP4 indexer 互斥（`python/sglang/srt/mem_cache/deepseek_v4_memory_pool.py:57-63`）。

## 分支边界

- **只在 0522**：encoder SWA bounded replay 的 bf16 KV（88efa0ba，`python/sglang/srt/mem_cache/dsv41_request_window.py:126-153`）与 decoder replay 的 PCP（d955f83d，`python/sglang/srt/layers/attention/deepseek_v4_backend.py:1208-1228`）；cr1 无 `global_rows`/`cp_extend_indices`，bf16 encoder replay 只在 0522。
- **只在 cr1**：Engram 的 MACA pinned 回退（d189813b）——`shared` 仍每 rank 一整张表，主机内存随 TP 线性放大；v22 的 `shared` 是全 TP 共用一份 memfd。
- 4769b10e（#40424）与 3824359c（fallback 写）在 cr1 与 v22 各有一份 cherry-pick；v22 的现行 Engram 方案是 mmap（2de5436e0，不在这 48 条内）。

## 相关页面

- 能力：`topic-maca-kv-memory`、`topic-maca-pd-hicache`、`topic-maca-attention`。
- 坑：`pitfall-int8-kv-not-smaller`、`pitfall-engram-shared-host-mem`。
