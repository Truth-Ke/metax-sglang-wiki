---
id: upstream-metax-pd
title: MetaX PD 分离与 HiCache 提交（113 条）
type: source-upstream
repo: metax-sglang
commit_count: 113
date_range: 2026-01-06..2026-11-19
commits:
  - 290a420cd
  - bcbd6c8d1
  - 6259d9a79
  - 20bdafc5c
  - ee04d6afd
  - 42beb0b63
  - 08b6a2943
  - 507b004cb
tags: [source, commit-corpus, pd-disaggregation, hicache, reliability, crash, data-corruption, cr1, v0522, maca]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/290a420cd
  - https://github.com/MetaX-MACA/sglang/commit/bcbd6c8d1
  - https://github.com/MetaX-MACA/sglang/commit/6259d9a79
  - https://github.com/MetaX-MACA/sglang/commit/20bdafc5c
  - https://github.com/MetaX-MACA/sglang/commit/ee04d6afd
  - https://github.com/MetaX-MACA/sglang/commit/42beb0b63
  - https://github.com/MetaX-MACA/sglang/commit/08b6a2943
  - https://github.com/MetaX-MACA/sglang/commit/507b004cb
---
# MetaX PD 分离与 HiCache 提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=pd`） 共 113 个提交，归并 9 族（7 族保留 + 2 族判为 cr1 无实现）后保留 7 条、丢弃 106 条；逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=pd`）。

## 保留主线

- **MACA HiCache memory IO**：`SGL_HICACHE_USE_PORTABLE_MEMORY_OPS` 让 load/store 退回原生向量（`python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh:227-229`）；新增 JIT `memory.get_device_accessible_ptr` 用 `cudaHostGetDevicePointer` 解析注册内存的 host VA（`python/sglang/kernels/ops/memory/host_pointer.py:9-24`）。
- **语法缓存 LRU**：编译后语法对象进 `OrderedDict`，命中 `move_to_end`，超限淘汰最旧；`SGLANG_GRAMMAR_CACHE_MAX_ENTRIES=64`（`<=0` 取消上限，退回无界缓存，不是关闭缓存；`python/sglang/srt/constrained/base_grammar_backend.py:210-221`）。
- **Mooncake orphan room**：`SGLANG_DISAGGREGATION_ROOM_TTL=60`、`SGLANG_DISAGGREGATION_ORPHAN_ROOM_TTL=600`、`SGLANG_DISAGGREGATION_MAX_PENDING_ROOMS=4096`；超限拒绝新房间并打 warning（`python/sglang/srt/disaggregation/mooncake/conn.py:2886-2962`）。
- **PD+PP bootstrap 共识**：PP 各 rank 对 bootstrap/prealloc 做有序不可变决策并 exactly-once 应用；cr1 用 `check_status_pp_consensus()` 跨 PP rank 取 min（`python/sglang/srt/disaggregation/common/conn.py:555-559`、`python/sglang/srt/managers/scheduler_pp_mixin.py:636-660`）。
- **PD+PP abort 路由**：本地 abort 的 rid 从 good 集移入 bad-union，保证所有 PP rank 在同一轮共识里 flush（`python/sglang/srt/managers/scheduler_pp_mixin.py:1771-1785`）。
- **Mooncake SSD 每 rank 子目录**：`ssd_offload_path` 下再拼 `rank_{dp}_{tp}_{pp}_{attn_cp}`，避免同名 bucket 被 `O_CREAT|O_TRUNC` 静默截断（`python/sglang/srt/mem_cache/storage/mooncake_store/mooncake_store.py:511-526`）。

## 分支边界

- 7 条保留机制都在 cr1；代表 commit 多为 0.5.19/0.5.14，非 cr1 祖先，机制经后续合并进入 cr1。
- pd.tsv 无只在 0522 的保留项；PD ring 对齐 `SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` 属 dspark 簇，不在本表。
- JIT 内核 PDL 在 MACA 上被硬关闭（`python/sglang/kernels/jit/include/sgl_kernel/utils.cuh:464-475`），性能差异未测。
- MACA 上 `is_cuda()` 为真，HiCache 只能靠 `is_maca()` 分流（`python/sglang/srt/utils/common.py:187-188`）。

## 相关页面

- 能力：`topic-maca-pd-hicache`、`topic-maca-kv-memory`、`topic-maca-serving`。
- 坑：`pitfall-mooncake-shared-dir`；PD PP abort 与 JIT PDL 的机制见 `topic-maca-pd-hicache` 与 `topic-maca-kernels`。
