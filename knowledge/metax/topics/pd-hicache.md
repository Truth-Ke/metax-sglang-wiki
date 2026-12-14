---
id: topic-maca-pd-hicache
title: PD 分离与 HiCache：ring 对齐、MACA 主机内存、Mooncake 与 Engram
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [pd-disaggregation, hicache, kv-cache, distributed, reliability, branch-split, cr1, v0522, maca]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-spec, topic-maca-serving, pitfall-hicache-group-bytes, pitfall-mooncake-shared-dir, pitfall-pd-swa-mismatch]
sources: [upstream-metax-pd, upstream-metax-memory, upstream-metax-dspark, upstream-metax-server, src-metax-docs]
capability_ids: [cap-pd-peer-draft, cap-hicache-maca, cap-mooncake-ssd]
---

# PD 分离与 HiCache：ring 对齐、MACA 主机内存、Mooncake 与 Engram

本页覆盖 cr1（HEAD `5e6ce8f9`）的 PD/HiCache 路径，并标注 0522（`dab23465`）差异。路径前缀：`srt/` = `python/sglang/srt/`，`kernels/` = `python/sglang/kernels/`；未实测的主机内存收益标“待验证”。

## 机制

1. **PD 两端 ring 必须同形。** prefill 不加载 draft，但 c4/c128 压缩状态 ring 与 SWA ring 被 decode 端按 `dst_ptr + dst_index * src_item_len` 寻址；`SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` 让 prefill 声明 peer 的 draft 数（`srt/mem_cache/deepseek_v4_memory_pool.py:92-117`）。compress-state 的 draft 数取 `max(local, declared)`（`:120-128`），再由 `get_compress_state_ring_size` 映射成实际 ring 宽度（c4 投机=16、online c128=1、c128 非 online=256，`:66-89`）；SWA ring 取 `sliding_window + max(local, declared-1, 0)`（`:170-178`）。
2. **MACA HiCache 主机内存需要设备地址翻译。** 注册过的 host VA 在 MACA 不能直接当设备地址：cr1 在 `alloc_with_pin_memory` 里对自定义 allocator 改走 `alloc_with_host_register`，并给 PyTorch 自有 pinned buffer 打 `_sglang_cuda_host_registered_ranges=[]`，避免 destroy 误 unregister（`srt/mem_cache/pool_host/common.py:364-375`）。JIT 缺失时用 `get_device_accessible_ptr` 解析注册映射（`:379-395`、`kernels/ops/memory/host_pointer.py:20-24`）。
3. **MACA 可移植内核。** HICache 拷贝在 `__MACA_ARCH__/__MACACC__/__MACA__/__MXCC__` 下打开 `SGL_HICACHE_USE_PORTABLE_MEMORY_OPS`，退回原生向量读写（`kernels/jit/csrc/kvcacheio/hicache.cuh:57-61`）。MACA + 非默认 HostTensorAllocator + page-first 时，`group_bytes % 16 != 0` 先由谓词 warning 并返回 False（`kernels/ops/kvcache/hicache.py:531-539`），再由池构造升级成启动期 `RuntimeError`（`srt/mem_cache/memory_pool_host.py:350-359`、`:922-929`）；默认 HostTensorAllocator 走 wheel reader，不对齐也不会 raise。
4. **Mooncake SSD 目录按 rank 隔离。** `ssd_offload_path` 下再拼 `rank_{dp}_{tp}_{pp}_{attn_cp}` 并 `makedirs`；代码注释给出根因：bucket id 每进程各自生成、重启后从同一目录扫描恢复，bucket 文件以 `O_CREAT|O_TRUNC` 打开，共享目录会静默截断别的 rank 的 bucket（`srt/mem_cache/storage/mooncake_store/mooncake_store.py:511-526`）。
5. **orphan room 双 TTL。** 短 TTL 60s 只清 Failed/无状态房间，长 TTL 600s 兜底僵尸房间，在建 room 上限 4096（`srt/disaggregation/mooncake/conn.py:2901-2908`）；每个 room 同时压入两种到期项（`:2916-2924`），sweep 在 bootstrap 线程收到新消息时触发（`:2974`）。超限时拒绝新房间并打 warning（`:3026-3032`）；`request_status` 保留 Failed 条目，sender 把 `KeyError` 当 Failed（`:3304-3312`），decode 端仍要等 300s bootstrap timeout（`srt/environ.py:713`）。
6. **语法缓存 LRU。** 编译后语法对象进 `OrderedDict`，命中 `move_to_end`，超限淘汰最旧；默认 64 条，`<=0` 关闭上限（无界，不是禁用缓存）（`srt/constrained/base_grammar_backend.py:210-221`、`:303-320`）。原因是每个 schema 持一张 per-vocab token 表。
7. **PD+PP 走共识。** PP 各 rank 对 bootstrap/prealloc 做有序不可变决策；`check_status_pp_consensus()` 跨 PP rank 取 min（`srt/disaggregation/common/conn.py:555-559`），释放列表逐 stage 收敛（`srt/managers/scheduler_pp_mixin.py:636-660`）。abort 不是本地动作：本地 abort 的 rid 从 good 集移入 bad-union，所有 PP rank 同轮 flush（`:1771-1785`）。
8. **system_dp_rank 只用于 kv_args、启动 /route 分组与多 DP 分组。** kv_args 增 `system_dp_rank`（`srt/disaggregation/base/conn.py:93`），prefill/decode 分别赋值（`srt/disaggregation/prefill.py:240`、`srt/disaggregation/decode.py:593`），kv_args 回传（`srt/disaggregation/common/conn.py:1409`）；启动 `/route` 在 `system_dp_size > 1` 时按 `system_dp_rank` 分组、`==1` 退回 `attn_dp_rank`（`:2697`、`:2725`、`:2750-2753`）；per-room `/register_dp_rank` 的 `dp_rank` 与冲突校验仍是 `attn_dp_rank`（`:1980-1985`、`:1957-1978`）。
9. **Engram host table 在 cr1+MACA 退回每 rank pinned。** cr1 的 `_HostTable` 在 `not _is_maca` 时才走 mmap+`cudaHostRegister`，MACA 直接 `torch.empty(..., pin_memory=True)`（`srt/layers/engram.py:645-681`）；`shared` 仍按整表 `num_embeddings` 分配（`:787-797`），每 rank 只加载自己的行（`:815-822`）。shared 的查表走整表 `engram_gather`（`:836-847`）；`row_lo`/`row_hi` 分片与 TP all-reduce 只在 per_rank 路径（`:873-880`、`:905-906`）。

## 开关与默认值

| 开关 | 默认 | 作用 | 分支/代码 |
|---|---|---|---|
| `SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` | 5 | P 端按 D 端 draft 数加宽 ring | cr1 `srt/environ.py:734` |
| `SGLANG_HICACHE_USE_PIN_MEMORY` | False | 0522 的 pin/register 二选一 | 0522 `srt/environ.py:821`；cr1 无此 env |
| `MOONCAKE_ENABLE_SSD_OFFLOAD` | False | SSD 落盘开关 | cr1 `srt/environ.py:862` |
| `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH` | None | SSD 根目录；每 rank 再拼子目录 | cr1 `srt/environ.py:863`、`srt/mem_cache/storage/mooncake_store/mooncake_store.py:509-526` |
| `SGLANG_DISAGGREGATION_ROOM_TTL` | 60 | 已终结 room 短 TTL（裸 env） | cr1 `srt/disaggregation/mooncake/conn.py:2902` |
| `SGLANG_DISAGGREGATION_ORPHAN_ROOM_TTL` | 600 | 僵尸 room 长 TTL（裸 env） | cr1 `:2905` |
| `SGLANG_DISAGGREGATION_MAX_PENDING_ROOMS` | 4096 | 在建 room 上限（裸 env，超限拒绝+warning） | cr1 `:2908` |
| `SGLANG_GRAMMAR_CACHE_MAX_ENTRIES` | 64 | 编译语法 LRU | cr1 `srt/constrained/base_grammar_backend.py:210-217` |
| `SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK` | False | 允许与 `follow_bootstrap_room` 不一致的路由 | cr1 `srt/environ.py:725` |
| `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` | False | Engram 表放主机内存 | cr1/0522 `srt/environ.py:1654` |
| `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT` | `shared` | `shared`/`per_rank` | cr1/0522 `srt/environ.py:1661` |

## 代码位置与调用链

- HiCache：`srt/mem_cache/pool_host/common.py:364-395`（分配/指针）→ `kernels/jit/csrc/kvcacheio/hicache.cuh:57-61`（可移植内核）→ `kernels/ops/kvcache/hicache.py:531-539`（group_bytes 谓词）→ `srt/mem_cache/memory_pool_host.py:350-359`（失败即 RuntimeError）。
- Mooncake：`srt/mem_cache/storage/mooncake_store/mooncake_store.py:509-526`（目录）→ `srt/disaggregation/mooncake/conn.py:2901-2908`（TTL）→ `:2938`（sweep）→ `:3026-3032`（拒绝）。
- PD+PP：`srt/disaggregation/common/conn.py:555-559` → `srt/managers/scheduler_pp_mixin.py:636-660`、`:1771-1785`。
- Engram：`srt/layers/engram.py:645-680`（分配）→ `:787-822`（建表/装行）→ `:873-880`（TP all-reduce）。

## 限制与坑

- **HiCache `group_bytes` 不对齐**：`% 16 != 0` 时谓词只 warning；只有 `is_maca()` + page-first + 非默认 HostTensorAllocator 时，池构造才升级为 `RuntimeError`，默认 allocator 不 raise。DSV4 强制 page_size=256，页级 item_bytes 已对齐，当前属潜在守卫而非已知触发；见 `pitfall-hicache-group-bytes`（`hicache.py:531-539`、`memory_pool_host.py:350-359`、`:922-929`）。
- **Mooncake 共享目录**：手工给所有 rank 配同一个 `ssd_offload_path` 等于必踩静默数据损坏；见 `pitfall-mooncake-shared-dir`（`mooncake_store.py:511-526`）。
- **PD draft 数默认 5**：γ=5 要设 6，默认 γ=7 要设 8，非投机 PD 设 0；否则 `swa item length mismatch`，见 `pitfall-pd-swa-mismatch`（`environ.py:734`、`deepseek_v4_memory_pool.py:170-178`）。
- **TTL 竞态**：短 TTL 条目到期被丢弃后，活房间只剩 600s 保护；单次 KV 传输超过 600s 会被中途清掉（`mooncake/conn.py:2916-2924`）。
- **超过 4096 个在建 room**：新房间被拒且只打 warning，decode 端要等 300s 才失败（`:3026-3032`、`environ.py:713`）。
- **两个 DP rank 语义不同**：per-room 注册/冲突校验用 `attn_dp_rank`（`common/conn.py:1957-1978`），kv_args/启动 `/route`/多 DP 分组用 `system_dp_rank`；纯 DP 下 `attn_dp_rank` 恒 0，DP attention 下两者相等。跨 replica 路由时按 `system_dp_rank` 分组、按 `bootstrap_room % dp_size` 选 decode（`decode.py:855-876`）；`SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK=1` 记录 `dp_rank=attn_dp_rank(0)`（`:1980-1985`），请求带 `x-override-disagg-prefill-dp-rank`（`req_has_disagg_prefill_dp_rank`）时跳过该校验块（`prefill.py:390`、`request_headers.py:17`）。
- **Engram 主机内存放大**：cr1 的 `shared` 在 MACA 仍按整表 pinned 分配，主机内存随 TP 线性放大；显式 `per_rank` 只分配 `self.rows` 分片（`engram.py:787-797`）。

## 分支差异

- **HiCache 分配修复只在 cr1**：cr1 的 `alloc_with_pin_memory` 处理 MACA 自定义 allocator 并设置 registered-ranges 标记（`common.py:364-375`），`ALLOC_MEMORY_FUNCS` 把 MACA 的 `cuda` 键指向 pin 分配（`:441-447`）。0522 没有该块，仍用 `SGLANG_HICACHE_USE_PIN_MEMORY` 在 pin/register 间二选一（`0522 srt/environ.py:821`）。
- **Engram 0522 用 mmap+register**：0522 对所有平台走 memfd/mmap → `cudaHostRegister` → `cudaHostGetDevicePointer`（`0522 srt/layers/engram.py:634-666`、`:686-720`）；cr1 的 MACA 分支退回 pinned（`srt/layers/engram.py:645-680`）。
- **行号偏移**：0522 的 Mooncake TTL 为 `conn.py:2903/2906/2909`、sweep 调用 `:2975`；PD+PP 共识 `scheduler_pp_mixin.py:637` 与 `:1772`；语义与 cr1 相同。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Source pages: [metax/commit-pd](../../../sources/metax/commit-pd.md), [metax/commit-memory](../../../sources/metax/commit-memory.md), [metax/commit-dspark](../../../sources/metax/commit-dspark.md), [metax/commit-server](../../../sources/metax/commit-server.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md)
<!-- commit-provenance:end -->
