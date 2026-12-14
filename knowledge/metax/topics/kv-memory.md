---
id: topic-maca-kv-memory
title: MetaX MACA KV cache 几何与显存池
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [kv-cache, kv-quant, index-cache, hicache, int8, fp8, deepseek-v4, deepseek-v41, maca, cr1, v0522, branch-split]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-attention, topic-maca-quant, topic-maca-moe]
sources: [upstream-metax-memory, upstream-metax-pd, src-metax-docs, doc-main-guide]
capability_ids: [cap-kv-geometry, cap-int8-kv]
---

# MetaX MACA KV cache 几何与显存池

显存预算由四个乘数决定：主 KV 的 B/token、页对齐、index cache 行宽、SWA/compress ring 的额外槽位。任一项与 decode 端不一致，PD 会在建会话时失败。前缀缓存（APC，automatic prefix caching）复用 radix cache 的 KV 页，本页只算它占用的几何，不展开命中率。`cr1` = `release/v0.5.22-cr1`（`5e6ce8f9`），`0522` = `release/v0.5.22`（`dab23465`）。

## 机制

### 主 KV 几何（V4 layout）
- V4 layout 一行 = 448 fp8 NoPE + 64 bf16 RoPE = 576 B data，加 8 B scale（7 个 ue8m0 + 1 pad）= 584 B/token：`kernels/ops/attention/dsv4/kv_layout.py:30-35,39-44,56-58`。
- INT8 只换 scale 宽度：`int8_scale_bytes=32`、`int8_bytes_per_token=608`：`kernels/ops/attention/dsv4/kv_layout.py:95-105`；BF16 = `HEAD_DIM*2 = 1024`：`kernels/ops/attention/dsv4/kv_layout.py:108-113`。
- 页对齐粒度 `page_align`：V4 = 576（`kernels/ops/attention/dsv4/kv_layout.py:60-68`）；页字节 = `ceil(page*B/576)*576`，bf16 不对齐：`kernels/ops/attention/dsv4/kv_layout.py:188-195`。
- 池侧三分支与校验：`srt/mem_cache/deepseek_v4_memory_pool.py:337-351`；bf16 建池要求 V4（`:356-357`）；预算侧 int8 非 v4 直接 `ValueError`（`srt/model_executor/pool_configurator.py:1398-1403`）。
- 对齐后的实际口径按公式推算（非实测）：int8 256 页 609.75 B/token、ratio-4（64 页）612、ratio-128（2 页）864；fp8 256 页 585.0。
- unified KV 是另一套几何：`SGLANG_DSV4_UNIFIED_KV_FP8` 把池拆成 fp8 nope + 并行 bf16 rope，640 B/token 而非 1024，且 unified 池不吃 `--kv-cache-dtype`：`srt/environ.py:1645-1650`。

### index cache 行宽
- `get_dsv4_indexer_bytes_per_token`：fp4 = `head/2 + head/32`；bf16 = `head*2`；其余 = `head + head//128*4`（`srt/mem_cache/deepseek_v4_memory_pool.py:57-63`）。
- `head=128` 时分别是 68 / 256 / 132 B；132 B 同时用于 int8（buffer dtype int8）与 fp8（uint8）：`srt/mem_cache/dsv4_index_cache.py:21-24`。
- fp4 行由 `force_fp4` 建（`srt/mem_cache/deepseek_v4_memory_pool.py:1653`、`:1717-1725`），与 bf16 indexer 互斥。

### SWA ring 与 PD peer
- `get_swa_ring_size = sliding_window + max(local, peer, 0)`；local 与 peer 都用 `draft_tokens - 1`：`srt/mem_cache/deepseek_v4_memory_pool.py:170-176`。
- peer 值由 `SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` 声明，非 PD prefill 返回 0：`srt/mem_cache/deepseek_v4_memory_pool.py:92-117`；默认 5：`srt/environ.py:734`。
- c4/c128 compress ring 也按 `_effective_num_draft_tokens()`（本地与 peer 取 max）分配：`srt/mem_cache/deepseek_v4_memory_pool.py:120-136`。
- 两端不一致的症状是 decode 端拒绝会话并报 `swa item length mismatch`（docstring 原文，`srt/mem_cache/deepseek_v4_memory_pool.py:100-101`；未复测）。

### Engram host table
- 开关默认 False，布局默认 `shared`：`srt/environ.py:1654,1661`。
- cr1：非 MACA 走 mmap；MACA 退回 `torch.empty(pin_memory=True)` 且 `device_ptr = data_ptr`：`srt/layers/engram.py:645-680`。
- 分配大小仍由 layout 决定（`shared` 用 `num_embeddings`）：`srt/layers/engram.py:787-797`；但每 rank 只加载自己的行（`srt/layers/engram.py:815-822`），所以 cr1+MACA 的 `shared` 是“每 rank 一整张表的 pinned 内存”。

### Hybrid Mamba/KDA state 与自定义 pool 合约
- Hybrid 模型的 conv/SSM state 按 `conv_shard_groups` 切分，TP 组内每个 rank 只持有自己那份：两线 `srt/configs/mamba_utils.py:192-242`；`mamba_chunk_size` 缺省 64，在 `srt/layers/attention/hybrid_linear_attn_backend.py:136-141` 决定 state 分块。PD/HiCache 两端复用 state 时必须用同一组参数；0522 另有 `get_state_conv_shard_groups()`（0522 `srt/mem_cache/memory_pool.py:1344,1750`）。
- 自定义 KV pool（如 `page_interleave_pool`）必须实现 `get_kv_buffer_shape()`，否则 eager runner 初始化时 AttributeError：cr1 `srt/mem_cache/memory_pool.py:2110-2112`、`srt/model_executor/runner/eager_runner.py:311-313`；0522 `memory_pool.py:2116-2118`、`eager_runner.py:336`；调用示例 `srt/mem_cache/page_interleave_pool.py:696`。
- HiCache 的 DSA indexer 是独立主机池：`DSATokenToKVPool.host_pool_decls()` 在 KV 声明之外额外声明 indexer 池（`srt/mem_cache/memory_pool.py:2071-2080`、`srt/mem_cache/pool_host/dsa.py:99-129`、`hybrid_cache/host_pool_config.py:56`）；行宽由 `dsa_indexer_bytes_per_token_per_layer` 与 `index_page_size` 计算，主机内存不足时跳过分配并打 warning（`dsa.py:192-223`）。

### HiSparse
- `--enable-hisparse` 默认 False：`srt/arg_groups/fields/memory.py:225`；只接受 bf16 / fp8_e4m3 主 KV：`srt/arg_groups/hisparse_hook.py:23,64-76`。
- 只支持线性投机（`--speculative-eagle-topk 1`、固定 verify 宽度）：`srt/arg_groups/hisparse_hook.py:105-112`；DSPARK 要求 `SGLANG_RAGGED_VERIFY_MODE=static`（`:119-123`）；V4 投机要求 `--page-size 256`（`:128-131`）。

### fallback KV 写
- `_set_kv_buffer_impl` 的朴素路径已改单流顺序写 `k_cache[indices]=k; v_cache[indices]=v`：`srt/mem_cache/memory_pool.py:211-212`；`alt_stream` 参数保留但函数体不再使用（`:172`）。

### DP-attention idle 截断（#40424）
- DP 会把 batch 行 pad 到 `attn_tp_size`，compressor/indexer 只跑 live 前缀，pad 行交给既有 mask：`srt/layers/attention/deepseek_v4_backend.py:3349-3369`。

## 开关与默认值

| 开关 | 默认 | 作用 | 位置（cr1，除注明） |
|---|---|---|---|
| `--kv-cache-dtype` | auto（V4→fp8_e4m3） | 主 KV dtype，int8/bf16 要求 V4 | `srt/arg_groups/fields/model.py:207,217`、`srt/arg_groups/overrides.py:905-906` |
| `SGLANG_DSV4_KV_LAYOUT` | `v4` | V4 家族池布局 | `srt/environ.py:1641` |
| `SGLANG_DSV4_INDEX_CACHE_TYPE` | `int8` | index cache 四种格式 | `srt/environ.py:1719` |
| `SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` | 5 | PD prefill 声明 decode 端 draft 数 | `srt/environ.py:734` |
| `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE` | False | Engram 表放主机内存 | `srt/environ.py:1654` |
| `SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT` | `shared` | shared / per_rank | `srt/environ.py:1661` |
| `--enable-hisparse` | 关 | 分层稀疏 attention | `srt/arg_groups/fields/memory.py:225` |
| `--enable-encoder-swa-bounded-replay` | 关 | encoder SWA 窗口重建 | `srt/arg_groups/fields/exec_.py:131-135` |

## 代码位置

| 关注点 | 文件（行号为 cr1） |
|---|---|
| 布局与字节公式 / 页对齐 | `kernels/ops/attention/dsv4/kv_layout.py:28-68,94-113,162-195` |
| 池、index 行宽、ring | `srt/mem_cache/deepseek_v4_memory_pool.py:57-63,92-136,170-176,337-367` |
| 显存预算 | `srt/model_executor/pool_configurator.py:1398-1403` |
| Engram 主机表 | `srt/layers/engram.py:645-680,787-822` |
| SWA replay 窗口拷贝 | `srt/mem_cache/dsv41_request_window.py:125-142` |
| fallback KV 写 | `srt/mem_cache/memory_pool.py:162-212` |
| DP idle 截断 | `srt/layers/attention/deepseek_v4_backend.py:3349-3369` |

## 限制与坑

- INT8 主 KV 不比 FP8 省：608 比 584 大（scale 32 B vs 8 B，`kernels/ops/attention/dsv4/kv_layout.py:95-105`），ratio-128 小页可到 864 B/token；见 `pitfall-int8-kv-not-smaller`。
- cr1 + MACA 用默认 `shared` 会按 TP 线性放大 pinned 主机内存（`srt/layers/engram.py:787-797,815-822`），建议显式 `per_rank`；pinned 分配还可能撞主机 pin 配额。
- 0522 的 Engram 走 mmap + `cudaHostRegister` + `cudaHostGetDevicePointer`（0522 `srt/layers/engram.py:634-664,717-720,830-832`），`shared` 才是真共享。
- encoder bounded replay 的 bf16 行宽：cr1 按 layout 字节宽处理（`srt/mem_cache/dsv41_request_window.py:125-142`），0522 按 `element_size` 分行宽（0522 `dsv41_request_window.py:126-153`）。
- HiSparse 与 INT8 主 KV 互斥（`srt/arg_groups/hisparse_hook.py:23`），且 V4 投机绑死 page-size 256（`:128-131`）。
- bf16 页不按 576 对齐（`kernels/ops/attention/dsv4/kv_layout.py:193-195`），按 fp8 页数估算 bf16 池会低估。
- fallback KV 写失去 K/V 并行，属以吞吐换正确性；只影响朴素写路径（`srt/mem_cache/memory_pool.py:211-212`）。

## 分支差异

| 能力 | cr1 | 0522 |
|---|---|---|
| INT8 主 KV 覆盖 | 仅 DSV4 pool（`srt/arg_groups/fields/model.py:207`） | 扩到 GLM DSA 656 B/行（0522 `kernels/ops/attention/dsa/kv_cache_layout.py:20-25`）与 Kimi-K3 528+128 B（0522 `kernels/ops/kvcache/kimi_k3_int8.py:33-34`） |
| Engram host table | MACA 走 pinned（`srt/layers/engram.py:645-680`） | MACA 走 mmap+注册+地址翻译（0522 `srt/layers/engram.py:634-664,717-720`） |
| encoder replay 的 bf16 KV | 按 layout 字节宽（`srt/mem_cache/dsv41_request_window.py:125-142`） | 按 element_size 分行宽（0522 `:126-153`） |
| decoder replay 的 PCP | 无 `global_rows` | 有（0522 `srt/layers/attention/deepseek_v4_backend.py:1222-1228`） |
| prefill CP 的尾层元数据 | 无 `_cp_late_layer_tail` | 有：CP extend 调用 model body 时重新取 `late_layer_tail` 并挂回 `attn_cp_metadata`（0522 `srt/model_executor/runner/eager_runner.py:82-101`、`:430-435`，提交 `a5e977148` / twin `b43f3db16`） |
| 主 KV 几何 / page_align / index 行宽 | 584/608/1024、576、132/256/68 | 同值（0522 同结构，`:163-196`） |

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Pinned commits cited by this page:
  - [`a5e977148`](https://github.com/MetaX-MACA/sglang/commit/a5e977148ce1d79fac3bc7ca2e4e1ba489d9c1a2) — release/v0.5.22, 2026-11-02

Corpus history (not current-state evidence; kept for traceability):

- [`b43f3db16`](https://github.com/MetaX-MACA/sglang/commit/b43f3db16c146d896ab44f58b1a809ecb15ad24d) — release/v0.5.21, 2026-11-02
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/commit-memory](../../../sources/metax/commit-memory.md), [metax/commit-pd](../../../sources/metax/commit-pd.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md)
<!-- commit-provenance:end -->
