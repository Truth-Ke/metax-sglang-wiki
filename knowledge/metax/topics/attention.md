---
id: topic-maca-attention
title: MetaX MACA attention、indexer 与稀疏解码
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [attention, index-cache, deepseek-v4, deepseek-v41, minimax-m3, pp, dp, maca, cr1, v0522, branch-split, deepgemm, mcoplib]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-kv-memory, topic-maca-quant, topic-maca-moe, pitfall-mcoplib-import]
sources: [upstream-metax-attn, src-metax-docs]
capability_ids: [cap-index-cache, cap-jit-deepgemm]
---

# MetaX MACA attention、indexer 与稀疏解码

DSV4 的稀疏 attention 在 MACA 上由四类东西决定：`MX_OPT_*` 热点开关、index cache dtype、indexer 打分后端、DSA K-pool 的页码换算。下称 `cr1` = `release/v0.5.22-cr1`（`5e6ce8f9`），`0522` = `release/v0.5.22`（`dab23465`）。

## 机制

### DSV4 四开关与 mHC pre/post
- paged topk 默认走 `sgl_kernel.topk_transform_v1`，关掉才回落到 JIT 模块：`kernels/ops/attention/dsv4/topk.py:121-125`。
- mHC pre 只在 `norm_weight is None` 时进 `mhc_pre_vllm`（`kernels/ops/layernorm/mhc.py:1131-1145`）；`MX_OPT_MHC_PRE` 选 mcoplib 路径，否则回落 `_mhc_pre_big_fuse`（`kernels/ops/layernorm/mhc_vllm.py:252-269`）。
- mHC post 由 `MX_OPT_MHC_POST` 选 mcoplib 路径：`kernels/ops/layernorm/mhc.py:1403-1405`（0522 `:1404-1406`）。
- BF16 sparse prefill 由 `MX_OPT_DSV4_PREFILL_ATTN` 选 v2（带 `extra_kv`）：`srt/layers/attention/deepseek_v4_backend.py:4111-4124`。
- paged MQA logits 打分后端由 `MX_DSV4_PAGED_MQA_LOGITS_BACKEND` 下传，默认 `maca_c`：`srt/layers/attention/dsv4/indexer.py:1093-1094`。
- tilelang MHC prenorm 按 64-lane warp 取整：MACA 128 线程 / 边界 64，其他 96/32：`kernels/ops/layernorm/mhc.py:509-511`。

### index cache dtype 与 indexer 打分
- 选择器 `get_dsv4_index_cache_type()`：非 MACA 恒 `fp8`；MACA 读 `SGLANG_DSV4_INDEX_CACHE_TYPE`，接受 int8/fp8/bf16/fp4：`srt/mem_cache/dsv4_index_cache.py:9-18`。
- q 侧量化 dtype 跟 cache 对齐（fp8→e4m3、int8→int8、bf16→bf16，其他抛错）：`srt/layers/attention/dsv4/indexer.py:1246-1256`。
- 打分 kernel 按 cache dtype 选：MACA 上 fp8 走 `fp8_paged_mqa_logits`；int8 走 `deep_gemm.int8_paged_mqa_logits`；bf16 走独立的 `bf16_paged_mqa_logits`（`srt/layers/attention/dsv4/indexer.py:832-833`、`:851-855`）；fp4 indexer 走 `fp8_fp4_paged_mqa_logits`（`srt/layers/attention/dsv4/indexer.py:825-829`）。

### v41 indexer 的 DeepGEMM 后端（仅 0522）
- 0522 新增 `SGLANG_DSV41_FORCE_DEEPGEMM_INDEXER=True`（0522 `srt/environ.py:1684`），与 `is_maca()` 相与成 `ENABLE_DEEPGEMM_INDEXER`（0522 `srt/layers/attention/dsv4/v41_indexer/__init__.py:30`）。
- 选择逻辑按 cache kind 探能力：fp4 看 `has_dense_fp4_indexer()`，int8（仅 MACA）看 `has_dense_int8_indexer()`：0522 同文件 `:69-75`、`:78-98`。
- cr1 的同一判定要求 `is_sm100_or_newer()`（cr1 `:42-46`：`is_cuda() and major>=10`）；MACA 的 capability major < 10（`fp4_indexer_maca.py:27,199` 按 80/86/87 分组），因此 cr1 在 MACA 上 v41 prefill indexer 退回 torch。

### DSA K-pool 页码换算
- GLM-5.3 row-chunk 入口的参数名两分支不同：cr1 传 `q_fp8=k_u8_or_i8`（`srt/layers/attention/dsa/dsa_indexer_kpool.py:1299`，绑定见 `:1263`）；0522 传 `q_fp8=q_fp8_or_i8`（0522 `:1300`）。

### dense FP8 KV 的 MACA flash_mla
- MACA 的 `sgl_kernel.flash_mla` wrapper 顶层 `import flash_mla`；镜像缺包时报 “Failed to load the MACA flash_mla package”（cr1 `kernels/aot/python/sgl_kernel/flash_mla.py:9-23`）。
- dense FP8 KV 走 `get_mla_metadata_dense_fp8`（`:76-90`）与 `flash_mla_with_kvcache_fp8`（`:161-193`）；`kv_format` 非 None 直接 `NotImplementedError`。
- attention 后端在 `srt/layers/attention/flashmla_backend.py:13` 导入该 wrapper；0522 副本见 `5a413b7365`，两线实现一致。这条路径与 DSA 默认的 `flashmla_sparse`/`flashmla_kv` 分开，不能按 sparse 后端理解。

### MiniMax-M3 sparse decode（仅 0522）
- MACA 输出排序新增 `__MACACC__` 64-lane 分支，并断言 `kMaxTopK<=64`、`kCTASize%64==0`：0522 `kernels/jit/csrc/minimax/minimax_decode_topk.cuh:615-629`。
- cr1 无该分支，MACA 落到通用 32-lane `#else`（cr1 `:614-624`），等价性待验证。
- topk 输出必须升序：两线 `minimax_decode_topk.cuh:594-636`（0522 `:595-652`）的注释写明这是 MSA consumer 的硬要求，改动排序前先确认消费端假设。

### PP scattered proxy 布局
- 开 `--enable-attn-tp-input-scattered` 时 proxy 保持 rank-local：发送侧 `all_gather_group=None`（`srt/managers/scheduler_pp_mixin.py:863-867`），接收侧把 `{"proxy": None}` 映射传给 `recv_tensor_dict`（`:911-917`）。
- 接收端按消息体 `__msg_type__` 选 all_gather 组：`srt/distributed/parallel_state.py:1874-1881`；proxy 与 output 可能乱序到达，不能按发送顺序推断。

### DP attention 与 idle batch
- DSV4 无论是否投机都强制 DP MLP sync：`srt/managers/scheduler.py:3856-3865`；该分支还受 `SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION` 反向门控，enabled 时跳过 prefill/decode 分离（`:3867`）。
- `attn_tp_size != tp_size` 时 attention reduce 走 DP 组：`srt/models/deepseek_v4.py:996`。
- idle batch 直接跳过 attention（`srt/models/deepseek_v4.py:3274-3281`）；DSpark draft 的 idle rank 返回零 hidden states，但仍要参加后续 shared MoE（`srt/models/deepseek_v4_dspark.py:256-257`）；采样结果的 TP 广播在 spec 分支之外也执行（`srt/speculative/eagle_utils.py:1056-1064`）。

## 开关与默认值

| 开关 | 默认 | 作用 | 位置 |
|---|---|---|---|
| `MX_OPT_TOPK_TRANSFORM` | True | paged topk 走 sgl_kernel v1 | `srt/environ.py:756` |
| `MX_OPT_MHC_PRE` | True | mHC pre 内部选 mcoplib tilelang | `srt/environ.py:757`、`kernels/ops/layernorm/mhc_vllm.py:252` |
| `MX_OPT_MHC_POST` | True | mHC post 走 mcoplib | `srt/environ.py:758`、`kernels/ops/layernorm/mhc.py:1403` |
| `MX_OPT_DSV4_PREFILL_ATTN` | True | BF16 sparse prefill v2 | `srt/environ.py:755` |
| `MX_DSV4_PAGED_MQA_LOGITS_BACKEND` | `maca_c` | paged MQA logits 后端 | `srt/environ.py:754` |
| `SGLANG_DSV4_INDEX_CACHE_TYPE` | `int8` | DSV4 index cache 格式 | `srt/environ.py:1719` |
| `MX_NSA_INDEXER_CACHE_DTYPE` | `int8` | DSA/NSA index cache dtype | `srt/environ.py:1797`、`srt/layers/attention/dsa/utils.py:37-52` |
| `SGLANG_DSV41_FORCE_DEEPGEMM_INDEXER` | True | v41 indexer 走 DeepGEMM（0522） | 0522 `srt/environ.py:1684` |
| DSA prefill/decode 默认后端 | auto | MACA 上未显式设置时分别取 `flashmla_sparse` / `flashmla_kv` | cr1 `srt/arg_groups/overrides.py:724-730`、0522 `:748-754` |
| `SGLANG_OPT_FUSE_MHC_POST_PRE` | False | mHC post/pre 融合（两 pin 均关） | cr1 `srt/environ.py:1668`、0522 `:1668` |
| `SGLANG_OPT_USE_JIT_INDEXER_METADATA` | False | indexer metadata 走 JIT（两 pin 均关） | cr1 `srt/environ.py:1674`、0522 `:1674` |
| `SGLANG_OPT_USE_MULTI_STREAM_OVERLAP` | False | 多流 overlap（两 pin 均关） | cr1 `srt/environ.py:1717`、0522 `:1719` |
| `SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION` | 0.2 | DSA/DSV4 MQA logits 的 free-mem 预算比例 | cr1 `srt/environ.py:1800`、0522 `:1802`；DSV4.1 的 v41_indexer 不用该预算 |
| `--enable-attn-tp-input-scattered` | 关 | PP proxy 不做 attn_tp all_gather | `srt/arg_groups/field_order.py:98` |

env 行号为 cr1；0522 的 `MX_*` 块在 `srt/environ.py:744-754`，`SGLANG_DSV4_INDEX_CACHE_TYPE` 在 `:1721`，`MX_NSA_INDEXER_CACHE_DTYPE` 在 `:1799`。

## 限制与坑

- mHC post 的 mcoplib import 在运行期执行，镜像缺包即 `ImportError`（`kernels/ops/layernorm/mhc.py:1403-1405`）；见 `pitfall-mcoplib-import`。
- `MX_OPT_MHC_PRE` 只在 `mhc_vllm` 内部生效，外层前提是 `norm_weight is None`（`kernels/ops/layernorm/mhc.py:1131`），单独打开开关不会切换外层路径。
- 四个 `MX_OPT_*` 默认即生产路径（`srt/environ.py:755-758`），做 A/B 必须显式设 0；env 是进程级，启动后改无效。
- **两条打分预算路径不同**：`SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION`（cr1 `environ.py:1800`、0522 `:1802`，默认 0.2）在 `mqa_logits_utils.py:22-69` 按空闲显存算预算；DSV4.1 的 `dsv4/v41_indexer/scoring.py:260` 用固定 1 GiB 预算。两条路径不要混用同一套容量公式。
- MiniMax 的 `static_assert(kMaxTopK<=64)`、`static_assert(kCTASize%64==0)` 在 0522 的 `__MACACC__` 分支（0522 `kernels/jit/csrc/minimax/minimax_decode_topk.cuh:617-618`）；cr1 无该分支，MACA 走 32-lane 通用路径（cr1 `:614-624`），等价性待验证。
- index cache 有两个并存变量（`SGLANG_DSV4_INDEX_CACHE_TYPE` 与 `SGLANG_DSA_INDEX_CACHE_TYPE`），设错一个不生效。
- 0522 新增 `dsv4_index_cache_kind()` 统一解析（0522 `srt/layers/attention/dsv4/index_cache_kind.py:46-58`）；cr1 仍用字符串选择器。

## 分支差异

| 能力 | cr1 | 0522 |
|---|---|---|
| `MX_OPT_*` 四开关 | 有，默认 True（`srt/environ.py:755-758`） | 有，默认 True（0522 `srt/environ.py:751-754`） |
| v41 indexer DeepGEMM | 受 `is_sm100_or_newer()` 限制，MACA 不启用（`srt/layers/attention/dsv4/v41_indexer/__init__.py:61-73`） | `FORCE_DEEPGEMM_INDEXER` 旁路 + int8 dense indexer（0522 `:30,78-98`） |
| MiniMax-M3 sparse decode | 32-lane 通用分支 | `__MACACC__` 64-lane + decode `SUB_K` |
| index cache kind 抽象 | 字符串选择器 | `DSV4IndexCacheKind` 枚举（0522 `srt/layers/attention/dsv4/index_cache_kind.py:14-58`） |
| PP scattered / DP idle / mHC | 相同实现（`srt/managers/scheduler_pp_mixin.py:865-869`） | 相同实现 |

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Pinned commits cited by this page:
  - [`5a413b736`](https://github.com/MetaX-MACA/sglang/commit/5a413b73651873db711c533218e4a77a749d9fe1) — release/v0.5.22, 2026-10-19
- Source pages: [metax/commit-attn](../../../sources/metax/commit-attn.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md)
<!-- commit-provenance:end -->
