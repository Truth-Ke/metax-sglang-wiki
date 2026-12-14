---
id: topic-maca-spec
title: DSpark 投机解码：DeepEP、online C128、量化 draft 与 HiSparse
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [speculative, dspark, deepep, w4a8, attn-tp, pd-disaggregation, branch-split, cr1, v0522]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-pd-hicache, topic-maca-distributed, pitfall-pd-swa-mismatch]
sources: [upstream-metax-dspark, upstream-metax-memory, upstream-metax-quant, upstream-metax-pd, src-metax-docs]
capability_ids: [cap-pd-peer-draft]
---

# DSpark 投机解码：DeepEP、online C128、量化 draft 与 HiSparse

本页写 cr1（`release/v0.5.22-cr1`，HEAD `5e6ce8f9`）上 DSpark 在 MACA 的可用形态，并标注 0522（`release/v0.5.22`，`dab23465`）的副本差异。路径前缀：`srt/` = `python/sglang/srt/`，`kernels/` = `python/sglang/kernels/`；未跑 GPU 的性能数字标“待验证”。

## 机制

1. **draft 复用 target 的 MoE 后端。** draft 构建、propose、idle 参与都在 `_draft_context()` 内，临时改写进程级 `moe.runner_backend` 与 `moe.a2a_backend`（`srt/speculative/dspark_components/dspark_worker_v2.py:452-458`、`srt/layers/moe/utils.py:984-1017`）。draft 默认继承 target 的 A2A 后端，仅 `flashinfer_megamoe` 例外（`srt/layers/moe/utils.py:446-462`）。
2. **DP attention 约束。** `attn_dp_size>1` 时必须 `--enable-dp-lm-head`；target 后端非 `none` 或开 prefill coordination 时要求 `SGLANG_RAGGED_VERIFY_MODE=static`；不支持 CP；显式 `--speculative-moe-a2a-backend` 必须等于 target（`srt/arg_groups/speculative_hook.py:613-655`）。`deepep_v2` 不能作 draft 后端（`srt/arg_groups/moe_hook.py:548-562`）。
3. **online C128。** 投机下 compress state 的 ring_size 固定 1，每请求按 `(1+verify)` 个 bank 存草稿前缀，只把接受前缀 commit 回请求槽（`srt/mem_cache/deepseek_v4_compress_state.py:156-167`、`kernels/ops/attention/dsv4/online_c128_mtp.py:84-107`、`:219-260`）。ragged verify 用逐行 `verify_lens`/`extend_start_loc`；graph metadata 用 CUDA event 保活（`srt/layers/attention/deepseek_v4_backend.py:3222-3232`）。
4. **verify 上限 8。** Python 侧 `ONLINE_C128_MAX_VERIFY_TOKENS = 8`（`kernels/ops/attention/dsv4/online_c128_mtp.py:18`、`:269-275`），C++ 侧另有 `row_verify_tokens > 8` 的检查（`kernels/jit/csrc/deepseek_v4/online_c128_mtp.cuh:126`），因此 `--speculative-dspark-block-size` 必须 ≤ 7（`srt/model_executor/pool_configurator.py:1292-1302`）。
5. **量化 draft 词表。** checkpoint 用 `mtp.0.emb.tok_emb` 与 `mtp.<last>.head` 存 draft 本地词表（`srt/models/deepseek_v4_dspark.py:855-856`）；开 env 后 draft 在 `draft_pp_context()` 的单成员 PP 组内同时建 embed 与 lm_head（`srt/speculative/spec_utils.py:759`、`srt/models/deepseek_v4_dspark.py:873-899`），`*.scale` 映射成 `weight_scale_inv`（`:1209`）。QuaRot/W4A8 checkpoint 必须开，否则加载校验报错（`:1201-1206`）。
6. **DFLASH draft 的量化继承。** 未显式设置 draft 量化时，draft 继承 target 的 `quantization`（`srt/arg_groups/serving_hook.py:654-669`）；只有 `--speculative-draft-model-quantization unquant` 才置 None（`:683-688`），`dflash_worker_v2.py:418-419` 直接复用 target `server_args`。bf16 draft 跑量化 target 时必须显式 `unquant`，否则 draft 会按 target 的量化配置加载。
6. **HiSparse DSpark。** C4 页固定 64 槽、BF16 行 1024 B、FP8 行 584 B（`kernels/jit/include/sgl_kernel/deepseek_v4/kvcacheio.cuh:13-25`，1024 B 判定在 `:53`；接受值校验在 `kernels/ops/kvcache/hisparse.py:291-292`）；verify 时把压缩完成的 C4 边界绑到请求 verify 尾槽，接受前缀备份到 host 并提升为持久项（`kernels/ops/kvcache/hisparse.py:596-720`、`srt/managers/hisparse_coordinator.py:498-575`）。只接受 DSPARK/EAGLE 线性投机、`--speculative-eagle-topk 1`、`SGLANG_RAGGED_VERIFY_MODE=static`、`--page-size 256`（`srt/arg_groups/hisparse_hook.py:86-131`）。
7. **W4A8 与 attn_tp>1。** W4A8 的 DeepGEMM/masked 路径必须 low_latency，normal 会在 GEMM 前 `NotImplementedError`（`srt/layers/moe/moe_runner/deep_gemm.py:411-419`）；normal 另有 `forward_normal` + packed 权重的 GroupedGemmRunner 路径，未验证（`srt/layers/moe/ep_moe/layer.py:442-456`）。dispatch 搬 BF16 字节载体（`srt/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a8_int8_moe.py:167-190`）。attn_tp>1 依赖 MLP 的 `is_replicated` 分支与 idle 空 logits（`srt/models/deepseek_v2.py:347`、`srt/models/mimo_v2.py:343`、`srt/layers/logits_processor.py:936-940`），该调用无条件关闭 Q-RoPE 融合（`srt/models/deepseek_v4.py:2080`、`:2138`）。
8. **PD ring 对齐。** PD prefill 不加载 draft，但 c4/c128 与 SWA ring 必须与 decode 端同形；`SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` 让 prefill 声明 peer 的 draft 数（`srt/mem_cache/deepseek_v4_memory_pool.py:92-128`），SWA ring = `sliding_window + max(local, declared-1, 0)`（`:170-178`）。非 PD 与 decode 稳态返回 0，只有 PD prefill 吃声明值（`srt/mem_cache/deepseek_v4_memory_pool.py:112-117`）。

## 开关与默认值

| 开关 | 默认 | 作用 | 分支/代码 |
|---|---|---|---|
| `--moe-a2a-backend` | `none` | 指定 `deepep` 才能给 DSpark 走 DeepEP | cr1 `srt/arg_groups/fields/exec_.py:773-806`、`srt/layers/moe/utils.py:446-462` |
| `--speculative-moe-a2a-backend` | 继承 target | draft 的 A2A 后端 | cr1 `srt/layers/moe/utils.py:535-545` |
| `SGLANG_RAGGED_VERIFY_MODE` | `static` | DP MoE/HiSparse 的 verify 形状 | cr1 `srt/environ.py:1471` |
| `SGLANG_OPT_USE_ONLINE_COMPRESS` | False | 启用 c128 online 压缩 | cr1 `srt/environ.py:1676` |
| `SGLANG_EXPERIMENTAL_ONLINE_C128_DSPARK` | False | 允许 DSpark 走 c128 | cr1 `srt/environ.py:1678` |
| `--speculative-dspark-block-size` | None（γ=7） | γ；verify = γ+1 | cr1 `srt/arg_groups/fields/spec.py:78-81`、`srt/arg_groups/speculative_hook.py:744-748` |
| `SGLANG_DSPARK_SEPARATE_EMBED_AND_LMHEAD` | False | draft 本地词表 | cr1 `srt/environ.py:553`；0522 `:554` |
| `SGLANG_DSPARK_KERNEL_SOFTMAX_TEMP` | `triton` | 温度 softmax 后端 | cr1 `srt/environ.py:557` |
| `--enable-hisparse` + `--page-size 256` | False / 未设 | HiSparse；DSV4 投机必须 256 | cr1 `srt/arg_groups/hisparse_hook.py:105-131` |
| `SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` | 5 | PD prefill 按 decode draft 数加宽 ring | cr1 `srt/environ.py:734` |
| `--deepep-mode` | `auto` | W4A8 的 DeepGEMM 路径必须 `low_latency`；normal 的另一条路径未验证 | cr1 `srt/arg_groups/fields/exec_.py:835-838` |

## 代码位置与调用链

- draft 上下文：`dspark_worker_v2.py:452-458` → `moe/utils.py:984-1017`；DP 校验在 `speculative_hook.py:613-655`。
- online C128：`online_c128_mtp.py:84-107`（verify）→ `:219-260`（commit）；状态池在 `deepseek_v4_compress_state.py:156-167`。
- HiSparse：`hisparse_hook.py:86-131`（约束）→ `hisparse.py:596-720`（传输）→ `hisparse_coordinator.py:498-575`（备份/提交）。
- PD ring：`deepseek_v4_memory_pool.py:92-128`（peer 数）→ `:170-178`（SWA ring）→ `environ.py:734`（声明）。

## 限制与坑

- **PD ring 少一槽**：env 默认 5，但 decode 的 `--speculative-num-draft-tokens` 是 γ+1。γ=5 要设 6，默认 γ=7 要设 8；非投机 PD 必须设 0，否则报 `swa item length mismatch`，见 `pitfall-pd-swa-mismatch`（`srt/environ.py:734`、`srt/mem_cache/deepseek_v4_memory_pool.py:170-178`）。
- **两个 8 要同步**：`ONLINE_C128_MAX_VERIFY_TOKENS` 与 C++ 的 `> 8` 各一份，只改一处会静默跳过 verify 行（`online_c128_mtp.py:18`、`online_c128_mtp.cuh:126`）。
- **HiSparse 行宽固定**：只接受 584/1024 两种 C4 行宽（`hisparse.py:291-292`）；host 槽 0 可分配，被拒条目必须用 -1 跳过（`hisparse.py:702-707`）；`prepare_spec_verify` 在 `eagle_utils.py:583-587` 被重复调用。
- **HiSparse 的平台检查在 MACA 放行**：该检查只判 `is_hip`/`is_xpu`（`hisparse_hook.py:124-127`），MACA 被平台发现判成 CUDA（`srt/platforms/__init__.py:36-37`）。
- **同名定义两处**：cr1 的 env 在 `environ.py:553` 与 `:556` 各一条（0522 只有 `:554`），读取以后定义的为准；`_assert_embed_and_lmhead_loaded` 在 `deepseek_v4_dspark.py:1148` 与 `:1212` 各一份。
- **W4A8 的 `auto` 不是可用形态**：`--moe-runner-backend deep_gemm` + `--deepep-mode auto` 在 `create_moe_runner` 就因 strict is_low_latency gate 报 ValueError（`compressed_tensors_w4a8_int8_moe.py:153-160`），不会发生 “auto prefill 走 normal”；`auto` 的 prefill→normal 只适用于不走 masked runner 的形态。

## 分支差异

- cr1 与 0522 的 DSpark 七个功能族是同 patch-id 的副本；0522 的 `_draft_context` 在 `srt/speculative/dspark_components/dspark_worker_v2.py:454`，语义同 cr1 `:452`。
- 0522 的 `SGLANG_DSPARK_SEPARATE_EMBED_AND_LMHEAD` 只有一条定义（`0522 srt/environ.py:554`），cr1 两条；回移时删 cr1 的重复段。
- HiSparse 的 `__MACACC__` wave64 路径两线相同（`kernels/jit/include/sgl_kernel/deepseek_v4/kvcacheio.cuh:44-48`）；NVIDIA inline-asm 传输在两线都被整段注释（`kernels/jit/csrc/kvcacheio/hisparse_spec.cuh:310-365`）。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Source pages: [metax/commit-dspark](../../../sources/metax/commit-dspark.md), [metax/commit-memory](../../../sources/metax/commit-memory.md), [metax/commit-quant](../../../sources/metax/commit-quant.md), [metax/commit-pd](../../../sources/metax/commit-pd.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md)
<!-- commit-provenance:end -->
