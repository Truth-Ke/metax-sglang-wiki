---
id: topic-maca-moe
title: MetaX MACA MoE：DeepEP 契约、mctlassEx 分派与 EPLB
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [moe, deepep, eplb, ep, w4a8, w8a8, int8, fp8, mxfp4, deepgemm, mctlassex, jit, sbo, kimi-k3, deepseek-v4, maca, cr1, v0522, branch-split]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-attention, topic-maca-quant, topic-maca-kv-memory]
sources: [upstream-metax-moe, upstream-metax-misc, src-metax-docs]
capability_ids: [cap-deepep-normal, cap-eplb-remap, cap-w4a8-ll, cap-w8a8-ll]
---

# MetaX MACA MoE：DeepEP 契约、mctlassEx 分派与 EPLB

MACA 的 MoE 有三条互斥的 GEMM 通道：masked `mctlassEx`（low_latency）、连续 `ContinuousGroupedGEMM`（normal）、Triton 回退；走哪条由 DeepEP 模式、量化配置名和 JIT DeepGEMM 三者共同决定。`cr1` = `release/v0.5.22-cr1`（`5e6ce8f9`），`0522` = `release/v0.5.22`（`dab23465`）。

## 机制

### DeepEP-v1 normal 的现代契约
- 唯一判定 `use_modern_deepep_normal_path()` = deepep 且 normal，异常时返回 False：`srt/layers/moe/utils.py:658-673`。
- 现代路径 `forward_impl -> dispatch -> run_moe_core -> forward_normal`；legacy 是 `FusedMoE.forward_impl`：`srt/layers/moe/ep_moe/layer.py:199-210`（0522 `:201-213`）。
- 由此 dispatch 不再做 128 对齐（`expert_alignment=1`）：`srt/layers/moe/token_dispatcher/deepep.py:773-780`。
- combine 必须自建 per-token buffer，否则 `deep_ep` 断言 `src_idx.size(0)==num_tokens`：`srt/layers/moe/token_dispatcher/deepep.py:806-818`。

### counting-sort 预处理
- counting-sort 预处理替代 `torch.sort(stable)+arange+searchsorted`：`kernels/ops/moe/ep_moe_kernels.py:212-292`；调用方为 `srt/layers/moe/token_dispatcher/deepep.py:457`、`srt/layers/moe/cutlass_w4a8_moe.py:331`。
- `v >= E` 被夹到最后一个 bin、不报错（`kernels/ops/moe/ep_moe_kernels.py:226,252`）；专家内顺序非稳定，只保证每个 dst 槽属于 expert e（`:212-216`）。

### mctlassEx 分派（refine fused MoE）
- 开关是 MACA + 环境变量默认 `"1"`：`srt/layers/moe/moe_runner/triton_utils/fused_moe.py:163-165`。
- 分派覆盖 int8 / fp8（支持 blockwise）/ int4_w4a8 / int4_w4a16 / fp4：`kernels/ops/moe/fused_moe_triton_kernels.py:978-1050`；kernel 选择与执行共用同一分派（`srt/layers/moe/moe_runner/triton_utils/fused_moe.py:706-840`）。

### W8A8 / W4A8 的 low_latency
- W8A8：BF16 dispatch + 动态 per-token INT8 量化 + 两次 masked INT8 GEMM，要求 MACA + SiLU：`srt/layers/moe/moe_runner/deep_gemm.py:444-494`（断言 `:453-454`）。
- W4A8：INT8 carrier 经 DeepEP dispatch，两次 masked INT8×INT4 GEMM：`srt/layers/moe/moe_runner/deep_gemm.py:496-608`；int8 打包在 dispatcher 内（`srt/layers/moe/token_dispatcher/deepep.py:974-980`，0522 的 `per_token_quant_int8_pack` 调用在 `:979`）。
- MACA 的 `Buffer` 不传 `allow_mnnvl` / `use_fabric`：`srt/layers/moe/token_dispatcher/deepep.py:309-314`、`:326-327`。

### int4 W4A8 的 normal 路径
- normal 下的 int4 W4A8 不走 DeepGEMM runner，而在 `forward_normal` 里走 `ContinuousGroupedGEMM`：`srt/layers/moe/ep_moe/layer.py:442,452-456`、`kernels/ops/moe/ep_moe_kernels.py:3041-3073`。
- `swiglu_limit` 在 silu+量化之前截断 gate/up：`srt/layers/moe/ep_moe/layer.py:535-540`。
- 与 LL 的 W4A8 是两条 kernel，不能混用（LL 断言见 `srt/layers/moe/moe_runner/deep_gemm.py:411-416`）。

### EPLB：int32 表 + 融合 remap
- 物理映射表改 int32，省掉每层一次 cast：`srt/eplb/expert_location.py:669-680`。
- 融合 kernel 一次做 gather remap + padded 行置 -1：`srt/eplb/eplb_remap_fused.py:44-135`；调用点 `srt/layers/moe/topk.py:1771-1785`。
- 开关是裸 `os.getenv("SGLANG_EPLB_FUSED_REMAP")`、未登记 `environ.py`（`srt/eplb/eplb_remap_fused.py:35-41`）；只在 `ep_dispatch_algorithm=="static"` 生效（`:105-106`）。
- 仅当未显式设置 `ep_dispatch_algorithm` 时，无 a2a 后端才会解析成 `dynamic`（`srt/arg_groups/parallel_hook.py:705-714`）；显式 static/lp 但无 a2a 会直接 ValueError（`:718-727`），融合路径不会静默启用。

### DeepEP 包选择与 mnnvl
- 包探测 `mxmesh` 优先，其次 `deep_ep`，都没有抛 `FileNotFoundError`：`srt/layers/moe/token_dispatcher/deepep.py:90-103`。
- LL dispatch 的 `topk_weights` 只在 `enable_mxmesh` 时下传（`deepep.py:1017`）；`deep_ep` 的 buffer 不接受该参数。
- 只有非 MACA 且 CUDA major ≠ 12 时才追加 `use_fabric`（`:326-327`）。

## 开关与默认值

| 开关 | 默认 | 作用 | 位置（cr1，除注明） |
|---|---|---|---|
| `SGLANG_ENABLE_JIT_DEEPGEMM` | False | 决定 normal 是否走现代契约 | `srt/environ.py:1255`；MACA+fp8 DSV4 自动 True（`srt/arg_groups/deepseek_v4_hook.py:53-62`） |
| `ENABLE_MCTLASS_FUSED_MOE_PYTHON_API` | `"1"`（且 is_maca） | mctlass vendor 分派总闸 | `srt/layers/moe/moe_runner/triton_utils/fused_moe.py:163-165` |
| `MX_DEEPEP_DISPATCH_PACK_ALIGN_SIZE` | 256 | dispatch packed 宽度对齐 | `srt/environ.py:747` |
| `SGLANG_EPLB_FUSED_REMAP` | 0 | EPLB 融合 remap + mask | `srt/eplb/eplb_remap_fused.py:35` |
| `--moe-a2a-backend deepep` + `--deepep-mode` | auto | normal / low_latency 选择 | `srt/layers/moe/utils.py:650-673` |
| `SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT` | False | normal dispatch 前量化（仅 0522） | 0522 `srt/environ.py:1077`；模块级读取 `deepep.py:84`，import 后 override 无效 |
| `SGLANG_ENABLE_SHARED_EXPERTS_MULTI_STREAM` | False | shared experts 多流 | cr1/0522 `srt/environ.py:1351`，读取 `srt/models/deepseek_v2.py:700` |
| `SGLANG_OPT_MOE_QUANT_ONCE` | False | MoE 量化只做一次（upstream/common 开关） | cr1/0522 `srt/environ.py:1369`，`srt/models/deepseek_v2.py:1776-1794` |

## 代码位置

| 关注点 | 文件（行号为 cr1） |
|---|---|
| normal 契约与判定 | `srt/layers/moe/utils.py:658-673`、`srt/layers/moe/ep_moe/layer.py:199-218` |
| dispatch/combine 对齐 | `srt/layers/moe/token_dispatcher/deepep.py:773-780,806-848` |
| counting-sort | `kernels/ops/moe/ep_moe_kernels.py:212-292` |
| mctlass 分派 | `kernels/ops/moe/fused_moe_triton_kernels.py:978-1050` |
| masked runner | `srt/layers/moe/moe_runner/deep_gemm.py:444-608` |
| EPLB | `srt/eplb/expert_location.py:669-680`、`srt/eplb/eplb_remap_fused.py:35-135` |
| 包选择 / mnnvl | `srt/layers/moe/token_dispatcher/deepep.py:90-103,115-121,309-327` |

## 限制与坑

- 三处 normal 判定必须同源（`srt/layers/moe/utils.py:658-673` 供 `ep_moe/layer.py` 与 `deepep.py` 共用）；否则 modern/legacy 路径不一致。
- W4A8 EP 不能靠 `auto→TRITON`，必须走 DeepGEMM masked 或 normal 的 `GroupedGemmRunner`；TRITON 只适用于 standard dispatch。
- counting-sort 不保证专家内顺序，依赖“排序结果顺序”的下游逻辑会错（`kernels/ops/moe/ep_moe_kernels.py:212-216`）。
- `SGLANG_EPLB_FUSED_REMAP` 是裸 env，无法被 `envs.*.override` 覆盖，改值必须重启（`srt/eplb/eplb_remap_fused.py:35-41`）。

## 分支差异

| 能力 | cr1 | 0522 |
|---|---|---|
| normal 判定含 Mxfp4 | 否，mxfp4 走单独 elif（`srt/layers/moe/ep_moe/layer.py:230-238`） | 是，并入同一分支（0522 `:201-213`） |
| dsv4 int8-w8a8 + fused_quant | 不支持（`srt/layers/moe/moe_runner/deep_gemm.py:463,470-472`） | masked INT8 接受已量化输入（0522 `srt/layers/moe/moe_runner/deep_gemm.py:482-499`） |
| Kimi-K3 W4A8 SiTU / FP4 W4A16 | SiTU 无；mx_fp4 基础路径有（`deep_gemm.py:1134`） | SiTU：0522 `deep_gemm.py:508-605`；mx_fp4 基础路径同有（0522 `:1175`），0522 增量是 SiTU 乘（`:1221` → `:2154`）。`ENABLE_MACA_SGLANG_FUSED_MOE_MCTLASS_W4A16` 两线都定义（cr1 `environ.py:1011`、0522 `:1008`），当前代码没有读取点，不构成开关门控 |
| `SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT` | 无此变量 | 有（0522 `srt/environ.py:1077`） |
| counting-sort / EPLB int32 / 融合 remap | 有（`ep_moe_kernels.py:212-292`、`eplb_remap_fused.py`） | 无：仍 `torch.sort(stable=True)` + `searchsorted`（0522 `ep_moe_kernels.py:214`），map dtype 随输入，无 `SGLANG_EPLB_FUSED_REMAP` |
| DeepEP 包选择 | 两线同构 | 同实现 |

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Source pages: [metax/commit-moe](../../../sources/metax/commit-moe.md), [metax/commit-misc](../../../sources/metax/commit-misc.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md)
<!-- commit-provenance:end -->
