---
id: topic-maca-differences
title: cr1 / 0522 / 上游 / vLLM-MetaX 差异对照
type: topic
scope:
  knowledge: branch
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [compatibility, architecture, maca, cr1, v0522, branch-split, upgrade, hardware]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-platform, topic-maca-build, topic-maca-kernels, hw-c500, hw-c550, hw-c600u]
sources: [src-metax-docs, doc-main-guide, upstream-metax-build, upstream-metax-dist, upstream-metax-misc]
---

# cr1 / 0522 / 上游 / vLLM-MetaX 差异对照

结论：cr1（`release/v0.5.22-cr1`，`5e6ce8f9`）与 0522（`release/v0.5.22`，`dab23465`）互不为祖先，cr1 不是 0522 的超集；相对上游 sglang，本 fork 用注释停用了多处上游逻辑并新增 MetaX 算子与环境变量；与 vLLM-MetaX 只做开关/变量对照，变量名、开关和算子包不能混用。

## cr1 与 0522 的能力分叉

| 能力 | cr1 | 0522 | 证据（tip） |
|---|---|---|---|
| build torch / Rust tch | `>=2.9` / 0.23 | `==2.14.1` / 0.24 | `python/pyproject.toml:6`、`rust/sglang-radix-tree/Cargo.toml:27` |
| Rust torch 门限 | `(2,9)` | `(2,11)` | `python/sglang/srt/rust_extensions/torch_build.py:15-16` |
| MACA 自动开 JIT DeepGEMM | 是（fp8 checkpoint，同时关预编译） | 是（fp8；deepseek_v41 另开 TOPK_V2 并关预编译） | cr1 `python/sglang/srt/arg_groups/deepseek_v4_hook.py:53-62`；0522 tip 同文件 `:54-67` |
| DSV4 `MX_OPT_*` 默认值 | 四个 True | 四个 True | `python/sglang/srt/environ.py:755-758`；0522 tip 同段 `:751-754` |
| `MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS` | 是 | 否 | `python/sglang/srt/environ.py:750-752` |
| GLM DSA / Kimi-K3 INT8 KV | 否 | 是 | src-metax-docs §4（GLM/Kimi INT8 KV）；K3 切分另见 §12 |
| `SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT` | 否 | 是 | 0522 tip 的 `python/sglang/srt/environ.py:1077` |
| `dsv4_index_cache_kind()` 统一解析 | 否 | 是 | 0522 新增 `layers/attention/dsv4/index_cache_kind.py` |
| `SGLANG_K3_ATTN_TP_SHARDED_*` | 否 | 是 | 0522 `environ.py:1920`（`SGLANG_K3_ATTN_TP_SHARDED_SHARED_EXPERTS=True`）、`:1922`（`..._LATENT_PROJ=True`） |
| K3 W4A8 SiTU / FP4 W4A16 | 部分 | 部分 | SiTU 仅 0522（0522 `deep_gemm.py:518-521`）；mx_fp4 W4A16 基础路径两线都有（cr1 `:434-437`、`:1134`；0522 `:446`、`:1175`），0522 增量是 SiTU 乘（0522 `:1220-1226` → `:2154`） |

- `MX_OPT_*` 与 MACA 自动开 JIT DeepGEMM 在两条 tip 都有，默认同为 True；差异只在触发条件（0522 对 deepseek_v41 还自动开 TOPK_V2）。

## cr1 独占的细节

- torch 2.10 只在 cr1：build 声明 `torch>=2.9`（`python/pyproject.toml:6`），Rust 门限降到 `(2,9)`（`python/sglang/srt/rust_extensions/torch_build.py:15-16`），`tch` 钉 0.23（`rust/sglang-radix-tree/Cargo.toml:27`）。
- JIT DeepGEMM 自动开启两分支都有：两者都在 `is_maca` 且 `quant_method=="fp8"` 时置 True；cr1 同时对任意 fp8 checkpoint 关闭预编译（`python/sglang/srt/arg_groups/deepseek_v4_hook.py:53-62`），0522 只在 `model_type=="deepseek_v41"` 时关预编译并额外开 `SGLANG_OPT_USE_TOPK_V2`（0522 tip 同文件 `:54-67`）。
- DSV4 四个热点开关两分支都默认 True（`python/sglang/srt/environ.py:755-758`；0522 tip `:751-754`）；W4A8 masked down-GEMM 的网格覆盖开关 `MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS` 只在 cr1（`:750-752`，0522 无定义）。
- cr1 的 W4A8 激活只支持 SiLU（`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:505-509`），没有 0522 的 SiTU 乘；mx_fp4 W4A16 的基础路径两线都有（cr1 `:1134`，提交 d1c35bee3 在 cr1 且不在 0522）。

## 0522 独占的细节

- GLM/Kimi 的 INT8 主 KV、Engram Hadamard 旋转、`dsv4_index_cache_kind()`、K3 TP 切分只在 0522（分支总表见 metax-sglang-dev-differences §1.1；INT8 KV 另见 capabilities §4）。代码侧：0522 有 `dsa_kv_cache_store_int8`（0522 tip 的 `python/sglang/srt/layers/attention/dsa_backend.py:546-556`）与 `kernels/ops/kvcache/kimi_k3_int8.py`，cr1 两者都没有；Hadamard 在 0522 的 `python/sglang/jit_kernel/hadamard_tilelang/`，cr1 无该目录。
- GLM-5.3-flash 的 row-chunk 入口参数两分支不同：0522 传 `q_fp8=q_fp8_or_i8`（`python/sglang/srt/layers/attention/dsa/dsa_indexer_kpool.py:1300`），cr1 传 `q_fp8=k_u8_or_i8`（`:1299`）。
- 0522 的 W4A8 把激活扩到 SiLU/SiTU（0522 tip 的 `deep_gemm.py:518-521`），并在既有的 masked mx_fp4 路径上增加 SiTU 乘（`:1220-1226` → `_varlen_deep_gemm_situ_mul_w4a16` `:2154`）；mx_fp4 路径本身不是 0522 新增（cr1 `:1134`）。
- 不能把 0522 的 INT8 KV 文档套到 cr1：cr1 的 DSA 仍只允许 bf16/fp8（src-metax-docs §4）。
- MiniMax M2.7 与 DeepSeek R1 的 MACA 使能：cr1 提交 `324db46da`、0522 提交 `ac489a7d85`（64 文件，+2131/−444），覆盖 MiniMax M2.7 FP8 TP8/EP8、W8A8 TP8/DP8 与 DeepSeek R1 W4A8 61 层 TP8；提交说明明确未做精度/性能验证。两个提交同时带出 `SGLANG_ENABLE_SHARED_EXPERTS_MULTI_STREAM`（两 pin `environ.py:1351`）与 `MX_ALLREDUCE_SYNC`（cr1 `environ.py:916`、0522 `:913`）。

## 与上游 sglang 的差异

- Rust TreeCore 与 `rust_extensions` 是本 fork 能力，上游 main 没有这两个目录（`git ls-tree origin/main rust/` 为空）；torch 2.10 支持只能按本仓分支判断（build 簇 §1）。
- 依赖策略不同：上游声明 flashinfer/flash-attn 等算子包，本 fork 改成“镜像供算子库 + pip 只管 Python 依赖”（docs build 簇 §3）；JIT 侧还为 MetaX FlashInfer 放行缺失的 spdlog 头（`python/sglang/kernels/jit/utils/deps.py:70-82`）。
- 多处上游逻辑被注释停用，合并时不能整段照搬：
  - `forward_normal` 的 packed 解包被注释（`python/sglang/srt/layers/moe/ep_moe/layer.py:485-492`）。
  - NVIDIA HiSparse inline-asm 传输被注释（`python/sglang/kernels/jit/csrc/kvcacheio/hisparse_spec.cuh:310-365`）。
- 同名 env 两处定义：cr1 的 `SGLANG_DSPARK_SEPARATE_EMBED_AND_LMHEAD` 在 `python/sglang/srt/environ.py:553` 与 `:556` 各定义一次（0522 只有 `:554` 一条），读取以后定义的为准。
- 算子接口扩展：MACA 的 DeepGEMM wrapper 多一个 `backend="mctlassEx"|"torch_bf16"` kwarg（`python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:55-62`），上游 API 不接受。

## 与 vLLM-MetaX 的开关对照（仅对照）

| 维度 | sglang（MACA） | vLLM-MetaX |
|---|---|---|
| 环境变量前缀 | `SGLANG_*` / `MX_*` | `VLLM_*` / `MACA_VLLM_*` |
| 预编译算子 | `SGLANG_USE_MCOPLIB`（默认 True） | `USE_PRECOMPILED_KERNEL` |
| 可见性变量 | 主要 `CUDA_VISIBLE_DEVICES`，MACA 运行时兼容 `MACA_VISIBLE_DEVICES` | 插件同时认 `CUDA_*` / `MACA_VISIBLE_DEVICES` |
| MoE 后端 | mctlassEx / DeepGEMM / DeepEP normal 或 LL | mctlass fused MoE / DeepGEMM |
| CUDA Graph 开关 | `--cuda-graph-backend-{decode,prefill}`、`--cuda-graph-max-bs-decode` | `--enforce-eager`、`MACA_GRAPH_LAUNCH_MODE` |
| PD connector | Mooncake / NIXL / HiCache | PyNccl / P2pNccl / LMCache / Mooncake |
| 索引缓存 dtype | `SGLANG_DSV4_INDEX_CACHE_TYPE` / `SGLANG_DSA_INDEX_CACHE_TYPE` | 无对应 |

- 两套栈可复用的是硬件知识（warp=64、无 FP8、shared 64KB 等）；变量名、默认值、算子包不可互换（指南 §9.2）。

## 分支判定检查清单

1. 先确认目标分支 tip：cr1=`5e6ce8f9`，0522=`dab23465`；两者互不为祖先。
2. 需要 torch 2.10 / Rust tch 0.23（build-system `torch>=2.9`、tch 0.23）：只能选 cr1；自动 JIT DeepGEMM 两分支都有，不是选分支依据。
3. 需要 GLM/Kimi INT8 KV、K3 TP 切分、`dsv4_index_cache_kind()`：只能选 0522。
4. cherry-pick 上游或另一分支前，按 subject/patch-id 查重，并逐条检查被注释停用的上游逻辑。
5. DP attention 用 `--attn-dp-size N`；`--enable-dp-attention` 已废弃（旧拼写会被 `parallel_hook.py:38-61` 翻译，但新部署不要用）。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Pinned commits cited by this page:
  - [`d1c35bee3`](https://github.com/MetaX-MACA/sglang/commit/d1c35bee3ed282c90a03fc74dd878a23d8ef58d5) — release/v0.5.22-cr1, 2026-09-10
  - [`324db46da`](https://github.com/MetaX-MACA/sglang/commit/324db46da185194ce231e8c53b86eeaba4df0614) — release/v0.5.22-cr1, 2026-10-30
  - [`ac489a7d8`](https://github.com/MetaX-MACA/sglang/commit/ac489a7d85e40d3df0d66afd5b065980b840e609) — release/v0.5.22, 2026-10-30
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md), [metax/commit-build](../../../sources/metax/commit-build.md), [metax/commit-dist](../../../sources/metax/commit-dist.md), [metax/commit-misc](../../../sources/metax/commit-misc.md)
<!-- commit-provenance:end -->
