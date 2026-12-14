---
id: topic-common-vs-metax
title: 共性 / 沐曦特有 / 分支知识地图
type: topic
scope:
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
  knowledge: mixed
tags: [architecture, compatibility, maca, cr1, v0522, branch-split]
confidence: verified
evidence_level: synthesized
verified_at: '2026-11-27'
related:
  - topic-maca-overview
  - topic-maca-differences
  - topic-maca-platform
  - topic-maca-deploy-checklist
sources: [src-metax-docs, doc-main-guide, upstream-metax-misc]
---

# 共性 / 沐曦特有 / 分支知识地图

这份 wiki 同时承载三类知识，读之前先确认你要的是哪一类：

| 标签 | 含义 | 判断方法 |
|---|---|---|
| `common` | upstream SGLang 通用机制/flag，沐曦没有改代码路径 | 结论能在 upstream 代码中找到；MACA 只在“差异”注里出现 |
| `metax` | 依赖 `is_maca()` / `MX_*` / `mcoplib` / `mctlassEx` / MACA 驱动/硬件，或沐曦 patch | 现象只在 MACA 出现；开关名带 `MX_`；MACA 分支替换了 upstream 逻辑 |
| `branch` | 只在 cr1 或 0522 之一成立，或页面主体就是两条分支的差异 | 同一问题在另一条分支行为不同 |
| `mixed` | 同页同时有实质 common 与 metax/branch，两部分不能互相替代 | 同一页里 common 与 metax/branch 分节写，不混在一句 |

页面 frontmatter 的 `scope.knowledge` / `knowledge_scope` 记录这个标签；
`python3 scripts/kb.py query "<问题>" --scope common|metax|branch|mixed` 可按标签过滤。
拿不准时标 `mixed`，不要把一个 upstream 机制写成沐曦结论。

## 1. 按子系统看

| 子系统 | 共性（upstream） | 沐曦差异（MACA / patch） | 分支差异 | 页面 |
|---|---|---|---|---|
| 平台/后端 | `is_cuda()` 的 CUDA 语义 | `is_maca()` 判据、`mx-smi`、MACA 驱动/warp64 | cr1 支持 MACA torch 2.10（`torch>=2.9`）；0522 钉 `torch==2.14.1` | `platform.md`、`differences.md` 的 upstream 对照 |
| 构建/内核 | CUDA graph、PDL、通用 Triton 路径 | `mcoplib`、`mctlassEx`、`MX_OPT_*`、AOT/JIT 门控 | cr1/0522 构建脚本与 torch ABI 不同 | `build.md`、`kernels.md` |
| Attention | DSV4 稀疏 attention、MLA/DSA 的通用机制 | MACA 64-lane、`MX_OPT_*`、FlashMLA 适配 | 0522 v41 indexer 路径 | `attention.md` |
| KV / HiCache | KV 字节几何、paged KV、HiCache 通用流程 | MACA host register/地址翻译、pin memory 开关 | cr1 的 allocator 键 vs 0522 的 `SGLANG_HICACHE_USE_PIN_MEMORY` | `kv-memory.md`、`pd-hicache.md` |
| 量化 | compressed-tensors、通用 W4A8/W8A8 概念 | `mctlassEx` masked GEMM、`MX_ENABLE_FUSE_*`、JIT DeepGEMM | W4A8-INT8 的选路与默认值 | `quantization.md` |
| MoE / DeepEP | DeepEP 现代契约、EP dispatch/combine | mctlassEx 分派、EPLB int32 remap、counting-sort | cr1-only 的 EPLB/counting-sort | `moe.md`、`distributed.md` |
| 投机 | EAGLE/DSpark 通用 draft→verify 流程 | online C128、DeepEP/SWA/HiSparse 的 MACA 门控 | 0522 Kimi K2.5 EAGLE3 | `speculative.md` |
| 服务/部署 | warmup、health、weight loader、benchmark | `MX_ENABLE_WARMUP_OUTPUT` 等沐曦开关 | 部署清单按分支能力组织 | `serving.md`、`deploy-checklist.md` |

## 2. 共性页面

Metax 目录下没有纯 upstream 页面：通用机制在 `knowledge/generic/`。`cap-qwen-workspace` 标 `mixed`（upstream 的 workspace 预算逻辑 + fork 的 Qwen3.5 架构行）。

## 3. 只讲沐曦特有的页面

这些页面的结论是沐曦 patch 或只对 MACA 生效；换回 upstream/ROCm/CUDA 不成立：

- 平台/构建：`topic-maca-platform`、`topic-maca-build`、`topic-maca-kernels`。
- 量化/内核：`cap-w4a8-ll`、`cap-w8a8-ll`、`cap-jit-deepgemm`、`cap-fused-quant`、`cap-num-blocks`。
- MoE/分布式：`cap-eplb-remap`、`cap-dspark`、`cap-online-c128`、`cap-minimax-qknorm`。
- KV/HiCache：`cap-hicache-maca`、`cap-mooncake-ssd`、`cap-kv-geometry`、`cap-int8-kv`、
  `cap-swa-ring`、`cap-engram`。
- 服务/调度：`cap-warmup`、`cap-pd-peer-draft`、`cap-prefill-delayer`、`cap-load-workers`。
- 坑：`pitfall-mcoplib-import`、`pitfall-mooncake-shared-dir`、`pitfall-sbo-device-whitelist`、
  `pitfall-warmup-output-change`、`pitfall-dspark-deepep-v2`、`pitfall-hicache-group-bytes`、
  `pitfall-hisparse-constraints`、`pitfall-engram-shared-host-mem`、`pitfall-int8-kv-not-smaller`、
  `pitfall-pd-swa-mismatch`。
- 配置：`recipe-build-wheel`、`recipe-dspark-pd`、`recipe-dsv4-w4a8-tp8-pd`、`recipe-hicache-mooncake`。
- 硬件/假设：`hw-c500`、`hw-c550`、`hw-c600u`、`hyp-c550-fp4`、`hyp-c550-perf`。

## 4. 混写页面怎么读

以下页面同时有共性和沐曦内容，标为 `knowledge_scope: mixed`；读时先分清哪些小节是 upstream 机制、哪些是沐曦补丁：

- `attention.md`：upstream DSV4 稀疏 attention vs `MX_OPT_*` / 0522 v41 indexer。
- `kv-memory.md`：通用 KV 几何 vs MACA allocator / Engram / PCP。
- `moe.md`：DeepEP 现代契约 vs mctlassEx / EPLB / counting-sort。
- `quantization.md`：compressed-tensors 格式 vs mctlassEx / JIT / 分支选路。
- `speculative.md`：EAGLE/DSpark 通用流程 vs online C128 / MACA 门控。
- `pd-hicache.md`：PD/HiCache/Mooncake 通用流程 vs MACA host register / 分支处理。
- `serving.md`：warmup/health/loader 通用机制 vs `MX_ENABLE_WARMUP_OUTPUT`。
- `distributed.md`：DCP/上游调度机制 vs `mxmesh`/`is_maca`；prefill delayer 与 TP QKNorm 是沐曦 patch。
- `common-vs-metax.md`：本页本身是三张地图。
- `cap-deepep-normal`、`cap-index-cache`、`cap-sbo-overlap`、`cap-hisparse`、`cap-grammar-cache`、
  `cap-qwen-workspace`。

## 5. 分支差异的单独入口

- `differences.md`：cr1 / 0522 / upstream / vLLM-MetaX 的总对照。
- `pitfall-branch-capability-mismatch`：只在一条分支成立的能力/配置差异。
- `cap-numa`：MACA 自动 NUMA 绑核只在 0522，cr1 只有 NVML/XPU 分支。
- `deploy-checklist.md`：按分支能力组织的部署检查。

## 6. 查询示例

```bash
# 只看 upstream 通用机制（generic 目录）
python3 scripts/knowledge_query.py search "prefix cache" --platform c500

# 只看沐曦特有实现
python3 scripts/kb.py query "mctlassEx W4A8" --scope metax

# 只看 cr1/0522 差异
python3 scripts/kb.py query "cr1 vs 0522" --scope branch

# 看混写页面
python3 scripts/kb.py query "DeepEP normal" --scope mixed
```

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md), [metax/commit-misc](../../../sources/metax/commit-misc.md)
<!-- commit-provenance:end -->
