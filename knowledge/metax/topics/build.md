---
id: topic-maca-build
title: MACA 构建差异与工具链（cr1 / 0522）
type: topic
scope:
  knowledge: metax
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [build, compatibility, maca, cr1, v0522, mcoplib, mctlassex, jit, aot, upgrade]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-platform, topic-maca-kernels, topic-maca-differences, pitfall-mcoplib-import]
sources: [upstream-metax-build, src-metax-docs, doc-main-guide]
---

# MACA 构建差异与工具链（cr1 / 0522）

结论：在 cr1 与 0522 两条分支中，cr1 是唯一支持 MACA torch 2.10 的分支（build 声明 `torch>=2.9`、tch 0.23），0522 仍钉 `torch==2.14.1`、tch 0.24；MACA 的 AOT 在默认 `SGLANG_USE_MCOPLIB=True` 下短路成“只装 Python wrapper”，native 算子来自 mcoplib；JIT 走 `$MACA_PATH/tools/cu-bridge`。跨分支套构建脚本必失败。

## 分支基线

| 项目 | cr1 | 0522 | 证据（分支 tip） |
|---|---|---|---|
| build-system torch | `>=2.9` | `==2.14.1` | `python/pyproject.toml:6` |
| 运行期 torch 依赖 | 不声明 | 不声明 | 两分支 `[project].dependencies` 均无 torch（`python/pyproject.toml:24-26`），由镜像提供 |
| Rust `tch` | `=0.23.0` | `=0.24.0` | `rust/sglang-radix-tree/Cargo.toml:27` |
| `_MIN_SUPPORTED_TORCH` | `(2,9)` | `(2,11)` | `python/sglang/srt/rust_extensions/torch_build.py:15-16` |
| torchcodec | `0.15.0` | `0.15.0` | `python/pyproject.toml:90` |
| Rust 工具链 | 1.92 | 1.92 | `rust/rust-toolchain.toml:1-4` |

- cr1 的 Rust 门限上限仍是 `(2,14)`（`python/sglang/srt/rust_extensions/torch_build.py:15-16`），越界抛 RuntimeError；`-std=c++20` 只在 torch ≥ 2.12 追加（`:96-102`）。
- 0522 的 torch 2.14.1 与 cr1 的 2.10 ABI 不同，mcoplib/mctlassEx 也随镜像绑定，不能只换 Python 包（推断；依据是 mcoplib 与 MACA/torch ABI 绑定，未做跨版本加载测试）。

## AOT：MACA 默认短路到 mcoplib

- 进入 native 编译前先判 `use_mcoplib(is_maca(torch_version) or torch_version == "unknown")`，成立时只执行 Python wrapper 的 `setup()` 后 `sys.exit(0)`（`python/sglang/kernels/aot/setup.py:45-49`）。
- 开关读取 `SGLANG_USE_MCOPLIB`，默认取传入的 default（`python/sglang/kernels/aot/python/sgl_kernel/platform.py:14-16`），运行时同一默认 True（`python/sglang/srt/environ.py:1009`）。
- 关掉 mcoplib 才走真编译：`-DUSE_MACA=1`、`-include sgl_kernel/maca_compat.h`（`python/sglang/kernels/aot/setup.py:88-91`），include 里加 `$MACA_PATH/include`（`:54`、`:80`）。
- wheel 版本串为 `+maca$MACA_AI_VERSION.torch<ver>`（`python/sglang/kernels/aot/setup.py:36-37`）；`MACA_AI_VERSION` 默认 `0.0.0.0`（`python/sglang/_build_version.py:5-6,22-29`）。

## JIT：cu-bridge + cucc

- 编译器根在 MACA 上回落到 `$MACA_PATH/tools/cu-bridge`（`python/sglang/kernels/jit/utils/compile/toolchain.py:35-53`），`maca_home()` 从 `cu-bridge/bin` 反推 MACA 根（`:74-95`）。
- target 由检测到的 capability 生成 `-gencode=arch=compute_X,code=sm_X`（`python/sglang/kernels/jit/utils/compile/toolchain.py:159-170`）；MACA 报 `(8,0)`，即 `sm_80`，与“只支持 sm_80 及以下”一致（指南 §1.2）。
- 编译 flags 追加 `-include sgl_kernel/maca_compat.h`（`:183-189`）；链接追加 `-L$MACA_PATH/lib`、`-L.../lib64`、`-lruntime_cu`（`:199-220`）。
- `maca_compat.h` 只补 cu-bridge 缺的 `__grid_constant__` 限定符（`python/sglang/kernels/jit/include/sgl_kernel/maca_compat.h:1-10`）。

## import 硬依赖：mcoplib / mctlassEx / mxmesh

- `mcoplib` 是硬依赖：`python/sglang/srt/layers/layernorm.py:49-51` 无条件 `from mcoplib.custom_ops import ...`，未装即 ImportError；`SGLANG_USE_MCOPLIB` 控制的是使用路径，不是这条 import。
- `mctlassEx` 缺失时 DeepGEMM wrapper 退到 `backend="torch_bf16"`（`python/sglang/srt/layers/deep_gemm_wrapper/entrypoint.py:55-62`）。W4A8 masked GEMM 自己还有三道门：非 SiLU 激活在 `deep_gemm.py:503-506` 抛 “supports SiLU only”；非 MACA 在 `:507-508` 抛 “requires MACA mctlassEx”；MACA 缺包则在 `:509` 的 `from mctlassEx import MaskedGroupedGEMM` 处 ImportError。
- `mxmesh` 优先、`deep_ep` 次之，两者都没有则 `FileNotFoundError`（`python/sglang/srt/layers/moe/token_dispatcher/deepep.py:90-102`）；该检查在首次初始化 DeepEP 时发生。
- FlashInfer 不由依赖表声明，MACA 镜像必须自带；JIT 侧为 MetaX FlashInfer 单独放行缺失的 spdlog 头（`python/sglang/kernels/jit/utils/deps.py:70-82`）。
- `flash_mla` 也是硬依赖：MACA wrapper 在 `python/sglang/kernels/aot/python/sgl_kernel/flash_mla.py:9-23` 顶层 `import flash_mla`，缺包直接报 “Failed to load the MACA flash_mla package”；dense FP8 KV 的 metadata/kvcache 调用在 `:76-90`、`:161-193`，后端入口 `python/sglang/srt/layers/attention/flashmla_backend.py:13`。

## 打 wheel

- 必须 `python -m build --wheel --no-isolation` 或 `pip wheel --no-build-isolation --no-deps`；隔离构建会从 PyPI 拉 CUDA torch（docs build 簇 §1）。
- Rust 扩展需 `CXXFLAGS` 带 `-DUSE_MACA -I/opt/maca/include`；构建器对已有 `CXXFLAGS` 做追加，并用 `CC_SHELL_ESCAPED_FLAGS=1` 保住带空格路径（`python/sglang/srt/rust_extensions/torch_build.py:92-102`）。
- 可用 `SGLANG_BUILD_RUST_EXTS` 裁剪 Rust 扩展，取值 `all`/`none`/逗号子串，空列表项报 ValueError（`python/setup.py:47,188-210`）。
- 校验 rustc 版本：`readelf -p .comment <...>/rust_tree_core/mem_cache*.so`（docs build 簇 §1）。

## 版本串与硬钉依赖

- 版本策略：`BASE_VERSION="0.5.22"`（`python/sglang/_build_version.py:5-6`），输出 `{ver}+{commit}-maca{MACA_AI_VERSION}`（`:22-29`）；setuptools_scm 用 `--scm-describe`、`fallback_version="0.5.22"`。
- 硬钉：`compressed-tensors==0.15.0.1`（`python/pyproject.toml:34`）、`numpy==1.26.4`（`:58`）、`pyarrow==25.0.1`（`:69`）、`tilelang>=0.1.12`（`:84`）、`tokenizers>=0.23.1,<0.24`（`:86`）、`torchao==0.9.0`（`:88`）、`transformers==5.16.1`（`:93`）。
- `numpy` 与 `pyarrow` 是成对约束（`:69` 注释：PyArrow 26 需 NumPy≥2）；擅自升级即破。
- `sglang-kernel==0.4.9` 保留（`python/pyproject.toml:81`）；本地 MACA wheel 的 `0.4.9+maca...` 因 PEP 440 local 段被忽略而满足该 pin。

## 构建检查清单

1. 先确认目标分支：torch 2.10 只能选 cr1；0522 需 2.14.1 镜像。
2. 默认镜像必须带 mcoplib、mctlassEx、mxmesh、MetaX FlashInfer；缺 mcoplib 连 import 都过不了。
3. wheel 构建一律 no-isolation，Rust 扩展检查 `CXXFLAGS` 与 rustc 1.92。
4. 构建后核对版本串里的 `maca<MACA_AI_VERSION>` 与 `.torch<ver>`，避免把两个分支的 wheel 混装。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/commit-build](../../../sources/metax/commit-build.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md)
<!-- commit-provenance:end -->
