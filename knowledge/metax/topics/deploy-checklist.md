---
id: topic-maca-deploy-checklist
title: 部署前检查与症状排查顺序
type: topic
scope:
  knowledge: branch
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [build, serving, reliability, compatibility, startup-failure, pd-disaggregation, hicache, cr1, v0522, maca]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-spec, topic-maca-pd-hicache, topic-maca-serving, topic-maca-distributed, pitfall-branch-capability-mismatch, pitfall-pd-swa-mismatch, pitfall-hicache-group-bytes, pitfall-mooncake-shared-dir, pitfall-warmup-output-change, pitfall-sbo-device-whitelist, pitfall-mcoplib-import]
sources: [upstream-metax-build, upstream-metax-pd, upstream-metax-server, upstream-metax-memory, upstream-metax-dspark, upstream-metax-misc, src-metax-docs, doc-main-guide]
capability_ids: [cap-pd-peer-draft, cap-hicache-maca, cap-mooncake-ssd, cap-jit-deepgemm]
---

# 部署前检查与症状排查顺序

本页是 cr1（HEAD `5e6ce8f9`）/0522（`dab23465`）上线前的检查清单与按症状的排查顺序。路径前缀：`srt/` = `python/sglang/srt/`，`kernels/` = `python/sglang/kernels/`；未实测收益标“待验证”。

## 部署前检查

1. **分支能力先对齐。** cr1 与 0522 互不为祖先：0522 独有 `dsv4_index_cache_kind()`（`0522 srt/layers/attention/dsv4/index_cache_kind.py:46-58`）、Kimi-K3 INT8 KV（`0522 kernels/ops/kvcache/kimi_k3_int8.py:12-41`）、DSA packed KV 的 INT8 格式（`0522 kernels/ops/attention/dsa/kv_cache_layout.py:28-35`）、normal dispatch 前 INT8 量化（`0522 srt/environ.py:1077`）。cr1 独有 HiCache 主机内存分配修复（`srt/mem_cache/pool_host/common.py:364-375`）。目标分支没有的能力不要按另一条分支的文档配，见 `pitfall-branch-capability-mismatch`。
2. **构建版本与 wheel。** cr1 的 build-system 是 `torch>=2.9`（`python/pyproject.toml:6`），0522 是 `torch==2.14.1`；Rust 门限分别为 `(2,9)`/`(2,11)`（`srt/rust_extensions/torch_build.py:15-16`）。必须 `--no-build-isolation` 打 wheel，否则会从 PyPI 拉 CUDA torch；Rust 扩展的 `CXXFLAGS` 由用户带 `-DUSE_MACA -I/opt/maca/include`，`torch_build.py:96-102` 只额外追加 `-std=c++20` 与 `-include sgl_kernel/maca_compat.h`；AOT 的 `-DUSE_MACA=1` 写死在 `kernels/aot/setup.py:89`（构建说明见 `upstream-metax-build`）；`tch` 版本钉在 `rust/sglang-radix-tree/Cargo.toml:27`。版本串由 `MACA_AI_VERSION` 拼成 `0.5.22+<commit>-maca<ver>`（`python/sglang/_build_version.py:22-29`）。
3. **镜像自备算子库。** 依赖表不声明 FlashInfer/FlashMLA/mcoplib；`SGLANG_USE_MCOPLIB=True`（`srt/environ.py:1009`），而 `layernorm.py` 无条件 import `mcoplib`（`srt/layers/layernorm.py:49-51`），纯净镜像会导入即失败，见 `pitfall-mcoplib-import`。AOT 的 `-DUSE_MACA=1` 写死在 `kernels/aot/setup.py:88-91`。
4. **KV/index 预算按实际 dtype 算。** FP8 主 KV 584 B/token、INT8 608 B、BF16 1024 B（`kernels/ops/attention/dsv4/kv_layout.py:95-114`、`:162-173`）；INT8/BF16 只允许 V4 布局，且 INT8 不比 FP8 省。index 行宽 int8/fp8 132 B、bf16 256 B、fp4 68 B（`srt/mem_cache/deepseek_v4_memory_pool.py:57-63`）。预算代码按 584 B 与 fp4 index 计费（`srt/model_executor/pool_configurator.py:1118`、`:1190-1192`），但 BF16 V4 池实际 1024 B、MACA 默认 index 是 int8→132 B；启动日志的 profiled 容量可能偏乐观，以 `--max-total-tokens` 与实测为准。
5. **PD draft 数必须等于 γ+1。** `SGLANG_PD_PEER_SPECULATIVE_NUM_DRAFT_TOKENS` 默认 5（`srt/environ.py:734`）；γ=5 设 6、默认 γ=7 设 8、非投机 PD 设 0。compress-state 的 draft 数取 `max(local, declared)`，再映射成实际 ring 宽度（`srt/mem_cache/deepseek_v4_memory_pool.py:92-128`、`:66-89`）；SWA ring 取 `sliding_window + max(local, declared-1, 0)`（`:170-178`）。不一致会报 `swa item length mismatch`，见 `pitfall-pd-swa-mismatch`。
6. **HiCache 的 item 字节要对齐 16。** MACA + 非默认 HostTensorAllocator + page-first 时，page-first JIT load-back 要求 `group_bytes % 16 == 0`（`kernels/ops/kvcache/hicache.py:531-539`）；不满足时谓词 warning+False，池构造再抛 `RuntimeError`（`srt/mem_cache/memory_pool_host.py:350-359`、`:922-929`）；默认 HostTensorAllocator 走 wheel reader，不对齐也不会 raise。cr1 额外要求 MACA 自定义 allocator 走 host-register 并标记 PyTorch 自有 pinned buffer（`srt/mem_cache/pool_host/common.py:364-375`）；见 `pitfall-hicache-group-bytes`。
7. **Mooncake SSD 每 rank 独立目录。** 开 SSD offload 时设 `MOONCAKE_ENABLE_SSD_OFFLOAD=1` 与 `MOONCAKE_OFFLOAD_FILE_STORAGE_PATH`（`srt/environ.py:862-863`），代码会在根目录下拼 `rank_{dp}_{tp}_{pp}_{attn_cp}`（`srt/mem_cache/storage/mooncake_store/mooncake_store.py:511-526`）；共享目录会静默截断 bucket，见 `pitfall-mooncake-shared-dir`。
8. **SBO 只用白名单卡型。** combine-down-GEMM 两流重叠只允许 `("MetaX C550","MetaX C500")`，其它名称在首次走到该路径时抛 `ValueError`（`srt/batch_overlap/single_batch_overlap.py:123-124`），见 `pitfall-sbo-device-whitelist`。
9. **监控项就位。** 启动日志看 `Load weight begin. avail mem=`（`srt/model_executor/model_runner.py:1255`）、`KV size`（`srt/model_executor/model_runner_components/kv_pool_runtime.py:196`）、`Capture ... CUDA graph end ... mem usage`（`srt/model_executor/model_runner_components/cuda_graph_setup.py:653-655`）；`/server_info` 的 `internal_states` 带 `weight/kv_cache/graph_memory_usage_gb`（`srt/managers/scheduler.py:1250-1259`）；cache hit rate 在 metrics reporter（`srt/managers/scheduler_components/metrics_reporter.py:811-842`）。prefill 期间用 `mx-smi` 采样空闲显存（见 `doc-main-guide` 第 7 章）。

## 一次性核对命令

```bash
# 1) 分支与构建版本（cr1 应为 torch>=2.9；0522 为 torch==2.14.1）
git rev-parse --short HEAD; sed -n '1,8p' python/pyproject.toml
# 2) 安装后的版本串（应含 commit 与 maca 后缀）
python -c "import sglang; print(sglang.__version__)"
# 3) 关键开关是否显式设置
env | grep -E 'SGLANG_PD_PEER|MX_ENABLE_WARMUP|MOONCAKE_|SGLANG_LOAD_MODEL|SGLANG_HICACHE'
# 4) 启动日志三件套（权重、KV、图）
grep -E "Load weight begin|KV size|Capture .* CUDA graph end" server.log
```

## 按症状排查顺序

| 症状 | 第一步 | 第二步 | 证据/页面 |
|---|---|---|---|
| 启动即 `ImportError: mcoplib` | 确认镜像带 mcoplib，不要用纯净构建 | 检查 `SGLANG_USE_MCOPLIB` | `layernorm.py:49-51`、`pitfall-mcoplib-import` |
| 启动 `RuntimeError`（HiCache） | 算 `group_bytes % 16` | 换兼容 item/layout 或关 page-first | `hicache.py:531-539`、`pitfall-hicache-group-bytes` |
| PD 会话被拒 `swa item length mismatch` | 核对 peer draft 数 = γ+1 | 非投机 PD 显式设 0 | `environ.py:734`、`pitfall-pd-swa-mismatch` |
| 首次 forward `ValueError`（SBO） | `torch.cuda.get_device_name(0)` 是否 C550/C500 | 换卡型或关 SBO | `single_batch_overlap.py:123-124`、`pitfall-sbo-device-whitelist` |
| SSD 落盘后输出异常/数据损坏 | 检查是否多 rank 共享 offload 目录 | 确认每 rank 子目录存在 | `mooncake_store.py:511-526`、`pitfall-mooncake-shared-dir` |
| warmup 首 token 与旧版不同 | 看 `MX_ENABLE_WARMUP_OUTPUT` 是否 True | 需要旧行为设 0 | `decode.py:2600-2605`、`pitfall-warmup-output-change` |
| index cache 精度/布局异常 | 打印进程内实际 type（int8/fp8/fp4/bf16） | 核对 0522 的 `dsv4_index_cache_kind()` 与旧解析器 | `dsv4_index_cache.py:9-18`、`0522 index_cache_kind.py:46-58` |
| 换了分支后能力缺失/报错 | 按上面的分支清单核对 | 回退到包含该能力的分支 | `pitfall-branch-capability-mismatch` |

## 启动后 5 分钟验收

1. 日志确认权重加载后的可用显存（`model_runner.py:1255`），与部署预算对照。
2. 日志确认 KV 池字节（`kv_pool_runtime.py:196`）和每档图捕获的 `mem usage`（`cuda_graph_setup.py:653-655`）。
3. `/server_info` 取 `weight_memory_usage_gb`/`kv_cache_memory_usage_gb`/`graph_memory_usage_gb`（`scheduler.py:1250-1259`）。
4. 压测同时看 cache hit rate（`metrics_reporter.py:811-842`）；命中率骤降说明测的是淘汰而不是内核速度。
5. OOM 复现时用 `mx-smi` 采样空闲显存，对照启动日志的池大小与 per-request 峰值。

## 分支差异

- **构建**：cr1 `torch>=2.9`/`(2,9)`/tch 0.23；0522 `torch==2.14.1`/`(2,11)`/tch 0.24（`pyproject.toml:6`、`torch_build.py:15-16`、`Cargo.toml:27`）。跨分支套构建脚本必失败。
- **能力**：0522 独有 index cache kind、Kimi-K3/DSA INT8 KV、normal INT8 dispatch；cr1 独有 HiCache MACA 分配修复。部署前按 `pitfall-branch-capability-mismatch` 逐条核对。
- **行号偏移**：0522 的 HiCache/PD/服务开关行号与 cr1 相差 1~3 行（见各主题页的分支差异节），语义相同。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/commit-build](../../../sources/metax/commit-build.md), [metax/commit-pd](../../../sources/metax/commit-pd.md), [metax/commit-server](../../../sources/metax/commit-server.md), [metax/commit-memory](../../../sources/metax/commit-memory.md), [metax/commit-dspark](../../../sources/metax/commit-dspark.md), [metax/commit-misc](../../../sources/metax/commit-misc.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md)
<!-- commit-provenance:end -->
