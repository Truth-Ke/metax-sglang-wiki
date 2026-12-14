---
id: topic-maca-serving
title: 服务与启动：warmup、健康检查、权重加载、PP logprob 与启动参数分组
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [serving, observability, reliability, startup-failure, cr1, v0522, maca, server-args]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-deploy-checklist, topic-maca-pd-hicache, pitfall-warmup-output-change]
sources: [upstream-metax-server, upstream-metax-build, upstream-metax-misc, src-metax-docs, doc-main-guide]
capability_ids: []
---

# 服务与启动：warmup、健康检查、权重加载、PP logprob 与启动参数分组

本页覆盖 cr1（HEAD `5e6ce8f9`）的服务侧行为，并标注 0522（`dab23465`）行号差异。路径前缀：`srt/` = `python/sglang/srt/`，`benchmark/` = `python/sglang/benchmark/`。收益数字未实测，均标“待验证”。

## 机制

1. **warmup 输出与 fake-PD handoff。** PD warmup 按 DP rank 打 `/generate` 响应；单机 warmup 打 `res.text`（`srt/entrypoints/http_server.py:2272-2277`、`:2430-2431`）。fake-transfer warmup 在 `MX_ENABLE_WARMUP_OUTPUT` 打开时提交真实采样 `output_id[0]`，否则用请求 ID 哈希出的合成 token（`srt/disaggregation/decode.py:2600-2605`、`:2443`）。fake bootstrap host 固定为 `2.2.2.2`（`srt/disaggregation/utils.py:52`）。
2. **健康检查超时只作用于 uvicorn supervisor。** 多 tokenizer worker 时 uvicorn 以 `workers=N` 启动，supervisor ping worker 的超时默认 60s（`srt/entrypoints/http_server.py:2846-2856`、`srt/environ.py:341`）。HTTP/2 打开时改走 Granian（`http_server.py:2823-2841`），该 env 不生效（等价超时待验证）。
3. **权重加载线程。** DeepSeek V2/V3 公共 loader 与 V4 loader 的 `ThreadPoolExecutor` 并发默认 4；`<=0` 传 `None`，回退 Python 默认 `min(32, cpu+4)`（`srt/environ.py:328`、`srt/models/deepseek_common/deepseek_weight_loader.py:265-267`、`srt/models/deepseek_v4.py:5289-5291`）。不能用 0 表示串行。
4. **P50 TTFT 与 median 同值。** benchmark 的 dataclass 新增 `p50_ttft_ms`（`benchmark/serving.py:1051`），计算为 `np.percentile(...,50)`，与 `median_ttft_ms` 的 `np.median` 等价（`:1276-1278`）；控制台与 JSON 都输出（`:1761-1762`、`:1879`）。
5. **PP rich logprob 的 nested tensor 留在 CPU。** PP 输出 logprob 的嵌套 tensor 在进 pickle metadata 通道前同步 `.cpu()`，避免接收 rank 反序列化时打开 sender 的 CUDA 设备导致首个请求挂死；顶层 tensor 仍走 PP tensor 传输（`srt/managers/utils.py:287-296`、`:350-353`）。无开关，只影响 PP + rich logprob。
6. **启动参数按资源分组。** decode CUDA graph 的桶由 `max_bs` 生成（无投机 `[1,2,4,8,12]+16..`，投机 `1..8/10..32`），超过 `max_bs` 的桶被截断（`srt/arg_groups/cuda_graph_hook.py:462-494`）；`--max-running-requests` 会下压默认的 decode 图 max_bs（`srt/arg_groups/memory_hook.py:182-188`），DSV4 的默认 `max_running_requests` 是 256（`srt/arg_groups/deepseek_v4_hook.py:105-112`）。DSV4 命中 breakable prefill 图时会被自动禁用（`cuda_graph_hook.py:161-166`、`:203-217`）。
7. **mem-fraction-static 不是硬上限。** unified memory 下 KV 容量取 `min(capacity, --max-total-tokens)`（`srt/mem_cache/kv_cache_configurator.py:356-363`），`mem_fraction_static` 只决定预算余量（`:2688`）。SWA 池按 `max_running_requests` 计费（`srt/model_executor/pool_configurator.py:956-958`），prefix tails 默认 `4 * MRR`（`:1342-1352`）。
8. **DP attention 的新旧拼写。** `--enable-dp-attention` 已废弃；旧写法 `--dp-size N --enable-dp-attention` 由 `handle_deprecated_dp_attention` 翻译成 `--attn-dp-size N`，并把 `dp_size` 复位为 1（`srt/arg_groups/parallel_hook.py:38-61`；CLI 注册与 deprecation 文案见 `srt/server_args.py:418-423`）。新部署直接用 `--attn-dp-size N`；旧拼写仍能启动，但序列化配置会把它标成已设置（0522 同实现，`parallel_hook.py:40-61`）。

## 开关与默认值

| 开关 | 默认 | 作用 | 分支/代码 |
|---|---|---|---|
| `MX_ENABLE_WARMUP_OUTPUT` | True | warmup 日志 + fake-PD handoff 语义 | cr1 `srt/environ.py:753`；0522 `:749` |
| `SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT` | 60 | uvicorn supervisor 健康检查超时 | cr1 `srt/environ.py:341`；0522 `:342` |
| `SGLANG_LOAD_MODEL_WORKERS` | 4 | DeepSeek V2/V3/V4 权重加载线程 | cr1 `srt/environ.py:328`；0522 `:329` |
| `--tokenizer-worker-num` | 1 | >1 才有 uvicorn supervisor | cr1 `srt/arg_groups/fields/serving.py:50-53`、`http_server.py:2856` |
| `--enable-http2` | False | 打开后多 worker 走 Granian | cr1 `srt/arg_groups/fields/serving.py:115-118`、`http_server.py:2823-2841` |
| `--max-running-requests` | DSV4 为 256 | 请求槽上限；决定 SWA 池与图 max_bs | cr1 `deepseek_v4_hook.py:105-112` |
| `--swa-prefix-tails` | `4 * MRR` | SWA 前缀尾巴上限 | cr1 `srt/model_executor/pool_configurator.py:1342-1352` |
| `--cuda-graph-max-bs-decode` | 按显存/模型推导 | decode 图最大 bs | cr1 `srt/arg_groups/cuda_graph_hook.py:462-494`、`srt/arg_groups/memory_hook.py:182-188` |
| `--cuda-graph-backend-prefill` | DSV4 默认 disabled | prefill 图后端 | cr1 `srt/arg_groups/cuda_graph_hook.py:161-166` |
| `--max-total-tokens` | None | 与 profiled capacity 取 min | cr1 `srt/mem_cache/kv_cache_configurator.py:356-363` |
| `--mem-fraction-static` | None（resolution 推导） | 只决定 KV 预算余量 | cr1 `srt/arg_groups/fields/schedule.py:27-30`、`srt/mem_cache/kv_cache_configurator.py:2688` |
| `--chunked-prefill-size` | 按显存推导 | prefill 动态峰值主旋钮 | cr1 `srt/arg_groups/memory_hook.py:89-145` |

## 代码位置与调用链

- warmup：`srt/entrypoints/http_server.py:2272-2277`（PD）→ `srt/disaggregation/decode.py:2600-2605`（handoff）→ `srt/disaggregation/utils.py:52`（fake host）。
- 健康检查：`srt/entrypoints/http_server.py:2823-2856` → `srt/environ.py:341`。
- 权重加载：`srt/environ.py:328` → `srt/models/deepseek_common/deepseek_weight_loader.py:265-267` / `srt/models/deepseek_v4.py:5289-5291`。
- PP logprob：`srt/managers/utils.py:287-296` → `:350-353`（返回前转换）。
- 启动参数：`srt/arg_groups/cuda_graph_hook.py:462-494`（桶）→ `srt/arg_groups/memory_hook.py:182-188`（下压）→ `srt/model_executor/pool_configurator.py:956-958`、`:1342-1352`（SWA）。

## 限制与坑

- **warmup 输出默认开**：会按 DP rank 打 warmup 文本，既有日志噪声也有内容外泄面；fake-transfer warmup 的首 token 语义随之改变（真实采样 vs 合成 token）。需要旧行为必须显式 `MX_ENABLE_WARMUP_OUTPUT=0`，见 `pitfall-warmup-output-change`（`http_server.py:2272-2277`、`decode.py:2600-2605`）。
- **健康检查 60s 也延迟真挂死 worker 的发现/重启；设太小会在多 worker 冷启动阶段反复被杀**（`http_server.py:2854-2856`）。单 worker 无 supervisor，不受影响。
- **0 不等于串行**：`SGLANG_LOAD_MODEL_WORKERS=0` 只是回退默认并发（`deepseek_weight_loader.py:266`）；每个 TP/PP rank 各建一个池，总线程约为 rank 数 × 4（按代码推断，待验证）。
- **池上限优先**：`--mem-fraction-static` 在 `max-total-tokens` 生效时不改变池大小（`kv_cache_configurator.py:356-363`）。
- **PP logprob**：只有 PP + rich logprob 请求触发；MMLU/CEval 不暴露（`managers/utils.py:287-296`）。回归用例在 `test/registered/e2e/pp/test_pp_logprob_metadata.py`。
- **CUDA graph BS 上限还受池大小约束**：实际 capture 的 BS 取 `min(--cuda-graph-max-bs, req_to_token_pool.size)`（`base_cuda_graph_runner.py:72-99`）；池更小时按池上限。

## 分支差异

- 开关默认值两线一致，只有行号偏移：warmup `753`→0522 `749`，healthcheck `341`→`342`，load workers `328`→`329`（见上表）。
- PP logprob 的实现两线相同，0522 行号为 `managers/utils.py:288`、`:352`（cr1 `:287`、`:351`）。
- 0522 的 V4 loader 在 `deepseek_v4.py:5302`，cr1 在 `:5289`；逻辑同为 `EnvInt(4)` + `<=0 -> None`。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- **MetaX C500/C550 硬件与实战避坑指南（第 9 章 sglang）** — [sources/docs/main-guide.md](../../../sources/docs/main-guide.md)
- Source pages: [metax/commit-server](../../../sources/metax/commit-server.md), [metax/commit-build](../../../sources/metax/commit-build.md), [metax/commit-misc](../../../sources/metax/commit-misc.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md), [main-guide](../../../sources/docs/main-guide.md)
<!-- commit-provenance:end -->
