---
id: topic-maca-distributed
title: 分布式与通信：prefill delayer、MiniMax QKNorm、DeepEP 包与 MACA 平台陷阱
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [distributed, tp, dp, deepep, minimax-m2, eplb, compatibility, cr1, v0522, maca, sbo]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-spec, topic-maca-deploy-checklist, pitfall-sbo-device-whitelist, pitfall-branch-capability-mismatch]
sources: [upstream-metax-dist, upstream-metax-misc, upstream-metax-build, upstream-metax-pd, src-metax-docs]
capability_ids: []
---

# 分布式与通信：prefill delayer、MiniMax QKNorm、DeepEP 包与 MACA 平台陷阱

本页写 cr1（HEAD `5e6ce8f9`）的 DP/TP 调度与通信路径，标注 0522（`dab23465`）差异。路径前缀：`srt/` = `python/sglang/srt/`，`kernels/` = `python/sglang/kernels/`。未实测的同步开销与性能收益标“待验证”。

## 机制

1. **prefill delayer 用 token 水位触发。** 本 rank 计算 6 个状态：`prefillable`、`token_watermark_force_allow`、`running_batch`、`max_prefill_bs`、`waiting_queue_len`、`queue_timeout_expired`，每轮 all-gather 到 TP 组，取每个 DP 组内 TP0 的行作为全局视图（`srt/managers/prefill_delayer.py:170-201`、`:354-381`）。令牌触发只在 watermark 非 None 时生效（`:177-180`）。
2. **TP 同步的拓扑是 DP-major。** buffer 形状 `(dp_size_dim, attn_cp_size*attn_tp_size, 6)`，`dp_size_dim = num_dp_ranks if attn_dp_enabled else 1`（`prefill_delayer.py:129-135`）；`tp0_info = buffer[:,0,:]` 依赖 rank 排布（`:380`）。默认走 gloo/CPU group；`SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1` 或关 overlap 时改走 NCCL device group（`:112-120`、`srt/environ.py:669`）。
3. **delayer 依赖 overlap 调度。** 构造时断言 `disable_overlap_schedule` 必须为 False（`prefill_delayer.py:140-142`）；decode engine 会忽略该开关（`srt/managers/scheduler.py:1406-1411`）。墙钟上限未设时兜底 5000ms（`prefill_delayer.py:92-94`），CLI 默认在 `srt/arg_groups/fields/schedule.py:226-260`。
4. **MiniMax-M2 的 TP QKNorm 融合。** 每个 rank 的 Q/K RMSNorm 方差通过自定义 all-reduce 与归一化合成一次调用（`srt/models/minimax_m2.py:376-392`、`kernels/ops/communication/all_reduce.py:240-268`）。启用条件是 `world_size > 1 and _is_cuda` 且拿得到 occupancy（`minimax_m2.py:408-424`）；否则退回 naive 路径（`:424`、`:455`）。
5. **融合 QKNorm 的缓冲按 chunked_prefill_size 放大。** `max_tokens` 取 `chunked_prefill_size`，为空回退 `context_len`，再与 `max_prefill_tokens` 取大；`max_size = ceil(8*max_tokens/512)*512`（`minimax_m2.py:435-442`）。拿不到 occupancy 或 comm disabled 时静默退回 naive（`:424`、`:455`）。
6. **DeepEP 包选择。** `check_deepep_package()` 先按 distribution 元数据选 `mxmesh`，否则 `deep_ep`，都没有则 `FileNotFoundError`（`srt/layers/moe/token_dispatcher/deepep.py:90-102`）。LL dispatcher 据此置 `enable_mxmesh` 并只在 mxmesh 下多传 `topk_weights`（`:888-890`、`:1017`）。
7. **LL dispatch 的 wire format。** 无 `input_global_scale` 且不需要 BF16 时强制 `use_fp8=True`（`deepep.py:960-1006`）；`per_token_quant_int8_pack` 分支置 `use_fp8=False`（`:968-974`）；MACA 不传 `round_scale/use_ue8m0`（`:999-1006`）。`--deepep-dispatcher-output-dtype bf16` 的生效条件是 `SGLANG_DEEPEP_BF16_DISPATCH=1`，或 `need_bf16_dispatch` 为真：quant config 的 `bf16_dispatch`、`flashinfer_cutedsl` / cutlass / humming 后端（`:988-993`、`srt/environ.py:1335`）。
8. **normal 模式。** normal dispatch 走 permute + int8 grouped GEMM（`srt/layers/moe/ep_moe/layer.py:442-501`）。
9. **MACA 不启用 mnnvl。** `_is_mnnvl_fabric_supported` 在 MACA 上被 `not is_maca()` 短路，fabric 能力检查不生效（`deepep.py:115`）；MACA 的 Buffer 也不传 `allow_mnnvl`/`use_fabric`（`:309-313`）。
10. **`is_cuda()` 在 MACA 为真。** `is_maca` 的平台判定本体是 `"metax" in torch.__version__`（`srt/utils/common.py:187-188`），`is_cuda` 在 `:156-158`；`is_maca` 已注册为 runtime_context 探针（`srt/runtime_context.py:1822`）。平台发现把 MACA 判成 `CudaSRTPlatform`（`srt/platforms/__init__.py:36-37`、`:149-153`），因此所有 `_is_cuda` 门控在 MACA 上是打开的。

## DCP（decode context parallel）

- `--decode-context-parallel-size`（别名 `--dcp-size`）默认 1；大于 1 时 `dcp_enabled=True`，在每个 TP 组内部按 `dcp_size` 切 DCP 组，宽度必须整除 `tp_size`（`srt/arg_groups/fields/parallel.py:45-53`、`srt/runtime_context.py:144-169`、`srt/distributed/parallel_state.py:2726-2745`）。
- `--dcp-comm-backend` 可选 `ag_rs`/`a2a`/`fi_a2a`；未显式设置时，满足 MNNVL 条件选 `fi_a2a`，CUDA/HIP/XPU 选 `a2a`，否则 `ag_rs`（`srt/arg_groups/overrides.py:1391-1415`）。
- decode 时 KV 池按 `attn_dcp_size` 放大，KV head 数也按 `get_num_kv_heads(tp_size, dcp_size)` 计算（`srt/model_executor/pool_configurator.py:118,229,286,306-307,335,356,405,472`）；draft/indexer 池同样乘 DCP 宽度。
- Kimi-K3 与 Kimi-K2.5 为 DCP 单独实现 `prepare_context_parallel_metadata_for_dcp`，走 `srt/layers/dcp/planner.py`（`kimi_k3.py:3083`、`kimi_k25.py:794`）；planner 来自上游 PR #14194（`planner.py:16-17`）。
- **MACA 未确认**：`parallel_state.py:2593-2594` 的 docstring 明确写“currently only supported on the AMD HIP platform”；`forward_batch_info.py:1258-1260` 也只在 `is_hip()` 时设置 `dcp_kv_mask`。MACA 的 `is_hip()` 为假，开 DCP 前要按目标模型实际验证，不能把 HIP 行为直接套过来（待验证）。
- DSpark 的 PD 路径要求 `dcp_size == 1`，否则 `deepseek_v4_hook.py:318` 拒绝。

## 开关与默认值

| 开关 | 默认 | 作用 | 分支/代码 |
|---|---|---|---|
| `--enable-prefill-delayer` | False | 开启 prefill 延迟 | cr1 `srt/arg_groups/fields/schedule.py:226-228` |
| `--prefill-delayer-token-usage-low-watermark` | None | token 水位触发 | cr1 `srt/arg_groups/fields/schedule.py:233-235`、`srt/managers/prefill_delayer.py:177-180` |
| `--prefill-delayer-max-delay-passes` | 30 | 最大延迟轮数 | cr1 `srt/arg_groups/fields/schedule.py:229-232` |
| `--prefill-delayer-queue-min-ratio` | None | 队列触发（默认关） | cr1 `srt/arg_groups/fields/schedule.py:244-253` |
| `--prefill-delayer-max-delay-ms` | None→5000 | 单次延迟墙钟上限 | cr1 `srt/managers/prefill_delayer.py:92-94` |
| `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH` | False | delayer 同步改走 NCCL | cr1 `srt/environ.py:669` |
| `SGLANG_USE_FUSED_PARALLEL_QKNORM` | 关（裸 env） | MiniMax TP QK norm 融合 | cr1 `srt/models/minimax_m2.py:408` |
| `SGLANG_DEEPEP_BF16_DISPATCH` | False | 保留 BF16 dispatch | cr1 `srt/environ.py:1335` |
| `--deepep-dispatcher-output-dtype` | auto→FP8 | DeepEP 线格式 | cr1 `srt/arg_groups/fields/exec_.py:843-846`、`srt/layers/moe/utils.py:330-343` |
| `SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT` | False | normal dispatch 前量化 | 仅 0522 `srt/environ.py:1077`；cr1 不存在 |
| `--deepep-mode` | auto | decode LL / prefill normal | cr1 `srt/arg_groups/fields/exec_.py:835-838` |
| `--decode-context-parallel-size` / `--dcp-size` | 1 | decode 上下文并行宽度，须整除 `tp_size` | cr1 `srt/arg_groups/fields/parallel.py:45-53` |
| `--dcp-comm-backend` | None→按平台 | DCP attention reduce 后端：ag_rs/a2a/fi_a2a | cr1 `srt/arg_groups/overrides.py:1391-1415` |

## 代码位置与调用链

- delayer：`srt/arg_groups/fields/schedule.py:226-260`（CLI）→ `srt/managers/scheduler.py:1406-1422`（构造）→ `srt/managers/prefill_delayer.py:170-201`（决策）→ `:354-381`（all-gather）。
- QKNorm：`srt/models/minimax_m2.py:376-392`（kernel 调用）→ `:408-455`（启用/注册）→ `kernels/ops/communication/all_reduce.py:246-268`（JIT 入口）。
- DeepEP：`srt/layers/moe/token_dispatcher/deepep.py:90-102`（包）→ `:960-1006`（dtype）→ `:1013-1029`（LL dispatch）；normal 在 `srt/layers/moe/ep_moe/layer.py:442-501`。
- 平台：`srt/utils/common.py:187-188` → `srt/platforms/__init__.py:36-37`、`:149-153` → `srt/runtime_context.py:1822`。

## 限制与坑

- **delayer 的同步开销**：默认每轮 gloo/CPU all-gather，DV/高吞吐场景要评估；只有 `SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH=1` 或关 overlap 才走 NCCL（`prefill_delayer.py:112-120`）。开销未实测，待验证。
- **拓扑敏感**：`tp0_info = buffer[:,0,:]` 假设 DP-major 排布；改并行组拓扑（attn_cp/attn_tp、DP 数）时最容易错（`prefill_delayer.py:129-135`、`:380`）。
- **默认开 delayer 不改变行为**：token 触发只有 watermark 非 None 才生效（`:177-180`）。
- **QKNorm 是裸 env**：`get_bool_env_var("SGLANG_USE_FUSED_PARALLEL_QKNORM")` 未登记 `environ.py`，无法 `.override()`，启动后不可切；失败静默退回 naive（`minimax_m2.py:408`、`:424`）。
- **QKNorm 缓冲放大**：长上下文模型按 `chunked_prefill_size`（或 context_len）放大 push 缓冲，每层一个 comm 常驻不释放（`minimax_m2.py:435-442`、`:396`、`:454`）。
- **SBO 卡型白名单**：combine-down-GEMM 两流重叠只允许 `("MetaX C550","MetaX C500")`，其它设备名在首次走到该路径时抛 `ValueError`；见 `pitfall-sbo-device-whitelist`（`srt/batch_overlap/single_batch_overlap.py:123-124`）。
- **日志噪声**：每个 Buffer 创建都打 `logger.error("## DeepEPBuffer ...")`（`deepep.py:315`）。

## 分支差异

- **normal 模式 INT8 dispatch 只在 0522**：`SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT` 在 0522 `srt/environ.py:1077`，使用点为 `0522 srt/layers/moe/token_dispatcher/deepep.py:705`、`:816`；cr1 无该 env、无对应分支。部署前按 `pitfall-branch-capability-mismatch` 核对目标分支。
- MiniMax QKNorm 与 prefill delayer 两线同构；0522 行号为 `minimax_m2.py:409/412`、`prefill_delayer.py:129/140/380`，语义同 cr1。
- DeepEP 包选择两线同构：0522 `deepep.py:91`、`:896`、`:1023`（cr1 `:90`、`:888-890`、`:1017`）。

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Source pages: [metax/commit-dist](../../../sources/metax/commit-dist.md), [metax/commit-misc](../../../sources/metax/commit-misc.md), [metax/commit-build](../../../sources/metax/commit-build.md), [metax/commit-pd](../../../sources/metax/commit-pd.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md)
<!-- commit-provenance:end -->
