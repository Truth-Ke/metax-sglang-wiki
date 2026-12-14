---
id: topic-maca-quant
title: MetaX MACA 量化：W4A8/W8A8、fused quant 与 index cache
type: topic
scope:
  knowledge: mixed
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [quantization, w4a8, w8a8, int8, fp8, fp4, kv-quant, index-cache, deepgemm, jit, sbo, mctlassex, mcoplib, kimi-k3, glm-5.3, maca, cr1, v0522, branch-split]
confidence: verified
evidence_level: source_verified
verified_at: '2026-11-26'
related: [topic-maca-overview, topic-maca-attention, topic-maca-kv-memory, topic-maca-moe, pitfall-mcoplib-import]
sources: [upstream-metax-quant, src-metax-docs]
capability_ids: [cap-jit-deepgemm, cap-fused-quant, cap-index-cache, cap-int8-kv, cap-num-blocks, cap-sbo-overlap, cap-w4a8-ll, cap-w8a8-ll]
---

# MetaX MACA 量化：W4A8/W8A8、fused quant 与 index cache

MACA 的“DeepGEMM”MoE 实际是闭源 `mctlassEx`，量化路径由三件事锁死：激活布局（masked 还是 normal）、checkpoint 的量化配置名、以及进程级的 JIT DeepGEMM 开关。`cr1` = `release/v0.5.22-cr1`（`5e6ce8f9`），`0522` = `release/v0.5.22`（`dab23465`）。

## 机制

### W4A8 masked GEMM
- 两次 down/up GEMM 都走 mctlassEx masked GEMM，scale 走 per-channel：`srt/layers/moe/moe_runner/deep_gemm.py:541-550`、`:577-585`。
- 权重必须是 `torch.quint4x2`，激活必须是 bf16，且只支持 `silu`、只支持 MACA：`srt/layers/moe/moe_runner/deep_gemm.py:515-527`、`:503-508`。
- 布局硬约束：非 masked（normal）直接 `NotImplementedError`（`srt/layers/moe/moe_runner/deep_gemm.py:411-416`）；W8A8 同理（`:403-407`）。
- SBO 时 down GEMM 带 `signal` + `single_batch_overlap=True` + `num_blocks`：`srt/layers/moe/moe_runner/deep_gemm.py:586-608`；`block_m=128` 固定在同一处（`:610`）。

### W8A8 low_latency
- 专家侧动态 per-token INT8 量化 + 两次 masked INT8 GEMM：`srt/layers/moe/moe_runner/deep_gemm.py:444-494`；只支持 MACA + SiLU（`:453-454`）。
- 0522 接受已 fused_quant 的输入、并用 `w2_weight.shape[1]` 作 down 宽：0522 `srt/layers/moe/moe_runner/deep_gemm.py:482-499`；cr1 没有 `use_fused_quant` 分支，packed 路径返回 bf16 view（`srt/layers/layernorm.py:97-107`）；只有非 packed 的 int8 输出才触发 `deep_gemm.py:458` 断言。

### JIT DeepGEMM 自动开启
- MACA + fp8 checkpoint：未显式设置时把 `SGLANG_ENABLE_JIT_DEEPGEMM` 置 True；`SGLANG_JIT_DEEPGEMM_PRECOMPILE` 的处理分分支：cr1 对任意 fp8 checkpoint 关预编译，0522 只在 `model_type=="deepseek_v41"` 时关预编译并额外开 `SGLANG_OPT_USE_TOPK_V2`（`srt/arg_groups/deepseek_v4_hook.py:53-62`；0522 tip `:54-67`，均用 `is_set()` 保证用户值优先）。
- 默认值本身是 False / True：`srt/environ.py:1255`、`:1276`；W8A8/W4A8 的 masked LL runner 需显式开 JIT 且 `--moe-runner-backend deep_gemm`（默认 auto 在 `get_int8_moe_runner_backend` 里落到 TRITON，`srt/layers/quantization/int8_utils.py:18-20`）。JIT 关闭时 LL 分支直接 `assert False`（`srt/layers/moe/ep_moe/layer.py:409-410`），只有 normal 才走 `forward_normal`/Triton。
- block `[32,32]` 的 FP8 linear 在 MACA 可走 JIT DeepGEMM：`srt/layers/quantization/fp8_utils.py:628-637`、支持性判定 `:1288-1296`。

### SBO 与 fused quant
- `MX_ENABLE_SBO_OVERLAP_DISPATCH`（dispatch 重叠，读取点 `srt/models/deepseek_v2.py:1508`）与 `MX_ENABLE_DSV4_SBO_MOE_SEPARATE_STREAM`（MoE 独立流，`srt/models/deepseek_v4.py:4012`）默认都 False。
- SBO + fused quant 同时开时，共享专家必须接收已量化的 `tensor_scale_tuple`：`srt/models/deepseek_v2.py:1551`、`:1580`。
- SBO 还有设备名白名单 `("MetaX C550", "MetaX C500")`，不在名单首次 forward 才抛 `ValueError`：`srt/batch_overlap/single_batch_overlap.py:123`。

### fused RMSNorm / SiLU 量化
- RMSNorm 融合输出 int8 + fp32 scale：packed 路径走 mcoplib（`srt/layers/layernorm.py:594-607`），非 packed 走 int8 量化路径（`:608-619`）。
- SiLU+mul 融合输出 int8 + fp32 scale（`srt/layers/activation.py:146-151`）。
- 两者开关默认 False：`srt/environ.py:745-746`；产出是 INT8 激活，因此按设计只配 W8A8-INT8 专家。

### masked GEMM 的 num_blocks
- `MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS` 默认 0 = 按运行时 SM 数（`srt/environ.py:752`；取用逻辑 `srt/layers/moe/moe_runner/deep_gemm.py:594-596`），只对直连 `mctlassEx` 的 W4A8 路径生效。

### index cache 四种格式
- cr1 选择器接受 int8/fp8/bf16/fp4，非 MACA 恒 fp8，storage dtype 见 `srt/mem_cache/dsv4_index_cache.py:9-24`。
- 0522 新增 `DSV4IndexCacheKind` 枚举：slot 字节 `fp4: head/2+head/32`、其余 `head+head/128*4`，buffer dtype int8 用 `torch.int8`、其他 `uint8`：0522 `srt/layers/attention/dsv4/index_cache_kind.py:14-30`。
- 0522 解析规则：`fp8→FP8`、`MACA+int8→INT8`、其余一律 `FP4`：0522 `:53-58`，结果 `functools.cache` 固定到进程结束（`:45-52`）。

### INT8 主 KV
- 608 B/token（576 data + 32 scale），只允许 V4 layout（`kernels/ops/attention/dsv4/kv_layout.py:95-105`、`:164-167`）；cr1 只有 DSV4 pool 处理 int8（`srt/arg_groups/fields/model.py:207`），GLM/Kimi 的 int8 池只在 0522。

### Kimi / GLM 的分支差异
- GLM DSA INT8：0522 的 packed 行是 512 int8 NoPE + 4×4 B fp32 scale + 64×2 B bf16 RoPE = 656 B：0522 `kernels/ops/attention/dsa/kv_cache_layout.py:20-25`；cr1 的 DSA 仍只允许 bf16/fp8_e4m3（cr1 `srt/arg_groups/overrides.py:517-520`）。
- Kimi-K3 INT8：0522 的 nope 行 528 B（512 int8 + 16 B scale）、rope 行 128 B，`group_size` 固定 128、输入必须 bf16：0522 `kernels/ops/kvcache/kimi_k3_int8.py:19-34`；cr1 无该文件。
- Kimi-K3 TP 切分（仅 0522）：`SGLANG_K3_ATTN_TP_SHARDED_SHARED_EXPERTS` 与 `SGLANG_K3_ATTN_TP_SHARDED_LATENT_PROJ` 均默认 True（0522 `srt/environ.py:1920`、`:1922`）；cr1 无这两个变量。
- Kimi-K3 W4A8 SiTU（仅 0522）：activation 由模型配置的 `MoeRunnerConfig.activation` 选择，不是 env/CLI；cr1 在 `deep_gemm.py:503-506` 对非 SiLU 抛 NotImplementedError，0522 `:518-521` 接受 SiLU/SiTU。
- Kimi-K3.1-PRO（仅 0522）：W4A16，支持 PP/TP 与 TP/DP DeepEP；硬约束是 `--kv-cache-dtype` 只接受 `auto|fp8_e4m3`（0522 `overrides.py:790-799`），`--enable-hisparse` 直接 ValueError（`:802-818`），`--dcp-size>1` 与 `--enable-unified-memory` 被 `model_overrides/kimi_k3.py:204-209` 拒绝；模型配置还要求 `index_topk_freq==1`、`index_rope_dim==0`、DSA 层等于全 attention 层（`configs/kimi_k3.py:135`、`configs/kimi_linear.py:141-160`）。
- GLM-5.3-flash W8A8 的 MTP/NextN：`is_glm5_3` 判定在 `srt/configs/model_config.py:336-341`，draft 前缀在 `srt/models/deepseek_nextn.py:295`；`glm5_next.py:1275` 读 `MX_ENABLE_DEQUANT_BF16`，PCP 相关在 `kpool_fp8_index.py:1913-1958`。
- W4A8-INT8 选路：0522 在 `_is_wint4afp8` 内加判 “INT4 权重 + INT 激活 + dynamic-token” → `CompressedTensorsW4A8Int8MoEMethod`，其余走 `CompressedTensorsW4AFP8MoE`（0522 `srt/layers/quantization/compressed_tensors/compressed_tensors.py:998-1011`）；cr1 同一分支对 `pack_quantized` 的 int4+8bit checkpoint 恒返回 AFP8（cr1 `:997-1003`）；只有 `quant_format == pack_quantized` 命中该分支；非 `pack_quantized` 的 W4A8-INT8 仍走 `:1004-1009` 的 `CompressedTensorsW4A8Int8MoEMethod`，不要把所有 W4A8-INT8 都说成走 AFP8。

### 压缩配置名
- 分派看 `quant_config.get_name()` 的内部名 `compressed_tensors`：`srt/layers/moe/ep_moe/layer.py:215`；CLI `--quantization` 的 choices 只有 `compressed-tensors`（`srt/arg_groups/choices.py:55`、`srt/arg_groups/fields/model.py:175-180`），下划线不是 CLI 拼写。
- index cache 默认值 hook：cr1 按 `view.quantization == "w8a8_int8"` 选 int8，否则 fp8（`srt/arg_groups/overrides.py:526-545`，判定 `:540`）；只对 `_DEEPSEEK_FAMILY_ARCHS` 生效（`:748-763`），DSV4 不在其中，故与 `_deepseek_v4_index_cache_dtype` 互不覆盖。
- DSV4 的 fp8 checkpoint：`deepseek_v41`→index cache fp4、`deepseek_v4`→fp8，其他 model_type 抛 `NotImplementedError`（`srt/arg_groups/overrides.py:922-943`）。

## 开关与默认值

| 开关 | 默认 | 作用 | 位置（cr1，除注明） |
|---|---|---|---|
| `SGLANG_ENABLE_JIT_DEEPGEMM` | False | 开 JIT DeepGEMM；MACA+fp8 DSV4 自动 True | `srt/environ.py:1255`、`srt/arg_groups/deepseek_v4_hook.py:53-62` |
| `MX_ENABLE_SBO_OVERLAP_DISPATCH` | False | SBO dispatch 重叠 | `srt/environ.py:748` |
| `MX_ENABLE_DSV4_SBO_MOE_SEPARATE_STREAM` | False | DSV4 MoE 独立流 | `srt/environ.py:749` |
| `MX_MASKED_INT8_INT4_GEMM_NUM_BLOCKS` | 0（按 SM） | W4A8 masked down-GEMM 网格 | `srt/environ.py:752` |
| `MX_ENABLE_FUSE_RMSNORM_QUANT` | False | RMSNorm+INT8 量化融合 | `srt/environ.py:745` |
| `MX_ENABLE_FUSE_SILUMUL_QUANT` | False | SiLU+mul+INT8 量化融合 | `srt/environ.py:746` |
| `SGLANG_DSV4_INDEX_CACHE_TYPE` | int8 | index cache：int8/fp8/fp4/bf16 | `srt/environ.py:1719` |
| `SGLANG_DSA_INDEX_CACHE_TYPE` | int8 | DSA index cache：int8/fp8 | `srt/environ.py:1720` |
| `SGLANG_OPT_MOE_QUANT_ONCE` | False | MoE 只量化一次（upstream/common，不是沐曦新增） | cr1/0522 `srt/environ.py:1369`，`srt/models/deepseek_v2.py:1776-1794` |

## 代码位置

| 关注点 | 文件（行号为 cr1） |
|---|---|
| W4A8/W8A8 masked runner | `srt/layers/moe/moe_runner/deep_gemm.py:403-419,444-494,496-608` |
| JIT 自动开启 | `srt/arg_groups/deepseek_v4_hook.py:53-62` |
| index cache 选择 | `srt/mem_cache/dsv4_index_cache.py:9-24` |
| INT8 主 KV 几何 | `kernels/ops/attention/dsv4/kv_layout.py:95-105,162-173` |
| fp8 block[32,32] 分派 | `srt/layers/quantization/fp8_utils.py:628-637,1288-1296` |

## 限制与坑

- W4A8 的 DeepGEMM runner 只吃 masked/LL；`deep_gemm` + `--deepep-mode auto` 在构造期就被 strict `is_low_latency()` 拒绝（`compressed_tensors_w4a8_int8_moe.py:153-160`），不是“auto 的 prefill 走 normal”就能用。normal 下的 int4 W4A8 是另一条 `ContinuousGroupedGEMM` 路径（`srt/layers/moe/ep_moe/layer.py:452-456`、`kernels/ops/moe/ep_moe_kernels.py:3041-3073`），只在 `deprecate_flag=False` 时走；两条不能混用。
- 缺少 mcoplib 时 `srt/layers/layernorm.py:49-54` 在 import 期就失败，fused quant 与 mHC 都无法启用；见 `pitfall-mcoplib-import`。
- fused quant 产出 int8 激活（`srt/layers/layernorm.py:609-615`），只配 W8A8-INT8；与 fp8 专家权重组合未验证（待验证）。
- `SGLANG_FP4_INDEXER_LOGIT_AUTOTUNE` 有两套读法：`srt/environ.py:1637` 的 `EnvBool` 与 `kernels/ops/attention/dsv4/fp4_indexer_maca.py:15-17` 的裸 `os.environ`，后者不认 `envs.*.override`；提交声称的 20× 只是提交口径（待验证）。
- INT8 主 KV 比 FP8 大（608 vs 584 B/token，`kernels/ops/attention/dsv4/kv_layout.py:95-105`），且与 HiSparse 互斥；见 `pitfall-int8-kv-not-smaller`。
- 两个 index cache 变量并存，分别对应 DSV4 与 DSA，按模型路径设置；0522 另有 `dsv4_index_cache_kind()`（非 MACA int8→FP4），`_deepseek_v4_index_cache_dtype` 会通过 `envs.*.set()` 写进程级默认值（`srt/arg_groups/overrides.py:930-942`）。

## 分支差异

| 能力 | cr1 | 0522 |
|---|---|---|
| W8A8 + fused_quant | 不支持，无条件量化（`srt/layers/moe/moe_runner/deep_gemm.py:463,470-472`） | 支持已量化输入（0522 `srt/layers/moe/moe_runner/deep_gemm.py:482-499`） |
| index cache 解析 | 字符串选择器（`srt/mem_cache/dsv4_index_cache.py:9-24`） | `DSV4IndexCacheKind` 枚举（0522 `srt/layers/attention/dsv4/index_cache_kind.py:14-58`） |
| INT8 主 KV | 仅 DSV4 | + GLM DSA 656 B、Kimi-K3 528+128 B（0522 `kernels/ops/attention/dsa/kv_cache_layout.py:20-25`、`kernels/ops/kvcache/kimi_k3_int8.py:33-34`） |
| W4A8-INT8 选路 | 恒 AFP8（`srt/layers/quantization/compressed_tensors/compressed_tensors.py:997-1003`） | INT4+INT8 → W4A8Int8（0522 `:998-1011`） |
| normal 派发前 INT8 量化 | 无此变量 | `SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT`（0522 `srt/environ.py:1077`） |

<!-- commit-provenance:start -->
## Commit provenance

Pinned evidence (current-state; these pins and commits are reachable from them):

- **MetaX SGLang** @ [`5e6ce8f9`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) (2026-11-24) — KB snapshot
- Source pages: [metax/commit-quant](../../../sources/metax/commit-quant.md), [metax/source-map-docs](../../../sources/metax/source-map-docs.md)
<!-- commit-provenance:end -->
