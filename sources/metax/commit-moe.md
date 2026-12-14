---
id: upstream-metax-moe
title: MetaX MoE 与 DeepEP 提交（161 条）
type: source-upstream
repo: metax-sglang
commit_count: 161
date_range: 2026-01-06..2026-11-23
commits:
  - 1fb3ba4c5
  - f7d9e9b01
  - 110fbd089
  - bf5003375
  - 5d0648984
  - 1f3eae47e
  - 9956fd828
  - eba03f7d5
tags: [source, commit-corpus, moe, deepep, ep, eplb, quantization, w4a8, w8a8, fp8, fp4, cr1, v0522, deepseek-v4-flash, kimi-k3, deepgemm, jit, mctlassex]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/1fb3ba4c5
  - https://github.com/MetaX-MACA/sglang/commit/f7d9e9b01
  - https://github.com/MetaX-MACA/sglang/commit/110fbd089
  - https://github.com/MetaX-MACA/sglang/commit/bf5003375
  - https://github.com/MetaX-MACA/sglang/commit/5d0648984
  - https://github.com/MetaX-MACA/sglang/commit/1f3eae47e
  - https://github.com/MetaX-MACA/sglang/commit/9956fd828
  - https://github.com/MetaX-MACA/sglang/commit/eba03f7d5
---
# MetaX MoE 与 DeepEP 提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=moe`） 共 161 个提交，归并 48 族（13 个保留族 + 35 个丢弃族）后保留 13 条、丢弃 148 条；逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=moe`）。

## 保留主线

- **DeepEP-v1 normal 路由**：JIT DeepGEMM 下 FP8、compressed、W8A8 的 normal 模式走 `forward_impl -> forward_normal`，dispatch 不再按 128 对齐，combine 自建 per-token buffer（`python/sglang/srt/layers/moe/ep_moe/layer.py:199-210`）；`SGLANG_ENABLE_JIT_DEEPGEMM=False`（`python/sglang/srt/environ.py:1255`）。
- **counting-sort 预处理**：hist、scan、scatter 三个 Triton kernel 替代 `torch.sort(stable)+arange+searchsorted`，空 token 提前返回（`python/sglang/kernels/ops/moe/ep_moe_kernels.py:220-295`）；专家内顺序非稳定。
- **EPLB int32 + 融合 remap**：物理映射表改 int32，一个 kernel 同时做 gather remap 与 padded 行置 -1；`SGLANG_EPLB_FUSED_REMAP=0`（裸 `os.getenv`，默认关，仅 `ep_dispatch_algorithm=="static"` 生效，`python/sglang/srt/eplb/eplb_remap_fused.py:35`）。
- **W8A8/W4A8 DeepEP low_latency**：BF16 dispatch 加动态 per-token INT8 量化后走两个 masked GEMM；W4A8 是 INT8 carrier + masked INT8xINT4。DeepGEMM runner 对 normal 布局直接 NotImplementedError；normal 另有 `forward_normal` + `ContinuousGroupedGEMM` 的 int4 W4A8 路径，带 TODO、未验证（`python/sglang/srt/layers/moe/moe_runner/deep_gemm.py:444-495`、`:409-419`、`python/sglang/srt/layers/moe/ep_moe/layer.py:442-456`）。
- **fused_quant 与 pack 对齐**：`MX_ENABLE_FUSE_RMSNORM_QUANT`、`MX_ENABLE_FUSE_SILUMUL_QUANT` 默认 False，`MX_DEEPEP_DISPATCH_PACK_ALIGN_SIZE=256`（`python/sglang/srt/environ.py:745-747`）；DSV4 fp8 由 hook 自动开 JIT DeepGEMM。
- **mctlass vendor 分派**：`ENABLE_MCTLASS_FUSED_MOE_PYTHON_API` 在 MACA 默认 “1”，int8/fp8/int4_w4a8/int4_w4a16/fp4 收拢到单个 if/elif（`python/sglang/srt/layers/moe/moe_runner/triton_utils/fused_moe.py:163-166`）。

## 分支边界

- **只在 cr1**：1fb3ba4c normal 现代契约、f7d9e9b0 counting-sort、110fbd08 EPLB int32 融合 remap。`5d064898` 的 int4 W4A8 normal 在 0522 有同 Change-Id 副本 `bff4f5130`，不是 cr1 独占。
- **只在 0522**：90d44779 dsv4 int8-w8a8 fused_quant、5f14ab8c K3 W4A8 SiTU、79874ff8 K3 FP4 W4A16、763dbab8 Kimi K2.5 EAGLE3、`SGLANG_K3_ATTN_TP_SHARDED_*`。
- W4A8 low_latency 与 normal 是两条实现，不能混用；`deepep_v2` 仅在其 `use_masked_gemm` 成立时可用，且不能作 draft 后端。

## 相关页面

- 能力：`topic-maca-moe`、`topic-maca-quant`、`topic-maca-distributed`。
- 坑：W4A8 normal 模式见 `cap-w4a8-ll`，DeepEP 三路检查见 `topic-maca-distributed`，EPLB 只支持 static 见 `cap-eplb-remap`。
