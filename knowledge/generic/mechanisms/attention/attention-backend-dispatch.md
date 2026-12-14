---
id: mechanism.attention.backend-dispatch
type: mechanism
domain: attention
family: attention-backend
title: Attention Backend Dispatch
aliases: [attention backend selection, backend registry, prefill/decode backend split]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, hbm-bandwidth, kernel-launch]
scope: [layer, engine]
model_patterns: [dense, gqa, mqa, mla, sparse, linear, hybrid, multimodal]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A serving engine ships many attention kernels: FlashAttention 2/3/4, FlashInfer, Triton, FlashMLA, CUTLASS MLA, TensorRT-LLM MHA/MLA, AITER, and model-specific sparse kernels.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Attention Backend Dispatch

## 1. Problem

A serving engine ships many attention kernels: FlashAttention 2/3/4, FlashInfer, Triton, FlashMLA, CUTLASS MLA, TensorRT-LLM MHA/MLA, AITER, and model-specific sparse kernels. Each supports a different subset of head sizes, dtypes, KV-cache dtypes, page sizes, attention types, context-parallel modes, and graph modes. A wrong pick either fails at startup ("MLA not supported", "block_size not supported") or silently runs a slow fallback. Operators see an exception after changing one flag, a decode regression after a model upgrade, or a backend that works for prefill but breaks speculative verification.

## 2. First Principles

Backend selection is constraint satisfaction then ranking:

```
candidates = {b : validate(b, config) == []}
selected   = argmin_b priority(b)      # lower index = higher priority
```

`validate` must cover every dimension the kernel depends on: compute capability, query dtype, KV dtype/quant mode, head size (and value head size), block/page size, MLA vs non-MLA, sparse vs dense, sinks, sliding window, attention type, PCP/DCP, KV connector, adaptive verification, batch invariance. Ranking is hardware-, model-, and phase-specific: a decode winner at batch 1 can lose at batch 64, and a prefill backend with prefix caching may not support graph capture. The only reliable comparison is measured latency/throughput at the target shape.

## 3. Mechanism

A registry maps a public backend name to an implementation class. A selector snapshot captures the model/cache configuration plus runtime features that change the legal kernel set. The platform owns an ordered preference list; each candidate validates itself and returns human-readable reasons when it cannot serve. The first valid candidate wins; an invalid user pin is an error rather than a fallback. Two refinements matter: prefill and decode can use different backends composed by a hybrid wrapper, and a model can split layers into KV-cache groups (full, sliding window, MLA, index group) with a backend per group, the global choice being only the fallback.

## 4. Algorithm / Dataflow

1. Model code asks for a backend with geometry (head size, dtype, KV dtype, MLA, sliding window, attention type) and current config.
2. The selector reads engine features: user block size, KV connector, adaptive verification, PCP/DCP degrees, batch invariance, sparse/index-group config.
3. Build a selector snapshot (vLLM `AttentionSelectorConfig`) or a `(prefill, decode)` name pair (SGLang).
4. Apply per-group/per-phase overrides, then the global backend.
5. Enumerate candidates in priority order, validate, record invalid reasons.
6. Select the highest-priority valid candidate or raise with the reason map.
7. Instantiate per layer group; cache the decision keyed by the snapshot.
8. At forward time, call the backend's metadata builder and kernel; a hybrid wrapper routes by forward mode.

## 5. Data Structures / Tensor Layout

- **vLLM `AttentionSelectorConfig`**: `head_size`, `dtype`, `kv_cache_dtype`, `block_size`, `use_mla`, `has_sink`, `use_sparse`, `use_mm_prefix`, `use_per_head_quant_scales`, `attn_type`, `has_sliding_window`, `use_non_causal`, `use_batch_invariant`, `use_kv_connector`, `use_pcp`, `use_adaptive_verification`, `use_dcp`, `use_rswa`, `use_hisparse` `vllm/v1/attention/selector.py:25-55`.
- **Capability flags**: `is_mla`, `is_sparse`, `supports_sink`, `supports_sliding_window`, `supports_non_causal`, `supports_pcp`, `supports_dcp`, `supports_batch_invariance`, `supports_kv_connector`, `supports_hisparse`, `supports_device_cpu_query_lens_mismatch`, plus `get_supported_head_sizes` and `supports_combination` `vllm/v1/attention/backend.py:108-295`.
- **`AttentionCGSupport`**: `NEVER`, `UNIFORM_SINGLE_TOKEN_DECODE`, `UNIFORM_BATCH`, `ALWAYS`; consumed by CUDA-graph resolution `vllm/v1/attention/backend.py:567-579`.
- **SGLang registry**: `ATTENTION_BACKENDS: dict[str, factory]`; a factory takes the `ModelRunner` and returns an `AttentionBackend` `python/sglang/srt/layers/attention/attention_registry.py:44-56`.
- **SGLang resolved pair**: `ResolvedAttentionBackendStr(prefill, decode, is_draft_override)` and `AttentionBackends(...)` `python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:29-40`.

## 6. Cost Model

- **Selection time:** import cost of probing candidates, cached per snapshot in vLLM; SGLang resolves names before model load.
- **Wrong-choice cost:** a fallback Triton kernel can be several times slower than a vendor kernel; an over-constrained backend can force a smaller page size or disable prefix caching.
- **Composition cost:** a hybrid prefill/decode backend duplicates workspace and metadata; SGLang composes first and wraps once to avoid duplicating linear/sparse side backends `python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:198-242`.
- **Helps:** matching a vendor kernel to its measured regime and separating compute-bound prefill from bandwidth-bound decode.
- **Does not:** heterogeneous wrappers when one backend is near-optimal for both, or when the wrapper blocks graph capture or speculative metadata updates.

## 7. When It Helps / When It Does Not

- SM100 dense: SGLang defaults to `trtllm_mha` when trtllm-gen serves the head
  dims, else `fa4`, else `triton` (SM120 has no `trtllm_mha` and falls back to
  `flashinfer`); vLLM prefers FlashInfer (TRTLLM-GEN causal), then
  FlashAttention for non-causal or asymmetric head dims, then Triton
  (`python/sglang/srt/arg_groups/model_override_base.py:391-470`;
  `vllm/platforms/cuda.py:154-176`).
- MLA: SM90 vLLM prefers FlashAttention MLA, then FlashMLA, and SGLang defaults
  to `fa3`; SM100 vLLM and SGLang default to FlashInfer MLA; SM120 vLLM
  defaults to Triton MLA (`vllm/platforms/cuda.py:94-153`;
  `python/sglang/srt/arg_groups/model_override_base.py:461-477`).
- AMD: AITER with narrow head-count/page-size constraints, else Triton.
- Sparse models: only backends with `is_sparse()` and top-k gather.
- Speculative decoding: verify has query length > 1; `UNIFORM_SINGLE_TOKEN_DECODE` forces the graph mode down.
- Prefix caching/KV connectors: backends unable to consume non-contiguous pages or an external connector are invalid.

## 8. vLLM Implementation
- **The registry is an enum of class paths with runtime overrides.** `AttentionBackendEnum` lists every backend; `register`/`register_backend` overrides a name, `get_class` resolves the path `vllm/v1/attention/backends/registry.py:34-260`; dynamic registration landed in [a4b14e5](https://github.com/vllm-project/vllm/commit/a4b14e57b6d5ad25a2215eff93d6f93ba05005df).
- **Selection is centralized.** `get_attn_backend` builds `AttentionSelectorConfig` from model/cache config and dispatches to the platform's `get_attn_backend_cls` `vllm/v1/attention/selector.py:111-238`.
- **Per-KV-group override precedes the global choice.** `AttentionConfig.backend_per_kind` keyed by `KVCacheSpecKind` (`full_attention`, `sliding_window`, `mla_attention`, `sliding_window_mla`, `cross_attention`, ...) replaces the global backend for that group `vllm/v1/attention/selector.py:62-105,185-200`; introduced in [5784507](https://github.com/vllm-project/vllm/commit/5784507da458656ef8248119590822445d4c67f2).
- **The platform owns the priority list.** `_get_backend_priorities` differs for MLA vs non-MLA, SM100/SM90/SM120, sparse KV dtype, head count, and multimodal prefix attention `vllm/platforms/cuda.py:82-179`.
- **Validation is a capability matrix.** `validate_configuration` checks head size, dtype, KV dtype, block size, mm prefix, MLA match, sinks, sparse match, per-head scales, compute capability, attention type, sliding window, RSWA, non-causal, DCP combinations, batch invariance, KV connector, hisparse, PCP, DCP, adaptive verification, and `supports_combination` `vllm/v1/attention/backend.py:296-389`.
- **Invalid pins fail loudly; invalid candidates are logged.** A pinned backend raises with reasons; auto-selection records all invalid reasons and warns when a user block size precluded a higher-priority backend `vllm/platforms/cuda.py:462-560`.
- **The choice is cached** on backend, selector snapshot, head count, and run-wide KV dtype `vllm/v1/attention/selector.py:212-238`. Sliding-window support is explicit, so a backend without it is rejected for a hybrid model [bea70c7](https://github.com/vllm-project/vllm/commit/bea70c7cfc10303f843cb4bda0e990e88f525f76). CUDA-graph capability is declared per backend through `AttentionCGSupport` `vllm/v1/attention/backends/flash_attn.py:710-728`.
- **The current priority-and-reason design** came from the selector refactor [b30dfa0](https://github.com/vllm-project/vllm/commit/b30dfa03c564ce51c56bf2dd16283f074253c27c).

## 9. SGLang Implementation
- **The registry maps names to factories.** `@register_attention_backend("name")` stores a factory receiving the `ModelRunner`; factories branch on `use_mla_backend`, platform, DCP/spec mode, and draft overrides `python/sglang/srt/layers/attention/attention_registry.py:44-70`; introduced in [2a2ff9a](https://github.com/sgl-project/sglang/commit/2a2ff9a8407f78c3af085fe3d4f76aab0ba58dae).
- **MLA selects a different class under the same name.** `flashinfer` returns `FlashInferAttnBackend` for MHA and `FlashInferMLAAttnBackend` for MLA; `trtllm_mla`/`cutedsl_mla` raise for non-MLA `python/sglang/srt/layers/attention/attention_registry.py:79-121`.
- **The default heuristic is hardware- and architecture-aware.** Hopper MHA → `fa3` unless spec top-k > 1 or page size > 1; SM100 MHA with no spec (or top-k 1) → `trtllm_mha` when head dims are served, else `fa4`/`triton`, while SM120 has no `trtllm_mha` and falls back to FlashInfer; HIP → `aiter`; MPS → `torch_native`; otherwise FlashInfer if available, no sinks, and FA2 serves the head dims, else Triton. MLA: Hopper `fa3`, SM100 `flashinfer`, HIP `aiter` for 16/128 KV heads else `triton` `python/sglang/srt/arg_groups/model_override_base.py:391-477`.
- **Head-dim gating is explicit.** FlashInfer FA2 requires `qk % 64`, `vo % 64`, and `vo > 256 ⇒ vo % 256`; otherwise the heuristic logs and falls back to Triton `python/sglang/srt/arg_groups/model_override_base.py:378-388`.
- **Prefill and decode can differ.** `attention_backends_of` resolves `(prefill, decode)` with split fields falling back to `attention_backend`; when different, `HybridAttnBackend` composes and wraps once `python/sglang/srt/arg_groups/model_override_base.py:153-166`, `python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:188-249`; introduced in [2810338](https://github.com/sgl-project/sglang/commit/2810338401d0d5abe8ea89be45d69728e6d22602).
- **Draft models override the target's choice.** A draft runner uses `ModelRunner.draft_attention_backend` for both phases and logs the override `python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py:165-186`.
- **DCP + speculative decode is guarded per backend.** `trtllm_mla` refuses DCP with speculative decoding (no cyclic DCP metadata, no rank-local LSE) and names `cutedsl_mla` as the replacement `python/sglang/srt/layers/attention/attention_registry.py:114-126`. Unified-memory DCP target verify is checked against `supports_dcp_target_verify` `.../attention_backend_setup.py:254-275`.
- **Page size is post-processed per backend.** FlashMLA 64, trtllm_mla 32/64, cutedsl_mla 32/64, trtllm_mha 16/32/64/128, hpc_ops 64; default 1 except MUSA and vectorized-5D AITER `python/sglang/srt/arg_groups/overrides.py:1431-1489,1719-1744`.
- **Deterministic inference restricts the backend set.** `_deterministic_attention_backend` validates per-phase choices against `DETERMINISTIC_ATTENTION_BACKEND_CHOICES` `python/sglang/srt/arg_groups/overrides.py:1309-1412`; the runner records both phase names for model dispatch `python/sglang/srt/layers/attention/base_attn_backend.py:108-115`.
- **Out-of-tree linear-attention backends register per platform key.** `register_oot_linear_attention_backend` replaces a fallback class without forking the registry `python/sglang/srt/layers/attention/attention_registry.py:59-77`; added in [8fd3468](https://github.com/sgl-project/sglang/commit/8fd34681caf4afe2ad3b92dbdfba32c587156546).
- **Model overrides pin backends for known models.** DeepSeek V4 forces `dsv4` prefill, Kimi K3 forces `trtllm_mla` prefill, MiniMax M3 forces page size 128 `python/sglang/srt/arg_groups/model_overrides/deepseek_v4.py:67`, `.../kimi_k3.py:100-157`, `.../minimax_m3.py:115-133`.

## 10. Comparison

vLLM separates "what the layer needs" (selector snapshot) from "what the platform prefers" (priority list) and validates every candidate against a capability matrix; SGLang encodes the decisions in factory branches plus one `get_default_attn_backend`, with page-size and model overrides as post-processing. vLLM supports per-KV-group overrides natively; SGLang's per-group analogue is the model-level choice inside `HybridLinearAttnBackend` and per-layer FA overrides. Both compose prefill and decode backends, but vLLM selects per KV group while SGLang builds an explicit hybrid backend object.

## 11. Configuration / Compatibility

- vLLM: `--attention-backend`, `--block-size` (can preclude a higher-priority backend and warns), `AttentionConfig.backend_per_kind`, `--kv-cache-dtype`.
- SGLang: `--attention-backend`, `--prefill-attention-backend`, `--decode-attention-backend`, `--speculative-draft-attention-backend`, `--page-size`, `--enable-deterministic-inference`.
- Hardware: TensorRT-LLM kernels span SM90/SM100/SM120 (FMHA v2 + XQA on SM90/SM120, TRTLLM-GEN on SM100; `python/sglang/srt/layers/attention/trtllm_mha_backend.py:1-12`, `python/sglang/srt/arg_groups/overrides.py:1493-1502`); FlashMLA page 64; HPC-Ops Hopper + page 64; AITER limited head counts; MPS only `torch_native`.
- Model: MLA backends reject non-MLA and vice versa; sparse requires `is_sparse`; cross-attention requires `ENCODER_DECODER` support.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| "No valid attention backend found ... Reasons: {...}" | Every candidate rejected | Read the per-backend reason map; compare with §5 flags |
| Startup passes, wrong output only under spec decode | Backend lacks `UNIFORM_BATCH` / device-query-len support | Check `get_cudagraph_support` and `supports_device_cpu_query_lens_mismatch` |
| Decode slower after upgrade | Auto-selection fell back to Triton | Log the selected backend and priority list at debug |
| `--block-size` warning about precluded backend | User block size conflicts with the preferred kernel | Remove `--block-size` or accept the fallback |
| Page-size assertion in a factory | Constraint post-processing did not apply | Compare resolved page size with §9 |
| Hybrid model crashes in one layer type | Per-group backend lacks that KV kind | Use `backend_per_kind` / model override |

## 13. Performance Evidence

No measured numbers were captured. Backend-vs-backend differences are hardware-, dtype-, and shape-specific and remain `待验证` until measured with `gpu/dtype/shape/metric/value/source`. The priority lists encode maintainer-measured regimes; this page does not restate them as measurements.

## 14. Related Mechanisms

- uses: `mechanisms/attention/attention-architectures.md`
- uses: `mechanisms/attention/attention-kernels.md`
- requires: `mechanisms/attention/attention-data-layout.md`
- requires: `mechanisms/kv-cache-state/kv-quantization.md`
- constrains: `mechanisms/graph-compile/cuda-graph.md`
- extends: `mechanisms/speculative-decoding/speculative-runtime.md`
- extends: `mechanisms/parallelism/decode-context-parallelism.md`
- measured_by: `mechanisms/observability/gpu-kernel-metrics.md`

## 15. Sources

- vLLM: `vllm/v1/attention/selector.py`, `vllm/v1/attention/backends/registry.py`, `vllm/v1/attention/backend.py`, `vllm/platforms/cuda.py`, `vllm/config/attention.py`.
- SGLang: `python/sglang/srt/layers/attention/attention_registry.py`, `python/sglang/srt/model_executor/model_runner_components/attention_backend_setup.py`, `python/sglang/srt/arg_groups/model_override_base.py`, `python/sglang/srt/arg_groups/overrides.py`, `python/sglang/srt/arg_groups/choices.py`.
