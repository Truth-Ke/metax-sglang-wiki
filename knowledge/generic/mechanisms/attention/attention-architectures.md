---
id: mechanism.attention.architectures
type: mechanism
domain: attention
family: attention-architecture
title: Attention Architectures
aliases: [MHA, MQA, GQA, MLA, DSA, sliding-window attention, linear attention, hybrid attention]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [hbm-capacity, hbm-bandwidth, compute]
scope: [layer]
model_patterns: [dense, gqa, mqa, mla, sparse, linear, hybrid, multimodal, moe]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Every attention architecture trades KV-cache bytes against the key set each token can read.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Attention Architectures

## 1. Problem

Every attention architecture trades KV-cache bytes against the key set each token can read. The operator sees the consequence before knowing the cause: OOM at long context, decode saturating HBM bandwidth at batch 1, or startup failing because the selected backend does not implement the model's cache geometry. The runtime must know, per layer, the KV-head count, whether K/V are per-head or one latent, whether keys are filtered (sliding window, sparse top-k), or whether the layer keeps a recurrent state instead of a KV cache.

## 2. First Principles

For `n_h` query heads, `n_kv` KV heads, head dim `d`, and `b` bytes per element:

```
MHA/GQA/MQA: KV bytes/token = 2 * n_kv * d * b   (n_kv = n_h, n_h/G, or 1)
MLA:         KV bytes/token = (kv_lora_rank + qk_rope_head_dim) * b
```

DSA stores the full cache plus an index-K cache and reads only `top_k` keys. SWA bounds the read set to `W` tokens (the pool may still retain the full sequence). A linear/recurrent layer stores a state independent of sequence length and updates it in place, with no growing KV.

Decode reads `2 * n_kv * d * L * b` bytes per token per layer for `2 * n_h * d` FLOPs. The FLOP/byte ratio, not absolute FLOPs, decides whether decode is HBM- or compute-bound; MLA and GQA win by shrinking the K/V term.

## 3. Mechanism

Four axes define an architecture: head sharing (MHA/GQA/MQA), KV compression (MLA latent), key visibility (full, SWA, block-sparse, top-k), and recurrence (Mamba2/GDN/KDA). The serving invariant is that cache layout, metadata builder, and kernel family agree with every layer's axis set. Models may mix axes per layer (hybrid SWA+full, linear+full, skip-topk DSA), so architecture is resolved per layer group, not per model.

## 4. Algorithm / Dataflow

**MHA/GQA/MQA:** project q,k,v; RoPE; append K/V at write slots; attention reads the block table over the visible range; output projection.

**MLA:** down-project K/V to a `kv_lora_rank` latent plus a decoupled RoPE key; store the concatenation once per token. Execution either up-projects the latent to per-head K/V for dense-MHA prefill, or absorbs `W_UK` into Q and `W_UV` into the output so decode reads the latent directly.

**Sparse (DSA/NSA):** a low-dim indexer scores past tokens against an index-K cache, selects top-k, and the main kernel gathers only those rows; "shared"/"skip-topk" layers reuse the previous layer's indices.

**Sliding window:** the kernel clamps KV to `[L-W, L]` (optionally with a sink); hybrid models keep a separate window sub-pool.

**Linear/recurrent:** causal convolution plus a gated delta-rule or SSM recurrence updates a per-request state; prefill processes chunks and may emit checkpoints, decode updates the state and emits one token.

## 5. Data Structures / Tensor Layout

| Architecture | Per-token cache | Read set | State |
|---|---|---|---|
| MHA | `[n_h, d]` K + V | all cached tokens | paged KV |
| GQA/MQA | `[n_kv, d]` K + V | all cached tokens | paged KV |
| MLA | one `[kv_lora_rank + qk_rope_head_dim]` latent | all cached tokens | paged KV (1 head) |
| DSA | latent + index-K (+ scales) | top-k tokens | paged KV + index pool |
| SWA | per-head K/V | last `W` tokens | window sub-pool |
| GDN/KDA/Mamba2 | none | none | recurrent + conv state |

vLLM describes groups with `AttentionSpec` (`num_kv_heads`, `head_size`, `head_size_v`, `kv_quant_mode`, `num_head_slots`, `tokens_per_state`, `cache_role`) at `vllm/v1/kv_cache_interface.py:457-515`; `MambaSpec` is a separate recurrent-state spec at `vllm/v1/kv_cache_interface.py:551-628`. SGLang selects a pool class (`MHATokenToKVPool`, `MLATokenToKVPool`, `DSATokenToKVPool`, `HybridLinearKVPool`) whose buffer shape encodes the architecture `python/sglang/srt/mem_cache/memory_pool.py:2448,5076,5685,4443`.

## 6. Cost Model

- **Compute:** prefill `O(L² n_h d)`; decode `O(L n_h d)`. MLA adds up-projection FLOPs when not absorbed; sparse adds indexer `O(L d_idx)` and top-k.
- **Memory:** see §5. MLA cuts capacity by `(2 n_kv d)/(kv_lora_rank + qk_rope_head_dim)`; sparse cuts read bandwidth, not capacity; linear cuts capacity to a constant.
- **Communication:** TP shards KV heads; `n_kv < TP` replicates KV (MLA always `n_kv=1`). DCP splits sequence and adds a cross-rank LSE merge.
- **Helps:** MLA/GQA at long context and bandwidth-bound decode; DSA when `top_k ≪ L`; linear when bounded memory is acceptable.
- **Does not:** MLA up-projection/layout at short context; sparse when indexer+gather dominate; linear when exact long-range retrieval is needed.

## 7. When It Helps / When It Does Not

- Long context, decode-heavy: MLA or GQA wins; TP ≤ KV heads keeps KV sharded, MLA benefits more from DCP than TP.
- Short context, large batch: full MHA avoids indexer/latent overhead.
- Local structure (code, audio, vision): SWA is cheap but cannot recall distant tokens; hybrid full+SWA is the compromise.
- Sparse models require a trained indexer and a gather-capable backend; generic FlashAttention cannot serve them.
- Hybrid linear models require a state pool and prefix-cache/spec-decode checkpointing, not just KV block copy.

## 8. vLLM Implementation
- **MHA/MQA/GQA are one layer class.** `Attention` takes `num_heads`, `num_kv_heads`, `head_size`, `head_size_v`; sliding window resolves per layer from `per_layer_sliding_window`, else `cache_config.sliding_window` `vllm/model_executor/layers/attention/attention.py:256-301`.
- **Attention type is explicit.** `AttentionType` covers decoder/encoder/encoder-only/encoder-decoder; backends advertise types via `supports_attn_type`; cross metadata wraps the base builder `vllm/v1/attention/backend.py:34-49,268-275`, `vllm/model_executor/layers/attention/cross_attention.py:81`.
- **MLA is a separate layer.** `MLAAttention` sets `head_size = kv_lora_rank + qk_rope_head_dim`, `num_kv_heads = 1`, and can run dense-MHA prefill `vllm/model_executor/layers/attention/mla_attention.py:447-533`; moved into `model_executor` in [2263d44](https://github.com/vllm-project/vllm/commit/2263d44b688902aa3fd384ecdd7e3db3460b01e0).
- **Sparse MLA reuses the MLA layer with an indexer.** `SparseMLACommonImpl` reads top-k from a shared buffer and supports layers with no indexer `vllm/model_executor/layers/attention/sparse_mla_attention.py:922-930`; DSV4 sparse metadata was decoupled in [2a983c7](https://github.com/vllm-project/vllm/commit/2a983c79acdbe78fa62e67eaa87ed4bbb7c8257e).
- **GDN and Mamba2 are separate backends.** `GDNAttentionBackend` plans prefill checkpoints and decode state updates `vllm/v1/attention/backends/gdn_attn.py:131-204`; Qwen3-Next introduced the path in [e93f4cc](https://github.com/vllm-project/vllm/commit/e93f4cc9e37484009f74e15d3111a1f335c532a5). `MAMBA2`/`LINEAR`/`GDN_ATTN` map to classes outside the attention selector `vllm/v1/attention/backends/registry.py:301-304`.
- **Sliding window is a declared capability** `vllm/v1/attention/backend.py:202-209`, made explicit in [bea70c7](https://github.com/vllm-project/vllm/commit/bea70c7cfc10303f843cb4bda0e990e88f525f76). Hybrid models split KV into groups described by `cache_role`, `is_index_group_leader`, and `topk_buffer_width` `vllm/v1/kv_cache_interface.py:457-486`, with recurrent groups described by `MambaSpec` `vllm/v1/kv_cache_interface.py:551-628`.

## 9. SGLang Implementation
- **One attention layer serves MHA/GQA/MLA.** `RadixAttention` carries `tp_q_head_num`, `tp_k_head_num`, `v_head_dim`, `sliding_window_size`, `is_cross_attention`; MLA is `num_kv_heads=1` with a compressed head dim `python/sglang/srt/layers/radix_attention.py:60-105`.
- **MLA model code compresses before attention.** `DeepseekV2AttentionMLA` computes `kv_a_layernorm` and feeds `RadixAttention` with `head_dim = kv_lora_rank + qk_rope_head_dim`, `num_kv_heads=1`, `v_head_dim=kv_lora_rank`, plus a dense `attn_mha` prefill variant `python/sglang/srt/models/deepseek_v2.py:2114,2281,2303-2350`; Triton MLA started in [e1eae1f](https://github.com/sgl-project/sglang/commit/e1eae1fd15ed8e125ddcd18d0193ae8529c0c309).
- **DSA is a backend plus an indexer.** `DeepseekSparseAttnBackend` owns sparse metadata/gather; `Indexer` computes top-k, with shared/skip layers from `indexer_types` or `cli_factor` `python/sglang/srt/layers/attention/dsa_backend.py:804`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py:311`, `python/sglang/srt/configs/model_config.py:616-641`; the NSA→DSA rename is [8131641](https://github.com/sgl-project/sglang/commit/8131641bc66eb07ba42cdaea58dca8a3c8c0340d).
- **Hybrid linear attention dispatches per layer.** `HybridLinearAttnBackend` routes full layers to the attention backend and linear layers to Mamba2/GDN/KDA; detection lives in `mamba2_config`, `hybrid_gdn_config`, `hybrid_kda_config`, `hybrid_lightning_config` `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py:1188,1496`, `python/sglang/srt/configs/hybrid_arch.py:34-140`; Qwen3-Next introduced it in [30c6e1f](https://github.com/sgl-project/sglang/commit/30c6e1f56967957615f4402b17e1ce6e15d63785).
- **Sparse non-MLA models have dedicated backends.** MiniMax owns a backend family (`MiniMaxBF16SparseAttnBackend`, MSA-v1, NPU, ROCm) `python/sglang/srt/layers/attention/minimax_sparse/bf16_backend.py:29`, `.../msa_v1_backend.py:30`, introduced in [4991bd3](https://github.com/sgl-project/sglang/commit/4991bd33ae1c9d7468394eaf966d7db88f352b7b); Qwen sparse is `QwenSparseAttnBackend` `python/sglang/srt/layers/attention/qwen_sparse_attn_backend.py:339`.
- **Sliding-window layers address a window sub-pool** resolved by `resolve_window_kv_pool` / `resolve_window_id_space` `python/sglang/srt/layers/attention/base_attn_backend.py:29-70`.

## 10. Comparison

vLLM models architecture as distinct layer classes (`Attention`, `MLAAttention`, `SparseMLACommonImpl`) plus a KV-spec type system; SGLang keeps one `RadixAttention` interface and moves architecture into model classes and pool subclasses. vLLM resolves one physical KV layout across all backends and expresses per-layer differences as `AttentionSpec` fields; SGLang selects a pool class whose buffer shape is the layout. Both gate linear/recurrent layers outside paged attention, but vLLM uses `MambaAttentionBackendEnum` while SGLang composes them in `HybridLinearAttnBackend`. Sparse attention is backend-specific in both.

## 11. Configuration / Compatibility

- vLLM: `--attention-backend` (auto default), `AttentionConfig.backend_per_kind` for per-KV-group overrides `vllm/config/attention.py:40-60`.
- SGLang: `--attention-backend`, `--prefill-attention-backend`, `--decode-attention-backend` `python/sglang/srt/arg_groups/model_override_base.py:153-166`.
- Head-dim gate: FlashInfer FA2 needs `qk % 64`, `vo % 64`, and `vo > 256 ⇒ vo % 256`; otherwise Triton `python/sglang/srt/arg_groups/model_override_base.py:378-388`.
- Page size: SGLang defaults 1 and forces backend values (FlashMLA 64, trtllm_mla 32/64, trtllm_mha 16/32/64/128, hpc_ops 64) `python/sglang/srt/arg_groups/overrides.py:1431-1489,1719-1744`; vLLM defaults 64 and backends constrain kernel block size `vllm/config/cache.py:185-191`.
- Model hooks force `page_size=128` for MiniMax M3, `dsv4`/`trtllm_mla` for DeepSeek V4/Kimi K3 `python/sglang/srt/arg_groups/model_overrides/minimax_m3.py:115-133`, `.../deepseek_v4.py:67`, `.../kimi_k3.py:100-157`.

## 12. Failure Modes / Diagnostics

| Symptom | Likely cause | Cheapest check |
|---|---|---|
| "MLA not supported" / "non-MLA not supported" | Architecture and backend disagree | Print backend `supports_mla()` and selector `use_mla` |
| OOM at long context | MLA/GQA absent or KV dtype too wide | Compare bytes/token from §2 with capacity |
| Decode HBM-bound at batch 1 | Full MHA with large `n_kv` | Compare KV bytes/token with GQA/MLA |
| Sparse model dense or crash in gather | Backend lacks top-k support | Check `is_sparse()` / DSA backend class |
| Hybrid state corrupt after preemption | Missing state checkpoint/rollback | Check state pool; see `hybrid-state` page |
| Page-size assertion | Backend page constraint not applied | Compare resolved page size with §11 |

## 13. Performance Evidence

No measured numbers were captured. MLA/GQA/DSA/linear gains are analytic consequences of §2 and §6 and remain `待验证` for any specific `gpu/dtype/shape/metric`.

## 14. Related Mechanisms

- implements: `mechanisms/attention/attention-algorithms.md`
- requires: `mechanisms/kv-cache-state/kv-layout-addressing.md`
- requires: `mechanisms/kv-cache-state/paged-kv-allocation.md`
- extends: `mechanisms/kv-cache-state/hybrid-state.md`
- uses: `mechanisms/attention/attention-backend-dispatch.md`
- uses: `mechanisms/attention/attention-kernels.md`
- alternative_to: `mechanisms/kv-cache-state/kv-quantization.md`
- measured_by: `mechanisms/observability/gpu-kernel-metrics.md`

## 15. Sources

- vLLM: `vllm/model_executor/layers/attention/attention.py`, `.../mla_attention.py`, `.../sparse_mla_attention.py`, `vllm/v1/attention/backends/gdn_attn.py`, `vllm/v1/attention/backends/registry.py`, `vllm/v1/kv_cache_interface.py`.
- SGLang: `python/sglang/srt/layers/radix_attention.py`, `python/sglang/srt/models/deepseek_v2.py`, `python/sglang/srt/layers/attention/dsa_backend.py`, `python/sglang/srt/layers/attention/dsa/dsa_indexer.py`, `python/sglang/srt/layers/attention/hybrid_linear_attn_backend.py`, `python/sglang/srt/configs/hybrid_arch.py`, `python/sglang/srt/mem_cache/memory_pool.py`.
