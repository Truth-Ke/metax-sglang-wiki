---
id: mechanism.disaggregation.afd
type: mechanism
domain: disaggregation
family: afd
title: Attention/FFN Disaggregation
aliases: [AFD, attention-FFN split, FFN disaggregation]
frameworks: [vllm, sglang]
phases: [prefill, decode]
bottlenecks: [compute, network]
scope: [layer, gpu, engine, replica]
model_patterns: [dense, moe, mla]
priority: P2
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'Inside a transformer layer, attention and FFN have different scaling: attention grows with context length and KV cache, FFN grows with hidden size and (for MoE) expert count.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Attention/FFN Disaggregation

## 1. Problem

Inside a transformer layer, attention and FFN have different scaling: attention
grows with context length and KV cache, FFN grows with hidden size and (for
MoE) expert count. A single parallel layout forces both onto the same TP/EP
degree. AFD splits attention and FFN into separate stages with their own
batching and parallelism, exchanging hidden states between them. The symptom
AFD targets is a layer where one half is compute-starved while the other is
over-provisioned, or a parallelism choice that is optimal for only one half.

## 2. First Principles

For a token batch of `T` tokens, hidden `h`, attention cost `A(T, ctx, heads)`
and FFN cost `F(T, h, experts)`:

```
Colocated layer:  T_layer = A + F
AFD layer:        T_layer = max(A + t_send, F) + t_recv + ε
Hidden bytes per layer = T · h · d
```

AFD pays when `A` and `F` can run concurrently on separate pools and the
hidden-state transfer `2·T·h·d/B` is smaller than the idle time it removes.
For decode (`T` small), hidden bytes are small but the transfer is on the
per-step critical path, so latency — not bandwidth — dominates. For prefill
(`T` large), the transfer is bandwidth-bound. The crossover differs by phase,
which is why AFD is usually a prefill or large-batch mechanism.

## 3. Mechanism

A layer is cut into an attention stage and an FFN stage. The attention stage
owns Q/K/V projection, attention and output projection; the FFN stage owns the
MLP or MoE block. Each stage has its own worker pool and parallel degree
(attention TP/CP, FFN TP/EP). Between stages, the residual stream and hidden
states are handed off; layer ownership can alternate (attention on stage A,
FFN on stage B, next layer back on A) so both stages stay busy, at the cost of
two transfers per layer pair.

Correctness requires that the residual, normalization placement and any
layer-local state (KV cache for attention, expert routing for FFN) stay with
the owning stage, and that the handoff preserves dtype and layout.

## 4. Algorithm / Dataflow

1. Embedding enters the attention stage for layer `l`.
2. Attention computes and writes the hidden state to a handoff buffer.
3. FFN stage reads the buffer, computes the MLP/MoE block, writes back.
4. Attention stage continues layer `l+1` (or the FFN stage owns the next
   layer's FFN while attention proceeds).
5. With alternating ownership, sends and receives pipeline across layers.

Serial boundary: the FFN read of layer `l` cannot start before the attention
write completes; the next layer's attention cannot start before the FFN write
completes unless the layer graph is split further.

## 5. Data Structures / Tensor Layout

- Hidden-state handoff buffer: `[T, h]` in the model dtype, plus the residual
  stream and any per-token metadata (positions, sequence lengths).
- Layer ownership map: which stage owns attention vs FFN per layer, and the
  corresponding KV/expert placement.
- No framework-native AFD structure exists at the pins; the nearest generic
  structures are the vLLM KV-connector metadata (for arbitrary tensor regions)
  and the SGLang layer-boundary contracts.
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:344-370`,
  `python/sglang/srt/layers/layer_boundary/boundary.py:1-25`

## 6. Cost Model

- Compute: `A` on the attention pool, `F` on the FFN pool; if `A ≈ F`, a 2-way
  split can nearly halve layer time; if `A ≪ F`, the attention pool idles.
- Memory: each stage holds only its half of the weights, plus the handoff
  buffer; attention still holds the KV cache.
- Communication: `2·T·h·d` bytes per layer (send + return), or `T·h·d` with
  one-way alternating ownership; on the per-step critical path for decode.
- When it helps: `A/F` within `[0.5, 2]`, large `T`, and a link fast enough
  that the handoff is below the idle time removed.
- When it does not: decode with small `T` (latency-bound handoff), or a model
  whose FFN is much larger than attention.

## 7. When It Helps / When It Does Not

- Helps: large-batch prefill, MoE models where FFN EP degree should differ from
  attention TP, and clusters where attention and FFN have different optimal
  replication.
- Does not help: single-request decode, short layers, or a slow inter-stage
  link.
- Model dependence: MoE models have a natural FFN/attention split; MLA changes
  the attention memory profile; dense models with a small MLP gain little.

## 8. vLLM Implementation

- `unknown` — **no native AFD at the pin.** Searches: `grep -rin "afd" vllm/ docs/
  examples/` returns no AFD implementation (only an unrelated comment about
  "attention/FFN peer buffers" in a Mistral Large 4 fused-decode layout at
  `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py:488`);
  no `AttentionFFN`/`attention_ffn` symbol exists.
- Nearest primitive: pipeline parallelism splits layers across stages but keeps
  one engine and one model-parallel group per stage, not separate attention/FFN
  pools. `vllm/distributed/parallel_state.py:2365-2380`
- Nearest transport: PP uses CUDA copy engines on a side stream with GPU-side
  flags, which is exactly the handoff primitive AFD would need.
  [ce896d69cc8](https://github.com/vllm-project/vllm/commit/ce896d69cc80bfd8393d457629cfbc3a9427979d)
  `vllm/distributed/pp_transport/copy_engine.py:1-45`
- Nearest connector: the KV connector interface can move arbitrary tensor
  regions between instances; the debug `ExampleHiddenStatesConnector` extracts
  hidden states from a cache group and ships them, but it is built for
  `extract_hidden_states` speculative decoding, not AFD.
  [9433acb8dfd](https://github.com/vllm-project/vllm/commit/9433acb8dfdafa560dbee4d67bc286ab3543db39)
  `vllm/distributed/kv_transfer/kv_connector/v1/example_hidden_states_connector.py:100-140`
- The KV connector API itself is the extension point an AFD implementation
  would use for per-layer hidden-state regions.
  [3408e471597](https://github.com/vllm-project/vllm/commit/3408e471597e7a36ca79fab5fc849f4fb5576df8)
  `vllm/distributed/kv_transfer/kv_connector/v1/base.py:344-460`

## 9. SGLang Implementation

- `unknown` — **no native AFD at the pin.** Searches: `grep -rin "\bafd\b|attention_ffn|
  ffn_disaggregat" docs/ python/ --include=*.md --include=*.mdx
  --include=*.py` returns no hits.
- Nearest primitive: `--pp` splits layers across pipeline stages inside one
  engine; the PP group is a normal `GroupCoordinator`.
  `python/sglang/srt/distributed/parallel_state.py:3119-3140`
- Nearest transport: the encoder disaggregation path moves encoder embeddings
  between processes, i.e. a hidden-state-like handoff, but at the
  encoder/language boundary rather than per layer.
  [8a123cbd0e1](https://github.com/sgl-project/sglang/commit/8a123cbd0e1c1ca735615a071d46879b72f6235d)
  `python/sglang/srt/disaggregation/encoder/receiver.py:1904-1990`
- Nearest engine split: decoupled speculative decoding runs drafter and
  verifier as separate engines connected by a ZMQ IPC mesh, which is an
  engine-level split (not attention/FFN).
  [f444b5897bf](https://github.com/sgl-project/sglang/commit/f444b5897bf0328e60e4f9a1056300804deb9b7b)
  `python/sglang/srt/arg_groups/fields/disagg.py:24-53`
- Nearest stage contract: `layer_boundary` declares what each stage produces
  and needs (attention/FFN inputs, residual, TP/CP moves) inside one process;
  it is the vocabulary an AFD split would reuse, not an AFD runtime.
  [d558ac2f3e7](https://github.com/sgl-project/sglang/commit/d558ac2f3e7a59a876bbce4687fa49334de777fa)
  `python/sglang/srt/layers/layer_boundary/boundary.py:1-100`

## 10. Comparison

Neither framework implements AFD at these pins. vLLM's split points are PP
(whole layers), P/D (KV), and E/P/D (encoder); SGLang's are PP, P/D, EPD,
decoupled spec and layer-boundary fusion. An AFD implementation would need a
per-layer hidden-state handoff, stage-local scheduling, and a layer ownership
map; none exists as a supported configuration, so any deployment claiming AFD
on these pins is custom code.

## 11. Configuration / Compatibility

- vLLM: no AFD flag. The closest supported flags are `--pipeline-parallel-size`
  and the P/D connector configuration.
  `vllm/distributed/parallel_state.py:2365-2380`
- SGLang: no AFD flag. Closest supported flags are `--pp-size`,
  `--disaggregation-mode`, `--encoder-only`/`--language-only`, and
  `--decoupled-spec-role`.
  `python/sglang/srt/arg_groups/fields/disagg.py:24-60`
- Compatibility note: an AFD split must keep attention KV and FFN expert
  placement consistent with the layer ownership map; neither runtime validates
  this because neither supports it.

## 12. Failure Modes / Diagnostics

- If building AFD on the connector API: a per-layer handoff adds one transfer
  per layer, so the decode step becomes latency-bound; measure the handoff
  against layer compute before committing.
- Symptom: attention pool idle while FFN pool is saturated. Check the `A/F`
  ratio; AFD cannot fix an imbalanced split.
- Symptom: wrong residual/normalization after the split. Check whether the
  cut is before or after the residual add and which stage owns the norm.
- Symptom: KV cache and FFN stage disagree on layer count. Check the ownership
  map; PP-style layer partitioning assumes contiguous whole layers.

## 13. Performance Evidence

- No measured AFD result exists in either repository at the pins; no paper or
  blog is cited here. gpu/dtype/shape: 未注明; metric/value: 待验证.
- The handoff primitive's cost is measurable with the PP transport or KV
  connector metrics, but no AFD-specific number is recorded.
  `vllm/distributed/kv_transfer/kv_connector/v1/metrics.py:19-177`

## 14. Related Mechanisms

- alternative_to: [Pipeline Parallelism](../parallelism/pipeline-parallelism.md),
  [Expert Parallelism](../parallelism/expert-parallelism.md)
- uses: [KV Handoff](kv-handoff.md)（若复用 connector）,
  [Communication/Compute Overlap](../communication/communication-overlap.md)
- requires: [Attention Architectures](../attention/attention-architectures.md),
  [MoE Pipeline](../moe/moe-pipeline.md)
- measured_by: [Communication Metrics](../observability/communication-metrics.md)
- failure_mode: [Pipeline Parallelism](../parallelism/pipeline-parallelism.md)

## 15. Sources

- vLLM: `vllm/distributed/pp_transport/copy_engine.py`,
  `vllm/distributed/kv_transfer/kv_connector/v1/`,
  `vllm/models/mistral/mistral_large4/amd/specialized_decode/mono/layout.py`.
- SGLang: `python/sglang/srt/layers/layer_boundary/`,
  `python/sglang/srt/disaggregation/encoder/`,
  `python/sglang/srt/arg_groups/fields/disagg.py`.
- Search evidence for absence is stated in sections 8 and 9; commits are
  inline above.
