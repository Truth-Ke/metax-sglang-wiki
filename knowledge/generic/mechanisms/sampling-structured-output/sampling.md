---
id: mechanism.sampling-structured-output.sampling
type: mechanism
domain: sampling-structured-output
family: sampling
title: Sampling
aliases: [Token Sampling, Top-k, Top-p, Min-p, Logits Processor, Penalties, FlashInfer Sampling, Fused Sampler]
frameworks: [vllm, sglang]
phases: [decode]
bottlenecks: [hbm-bandwidth, kernel-launch, compute]
scope: [operator, layer, engine]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Sampling turns one logits row into one token.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Sampling

## 1. Problem

Sampling turns one logits row into one token. It is tiny in FLOPs but paid
every decode step, and a naive implementation reads and sorts the whole
vocabulary per row. At 128k–256k vocab and hundreds of rows, sort-based
top-k/top-p plus separate penalty/bias/processor kernels become a visible TPOT
fraction and a launch-bound tail. Symptoms: decode latency that does not improve
with model-kernel work, or batch-dependent token choices.

## 2. First Principles

Sampling is a categorical draw from a distribution derived from logits:

```
logits --penalties/bias/processors--> logits' --/T--> logits'/T
       --truncation--> support S --softmax--> probs --draw--> token
```

Truncation restricts support and renormalizes; it is not a draw. Top-k keeps the
`k` largest logits, top-p the smallest set whose cumulative probability reaches
`p`, min-p tokens with `prob >= min_p*max_prob` (`logit >= max_logit +
log(min_p)`). Temperature scales before truncation, so it changes support, not
only the draw. For a given seed/position the draw must not depend on batch
composition, hence `hash(seed, position, token)`. Per-row cost: one vocabulary
read for max/softmax, one selection or sort, one draw; sort is `O(V log V)`,
top-k `O(V log k)`, fused rejection avoids sorting but reads the distribution.

## 3. Mechanism

The invariant is a fixed stage order with per-request parameters applied in a
known sequence, then either argmax (greedy), a truncated categorical draw, or a
fused sample kernel. Stages that edit logits are separable or fused; stages that
read history (penalties) keep per-request state. Identical
`(params, seed, position)` must produce identical tokens regardless of batch,
and logprobs must come from the same post-processing the sampler used.

## 4. Algorithm / Dataflow

1. Request-state stages: penalties, logit bias, bad words, custom processors,
   grammar mask, watermark; then sanitize NaN/inf if enabled.
2. Temperature, then min-p (threshold relative to the row max).
3. Top-k and top-p jointly, so support matches fused samplers.
4. Draw: argmax, Gumbel-max, multinomial, or fused top-k/top-p sampler.
5. Compute logprobs from the same processed logits; commit and update history.

Order is a contract: bias adds before penalties scale (they do not commute),
custom processors run after built-in filters but before temperature, and
thinking-budget forcing runs last.

## 5. Data Structures / Tensor Layout

- Logits — `[num_rows, V]` FP32; rows are requests in decode and
  `requests*(K+1)` in a speculative verify.
- Per-request state — temperature, top_k, top_p, min_p, seed,
  `[max_num_reqs]`; UVA-backed in vLLM so host writes need no copy.
- Penalty state — prompt bin mask `[reqs, ceil(V/32)]` and output counts
  `[reqs, V]` in vLLM; SGLang keeps a shared table of output-token counts
  `[capacity, V]` and output lengths per penalty index.
  `python/sglang/srt/sampling/penalties.py:87-93`
- Sampling facts — batch booleans (`all_greedy`, `need_top_k/top_p/min_p`,
  `max_top_k`, `seeded`) derived once per launch.
- Top-k output — token ids and optionally weights for `return_sampling_mask`;
  seeds are per request and the draw is `hash(seed, position, token)`.

## 6. Cost Model

- **Memory:** one or two `[rows, V]` FP32 buffers; at 256k vocab and 512 rows
  this is 512 MiB per buffer, which is why verify chunks the logits and why
  engines avoid a processed copy when no stage needs it.
- **Compute:** full-vocabulary max/softmax per row; sort vs selection vs fused
  rejection decides the constant.
- **Kernel launch:** at batch 1 several small kernels can cost more than work;
  skipping empty stages and fusing is the main optimization.
- **Helps:** skip stages no row needs, fuse top-k/top-p with the draw, select
  instead of sort, seed with a batch-order-independent Gumbel draw.
  **Does not:** very large batch, where the vocabulary read is amortized.

## 7. When It Helps / When It Does Not

- Greedy: argmax only; penalties still need per-request history.
- Large vocab: fused/rejection samplers and split top-p matter most.
- Small batch: launch overhead dominates; stage skipping and graphs help.
- Structured output: CPU grammar-mask construction can dominate the sampler.
- Speculative decoding: verify processes `K+1` rows and shares post-processing.
- Deterministic/RL serving: seeded draws must be batch-invariant.

## 8. vLLM Implementation

- The sampler applies built-in processors in a fixed order — logit bias,
  penalties, bad words, then custom processors — because bias and penalties do
  not commute. `vllm/v1/worker/gpu/sample/sampler.py:60-72`
- Per-request state is staged on the host into UVA-backed device tensors; a
  request needing no processing skips the logits-editing path.
  `vllm/v1/worker/gpu/sample/states.py:17-79`
- Temperature 0 is greedy; the Gumbel kernel reduces to argmax at temp 0. The
  default fused sampler is FlashInfer (`VLLM_USE_FLASHINFER_SAMPLER` defaults
  to True); a batch with greedy rows, per-request seeds or processed-logprob
  output falls back to Triton top-k/top-p with a PyTorch path supporting
  top-p-only and masked rows. `vllm/envs.py:50`,
  `vllm/v1/worker/gpu/sample/sampler.py:91`,
  `vllm/v1/worker/gpu/sample/sampler.py:301-312`,
  `vllm/v1/sample/ops/topk_topp_sampler.py:70-132`,
  `vllm/v1/sample/ops/topk_topp_sampler.py:198-270`,
  `vllm/v1/worker/gpu/sample/gumbel.py:172-200`,
  `vllm/v1/sample/ops/topk_topp_triton.py:118`
- In the Triton fallback, the split top-p path computes per-block statistics,
  a cumulative-mass ladder and a mask kernel; it is selected only for small
  batches (`batch_size <= _SPLIT_MAX_BATCH = 64`), with fixes for huge logits
  and cross-block ties.
  `vllm/v1/sample/ops/topk_topp_triton.py:946-947,961,981`
  [7b6310c](https://github.com/vllm-project/vllm/commit/7b6310c109135b1b4aba42ed363697987380fd10)
  [852989f](https://github.com/vllm-project/vllm/commit/852989f580820849113d67d13fd8053e279d0444)
  `vllm/v1/sample/ops/topk_topp_triton.py:1003,1233,1391`
- FlashInfer is the default fused path on CUDA and is used only when it can
  honor the mix: no greedy rows, no explicit seeds, no processed-logprob output,
  and more than 16 SMs (FlashInfer 0.7+ rejects multi-CTA top-k masking on
  <=16 SMs). `vllm/v1/sample/ops/topk_topp_sampler.py:70-132`,
  `vllm/v1/worker/gpu/sample/sampler.py:91`,
  `vllm/v1/worker/gpu/sample/sampler.py:301-312`
- Min-p is a Triton threshold kernel: `max_logit + log(min_p)`; below it becomes
  `-inf`, and the kernel returns immediately at `min_p == 0`.
  `vllm/v1/worker/gpu/sample/min_p.py:8-53`
- Repetition/frequency/presence penalties use a prompt bitmask plus output token
  bins; the kernel is skipped when no request needs it. [4e498b5](https://github.com/vllm-project/vllm/commit/4e498b5e5c07480cfb8c046128f0ef8d9a60d8ef)
  `vllm/v1/worker/gpu/sample/penalties.py:23-110,186-303`
- Custom logits processors are a V2 interface with per-request state,
  validation and a documented pipeline position; DRY is the example.
  [5302d1f](https://github.com/vllm-project/vllm/commit/5302d1fe40e6969b854e0ab288d34825653767c6)
  `vllm/v1/worker/gpu/sample/logits_processor/interface.py:24-130`
- Seeded sampling uses a murmur3 hash of `(seed, position, token)` and a Gumbel
  draw; draft and verify streams are domain-separated.
  `vllm/v1/worker/gpu/sample/gumbel.py:100-200`
- Thinking-budget forcing runs after custom processors and before temperature.
  `vllm/v1/worker/gpu/sample/thinking_budget.py:22-130`

## 9. SGLang Implementation

- `SamplingParams` normalizes temperature 0 to greedy (`top_k = 1`) and
  `top_k = -1` to the whole vocabulary; it validates top-p, min-p, penalties.
  `python/sglang/srt/sampling/sampling_params.py:158-300`
- `SamplingFacts` is derived once per launch: `all_greedy`, `any_greedy`,
  `need_top_k/top_p/min_p`, `max_top_k`, `seeded`, and which stages run.
  `python/sglang/srt/sampling/sampling_batch_info.py:39-97`
- `SamplingBatchInfo` is one launch-state object grouped by writer (parameters,
  penalties, grammar, watermark, processors, mask capture). [121824f](https://github.com/sgl-project/sglang/commit/121824f3937cee4b2b5b259431da0cdaf967adb3)
  `python/sglang/srt/sampling/sampling_batch_info.py:101-243`
- `SamplingPipeline` writes the stage order once for decode and every
  speculative verify: penalty -> grammar -> bias -> watermark -> custom
  processor -> sanitize -> sampler/accept -> commit.
  `python/sglang/srt/sampling/sampling_pipeline.py:1-27,75-160`
- The greedy path is one argmax kernel; the random path fuses softmax with
  temperature and overwrites logits with probabilities.
  `python/sglang/srt/layers/sampler.py:143-345`
- The sampling backend is chosen at startup: FlashInfer joint top-k/top-p when
  the platform provides it, otherwise the PyTorch fallback (explicitly
  documented as slower); `ascend` and `intel_xpu` are platform backends. A
  batch containing seeded rows is forced onto PyTorch because FlashInfer seeds
  depend on the batch slot.
  `python/sglang/srt/arg_groups/overrides.py:1214-1223`,
  `python/sglang/srt/arg_groups/choices.py:197`,
  `python/sglang/srt/layers/sampler.py:388-465`
- In the FlashInfer min-p path top-p runs before top-k renormalization; the
  joint path uses `filter_apply_order="joint"`.
  `python/sglang/srt/layers/sampler.py:398-445`
- The PyTorch fallback sorts only the `max(top_k)` leading columns when the
  batch has no seeded row and no mask capture; columns beyond the largest top-k
  carry no surviving mass. [4165222](https://github.com/sgl-project/sglang/commit/41652225d0e52cbbad63ffd7f052ac19806b027a)
  `python/sglang/srt/layers/sampler.py:828-890`
- Unseeded sampling uses `torch.multinomial` or opt-in Gumbel-max; seeded
  sampling uses `murmur_hash32(seed, position, token)` in float64 and a Gumbel
  draw, independent of batch order. `python/sglang/srt/layers/sampler.py:985-1067`
- Penalties keep per-request history in a shared pool; decode applies them in
  place and verify applies them along each row's draft prefix. [d643847](https://github.com/sgl-project/sglang/commit/d643847f00977410474b72b4aa950a211199b859)
  `python/sglang/srt/sampling/penalties.py:127-200,363-560`
- Custom processors are per-request callables; on verify each row runs on its
  own history. [4616431](https://github.com/sgl-project/sglang/commit/46164314e5d61b9a3be08928239a50485f696ade)
  `python/sglang/srt/sampling/custom_logit_processor.py:46-80,553`
- `return_sampling_mask` streams support/logprobs; with speculation it is
  limited to DFlash and rejects min-p or non-exact thresholds.
  `python/sglang/srt/sampling/sampling_mask.py:1-120`,
  `python/sglang/srt/speculative/spec_sampling_mask.py:24-45`

## 10. Comparison

vLLM keeps state in UVA-backed per-request tensors and derives stage skips on
the host; SGLang packages the same idea as `SamplingFacts` plus one launch-state
object. vLLM's default fused path is FlashInfer with strict eligibility;
ineligible batches fall back to Triton top-k/top-p (split top-p at small batch).
SGLang also defaults to FlashInfer on CUDA, with a PyTorch fallback that sorts
only the largest top-k prefix. Both implement min-p, penalties, custom processors and
seeded Gumbel draws; SGLang documents the stage order once and reuses it for
verify. Typical sampling is absent from both pins.

## 11. Configuration / Compatibility

- vLLM: `temperature`, `top_k` (0 or -1 = whole vocabulary; greedy is
  temperature 0), `top_p`, `min_p`, `seed`, `repetition_penalty`,
  `frequency_penalty`, `presence_penalty`, `logit_bias`, `bad_words`,
  `logprobs`, `structured_outputs`. `vllm/sampling_params.py:271-380`. Mask
  capture is an engine flag, `--return-sampling-mask`
  (`vllm/config/model.py:306`, `vllm/engine/arg_utils.py:1006-1008`).
- SGLang: `temperature`, `top_k` (-1 = all), `top_p`, `min_p`,
  `frequency_penalty`, `presence_penalty`, `repetition_penalty`,
  `min_new_tokens`, `n`, `beam_width`, `sampling_seed`, `logit_bias`,
  `custom_params`. `python/sglang/srt/sampling/sampling_params.py:158-300`
- Fused samplers impose constraints: vLLM's FlashInfer path needs no greedy
  rows, no explicit seeds and no processed-logprob output; SGLang forces
  PyTorch for seeded rows. Penalty history updates exactly once per committed
  token; rejected drafts must not enter it.

## 12. Failure Modes / Diagnostics

- **Same request, different token across runs** -> batch-order RNG or a seeded
  row on a batch-dependent sampler; **masked token sampled** -> a processor ran
  before the grammar/bias stage or a fused sampler ignored a mask.
- **TPOT tail at small batch** -> small kernels plus a sort; check stage skips,
  `max_top_k` and fused eligibility.
- **Logprobs disagree with the token** -> raw logits were used for logprobs
  while the sampler used processed logits.
- **Penalty applied twice or never** -> history updated on rejected drafts or
  not on accepted tokens.

## 13. Performance Evidence

No measured numbers were produced for this page; commit-message claims are
`提交口径`. Sampler latency depends on vocab, batch, dtype, stage mix and fused
eligibility, so any value is `待验证` until measured.

## 14. Related Mechanisms

- `uses` -> `mechanism.speculative-decoding.verify` (shares post-processing),
  and `mechanism.sampling-structured-output.structured` (grammar stage).
- `requires` -> `mechanism.kernel-gpu.runtime-kernels`.
- `measured_by` -> `mechanism.observability.gpu-kernel` and
  `mechanism.observability.end-to-end`; `alternative_to` ->
  `mechanism.speculative-decoding.draft`.

## 15. Sources

- vLLM: `vllm/v1/worker/gpu/sample/` (`sampler.py`, `states.py`, `gumbel.py`,
  `min_p.py`, `penalties.py`, `thinking_budget.py`, `logits_processor/`),
  `vllm/v1/sample/ops/topk_topp_sampler.py`, `topk_topp_triton.py`,
  `vllm/sampling_params.py`.
- SGLang: `python/sglang/srt/sampling/` (`sampling_params.py`,
  `sampling_batch_info.py`, `sampling_pipeline.py`, `penalties.py`,
  `custom_logit_processor.py`, `sampling_mask.py`),
  `python/sglang/srt/layers/sampler.py`, `spec_sampling_mask.py`.
