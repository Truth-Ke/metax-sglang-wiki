---
id: mechanism.speculative-decoding.verify
type: mechanism
domain: speculative-decoding
family: verification
title: Verification and Acceptance
aliases: [Speculative Verification, Rejection Sampling, Tree Verification, Block Verification, Acceptance Length]
frameworks: [vllm, sglang]
phases: [decode]
bottlenecks: [compute, hbm-bandwidth, synchronization]
scope: [engine, gpu, rank-group]
model_patterns: [dense, moe, mla, sparse, hybrid]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Drafting helps only if the target can check many candidates in one forward and commit the longest prefix the target would have produced anyway.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Verification and Acceptance

## 1. Problem

Drafting helps only if the target can check many candidates in one forward and
commit the longest prefix the target would have produced anyway. Comparing
strings is wrong for sampled decoding, and one-forward-per-candidate removes the
gain. Symptoms: outputs that drift from non-speculative serving (lossy
acceptance), or acceptance length stuck near one (a rule stricter than the
drafter's distribution).

## 2. First Principles

For a draft token `x ~ q`, exact speculative sampling accepts with probability
`min(1, p(x)/q(x))` and, on rejection, samples from normalized `max(p-q, 0)`.
That is the only rule that leaves the target distribution unchanged. For greedy
decoding it reduces to `x == argmax p`, plus a bonus token from the target row.
For a tree, acceptance is conditional per node: the last accepted node's target
row scores its children, and sibling subtrees are rejected together once one
sibling fails.

Block verification (Sun et al.) tests a whole prefix with a joint ratio and a
residual-mass correction, trading a more complex kernel for fewer serial
dependencies. "Typical acceptance" replaces the exact ratio with fixed
thresholds; it is faster but not distribution-exact. Cost: one verify forward
over `bs*(K+1)` rows, roughly one target decode forward plus extra attention/KV.

## 3. Mechanism

The invariant: committed tokens must be a sample from the target distribution
(or a documented approximation). The rule compares proposal and target, accepts
the longest valid prefix/path, produces one token from the residual or bonus
row, then rolls KV and request state back to the accepted prefix. The drafter
only proposes; the verifier owns correctness.

## 4. Algorithm / Dataflow

```
chain (vLLM V2, SGLang chain kernels):
  for i in 0..K-1:
    greedy: accept iff draft_i == argmax(target_logits_i)
    exact:  accept iff log p_i(draft_i) > log u_i + log q_i(draft_i)
    block:  accept prefix iff u_i <= h_i(prefix ratio, residual mass)
  stop at first reject; sample bonus/residual from the next row
tree (SGLang EAGLE/NGRAM):
  descend from the root, testing children of the last accepted node
  reject siblings of a failed node; sample bonus from the accepted leaf
```

Synchronization: verify is one collective batch, and acceptance must be
identical on every TP rank or the next collective sees different sequence
lengths. SGLang broadcasts greedy acceptance on ROCm and syncs token ids; vLLM
gathers/broadcasts sampler output across TP/PP.

## 5. Data Structures / Tensor Layout

- `draft_sampled`/`draft_token` — `[reqs, K]` or `[bs, width]`, `-1` rejected.
- Target logits — `[reqs*(K+1), V]`, or chunked to a byte cap.
- `draft_probs`/cached draft logits — `[bs, K, V]`, pre-temperature.
- Tree topology — `retrieve_index`, `retrieve_next_token`,
  `retrieve_next_sibling`, `retrieve_cum_len`, `[bs, width]`.
- Acceptance — `accept_index [bs, width]` (tree) or `accept_lens [bs]`;
  `num_sampled`, `num_rejected`; `accept_tokens [bs, width]`.
- Coins — `[bs, K]` plus one final-sampling coin per request.
- Block-verification scratch — per-prefix residual mass and joint ratio.

## 6. Cost Model

- **Compute:** one target forward over `bs*(K+1)` rows. Greedy needs an argmax;
  exact rejection needs `p(x)`, `q(x)` and a residual scan over `V` on reject;
  block verification scans the prefix residual mass but removes the serial walk.
- **Memory:** target logits dominate; vLLM caps a verify chunk at 1 GiB FP32.
- **Communication:** target TP collectives per verify; acceptance must be
  rank-uniform.
- **Helps:** `E[L] > 1 + draft_cost/target_cost` and verify stays near one step.
- **Does not:** exact residual scans over 100k+ vocab at large batch, tree
  widths that make attention quadratic, or thresholds that reject immediately.

## 7. When It Helps / When It Does Not

- Greedy: cheapest verification; accept length = draft/target argmax agreement.
- Sampled: exact rejection is required for distributional parity; block
  verification and typical acceptance are approximations.
- Structured output: SGLang masks the draft tree with the grammar; vLLM
  preserves draft slots and lets rejection sampling handle grammar violations.
- Long context: each verify row reads KV; tree width multiplies KV reads.
- TP > 1: rank-divergent acceptance is a correctness and hang risk.
- Spec + grammar: the FSM advances over accepted tokens only.

## 8. vLLM Implementation

- The V2 rejection sampler runs whenever a batch carries draft tokens. [c77181e](https://github.com/vllm-project/vllm/commit/c77181e534597f7347fc03b7d26600fb3cea9981)
  `vllm/v1/worker/gpu/model_runner.py:1785-1800`
- It gathers each logits row's draft token/position; draft rows from an
  unfinished prefill are rewritten to `-1` so the kernel rejects them.
  `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:120-149`
- Penalties, temperature, min-p and top-k/top-p are applied to target logits
  before rejection, so acceptance compares post-processed distributions.
  `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:263-315`
- `rejection_sample_method` selects `standard` (the default, distribution-exact
  rejection), `synthetic` (a benchmark fixture that fixes the acceptance
  length), `block`, or `fly` (intentionally lossy).
  [0f49f3a](https://github.com/vllm-project/vllm/commit/0f49f3a77245f0f97f0c85f247ab93639981479a)
  `vllm/config/speculative.py:605-625`;
  `docs/features/speculative_decoding/fly.md:3-6,35-37`
- Exact standard verification accepts iff `target_logprob > log(u) +
  draft_logprob`; greedy accepts iff draft equals target argmax and stores the
  target argmax for the rejection path. [c77181e](https://github.com/vllm-project/vllm/commit/c77181e534597f7347fc03b7d26600fb3cea9981)
  `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:589-760`
- Block verification follows Sun et al. (2024): prefix joint ratio and residual
  mass `h`, accept the longest prefix with `u <= h`. [db808b3](https://github.com/vllm-project/vllm/commit/db808b39614384a0349378268a46a1a0feabcec3)
  `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:644-686`
- Synthetic acceptance replaces the ratio with configured per-position
  conditional rates; `synthetic_acceptance_length` expands to the
  minimum-variance schedule. `vllm/config/speculative.py:605-650`
- FLy defers a high-entropy rejection when the next `W` drafts would be accepted
  natively; a pending window is confirmed only by native acceptance.
  [0f49f3a](https://github.com/vllm-project/vllm/commit/0f49f3a77245f0f97f0c85f247ab93639981479a)
  `vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:707-760`
- Requests are chunked to keep FP32 logits under 1 GiB; the resample kernel
  skips vocab blocks with no surviving target token.
  `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py:27-60`
- The scheduler derives accepted/rejected counts, rolls `num_computed_tokens`
  back by `num_rejected`, and records per-position stats.
  `vllm/v1/core/sched/scheduler.py:2511-2540`

## 9. SGLang Implementation

- EAGLE tree verify dispatches greedy acceptance to `verify_tree_greedy_func`
  and sampled acceptance to a chain or target-only tree kernel.
  `python/sglang/srt/speculative/eagle_utils.py:855-1140`
- The target-only tree kernel uses typical acceptance: accept when
  `coin < target_prob_acc/threshold_acc` or `target_prob >= threshold_single`;
  rejected children contribute their probability to the residual.
  `python/sglang/kernels/ops/speculative/target_only_sampling.py:90-150`
- The chain kernel is exact: accept when `coin*q < p`, then sample the final
  token from `relu(q-p)` scaled by the accepted prefix mass. [f42ec35](https://github.com/sgl-project/sglang/commit/f42ec350b431d0305d34d6c70ea45fdfcd29dcad)
  `python/sglang/kernels/ops/speculative/reject_sampling.py:17-240`
- Block verification implements Algorithm 2 of Sun et al. inside the same
  kernel: prefix joint ratio and residual mass before a descending accept pass.
  [57826a6](https://github.com/sgl-project/sglang/commit/57826a62ea082624c414e8adcef61bfb578dddc7)
  `python/sglang/kernels/ops/speculative/reject_sampling.py:60-150`
- Coins are deterministic (`murmur_hash32(seed, seq_len, column)`, separated
  from draft draws) or `torch.rand`; the seeded float32 coin is clamped below
  1.0 so the CDF cannot walk past the last bucket. [b954e9c](https://github.com/sgl-project/sglang/commit/b954e9cf3dad048d8c198d622320c3a44f3ef2a9)
  `python/sglang/srt/speculative/eagle_utils.py:577-641`
- Results normalize to `TreeAccept` (flat predictions + `accept_index`) or
  `BlockAccept` (correct drafts, bonus, new seq len); both expose
  `accept_tokens`, `accept_rows`, `compute_logprobs`.
  `python/sglang/srt/sampling/verify_accept.py:17-155`
- DFlash-family verify accepts a block and can verify top-k sampled batches on
  the all-gathered top-k support (opt-in). [6a7eb7f](https://github.com/sgl-project/sglang/commit/6a7eb7f2b66b1c2f2b0082826de2f3020176acbd)
  `python/sglang/srt/speculative/dflash_worker_v2.py:1-40`,
  `python/sglang/srt/speculative/spec_sampling_mask.py:24-45`
- Rejection sampling needs a target-vocabulary proposal; a reduced draft
  vocabulary must be mapped before verification. [6565c03](https://github.com/sgl-project/sglang/commit/6565c03ff9823003c458762ccc70aee448bdbd5b)
  `python/sglang/srt/speculative/eagle_utils.py:1093-1108`
- Ragged verify carries per-request verify lengths (`static`, `cap-accept`,
  `compact`) so a trimmed verify replays a smaller graph tier.
  `python/sglang/srt/speculative/ragged_verify.py:11-60`
- Greedy verify over a vocab-sharded LM head exchanges only the winning key;
  enabled only with no rejection sampling and both thresholds at 1.0.
  `python/sglang/srt/speculative/sharded_verify.py:30-48`

## 10. Comparison

vLLM verifies a linear chain: the kernel walks draft positions in order and has
no tree topology, so tree verification is absent at this pin. SGLang verifies a
top-k tree for EAGLE/NGRAM and a block for DFlash/DSpark/DFly, with separate
greedy, exact and typical-acceptance kernels. vLLM defaults to exact `standard`
rejection; `block` is exact block verification (Sun et al.), while
`synthetic` only pins a benchmark's acceptance length
(`docs/features/speculative_decoding/fly.md:35-37`) and `fly` is intentionally
lossy (`docs/features/speculative_decoding/fly.md:3-6`). SGLang's target-only
tree kernel is typical acceptance by construction, while its chain kernel is
exact. Both must make acceptance rank-uniform. vLLM preserves draft slots and
lets rejection sampling handle grammar violations
(`vllm/v1/core/sched/scheduler.py:3182`); SGLang builds a grammar mask over the
draft tree.

## 11. Configuration / Compatibility

- vLLM: `rejection_sample_method`, `draft_sample_method` (`greedy` or
  `probabilistic`; the latter allocates the draft-logits cache),
  `synthetic_acceptance_rates/length`, `fly_window_size`,
  `fly_entropy_threshold`, `fly_entropy_top_k`.
  `vllm/config/speculative.py:605-710`
- SGLang: `speculative_use_rejection_sampling`,
  `speculative_accept_threshold_single`, `speculative_accept_threshold_acc`,
  `SGLANG_RAGGED_VERIFY_MODE`, and the sampling seed for deterministic coins.
- Exact rejection needs the draft distribution `q`; greedy drafts use one-hot
  `q`, probabilistic drafts must cache pre-temperature logits.
- Typical, synthetic and FLy acceptance change the output distribution; do not
  claim bitwise parity with non-speculative serving under them.

## 12. Failure Modes / Diagnostics

- **Acceptance ~1 with a good drafter** -> draft/target post-processing
  mismatch or vocab mapping; compare the draft against the same row's argmax.
- **Outputs differ from non-speculative** -> a lossy mode or grammar/draft
  interaction; disable the mode and re-test.
- **Rank hang after verify** -> acceptance counts diverged across TP; check the
  sync/broadcast path and draft determinism.
- **Verify much slower than expected** -> logits chunking, tree width, or a
  residual scan over a huge vocabulary; check chunk count and block skip.
- **Grammar rejects committed tokens** -> the FSM advanced over rejected drafts
  or the mask predates the previous commit; check the barrier/trim path.

## 13. Performance Evidence

No measured numbers were produced for this page. The 1 GiB chunk cap is a
memory bound, not throughput. Any speedup or acceptance-length number for a
given model/GPU/dtype/context is `待验证`; commit-message claims are `提交口径`.

## 14. Related Mechanisms

- `requires` -> `mechanism.speculative-decoding.draft`.
- `uses` -> `mechanism.sampling-structured-output.sampling` for post-processing
  before acceptance, and `mechanism.kv-cache-state.paged-kv` for rollback.
- `conflicts_with` -> lossy acceptance modes when exact parity is required.
- `measured_by` -> `mechanism.observability.end-to-end`.

## 15. Sources

- vLLM: `vllm/v1/worker/gpu/spec_decode/rejection_sampler.py`,
  `rejection_sampler_utils.py`, `draft_logits.py`,
  `vllm/v1/core/sched/scheduler.py`, `vllm/config/speculative.py`.
- SGLang: `python/sglang/srt/speculative/eagle_utils.py`,
  `python/sglang/srt/sampling/verify_accept.py`,
  `python/sglang/kernels/ops/speculative/reject_sampling.py`,
  `target_only_sampling.py`, `ragged_verify.py`, `sharded_verify.py`.
- Papers: Leviathan et al. (2023); Chen et al. (2023); Sun et al., Block
  Verification (2024); FLy (2025).
