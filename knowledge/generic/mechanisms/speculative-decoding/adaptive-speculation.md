---
id: mechanism.speculative-decoding.adaptive
type: mechanism
domain: speculative-decoding
family: adaptive-speculation
title: Adaptive Speculation
aliases: [Dynamic Speculative Decoding, Adaptive Draft Length, Adaptive Verification, Confidence Scheduling]
frameworks: [vllm, sglang]
phases: [decode, cross-phase]
bottlenecks: [compute, queueing]
scope: [engine, gpu, rank-group]
model_patterns: [dense, moe, mla, hybrid]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A fixed depth is wrong for most traces: low batch + high acceptance wants more drafts; high batch is target-compute-bound and extra verify rows cost throughput; novel text rejects after the first.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Adaptive Speculation

## 1. Problem

A fixed depth is wrong for most traces: low batch + high acceptance wants more
drafts; high batch is target-compute-bound and extra verify rows cost
throughput; novel text rejects after the first. The symptom is a config that
helps one benchmark and regresses a mixed workload, or TPOT rising with
concurrency although acceptance is unchanged.

## 2. First Principles

Choose the depth maximizing committed tokens per unit time:

```
K* = argmax_K  (1 + E[A(K)]) / (T_batch + K*c_draft + V(K))
```

`E[A(K)]` saturates because per-position acceptance decays; `V(K)` grows with
batch. The optimum moves with batch, content and draft/target cost. Adaptation
uses observations verification already produces: accepted length per request and
position. Two knobs exist: draft length (changes proposals and graph shape) and
verify budget (keeps proposals, decides how many the target checks; useful for
block drafters with per-slot confidence).

## 3. Mechanism

Spend speculative compute only where expected accepted tokens exceed marginal
cost. Observe outcomes, estimate the next slot's value, select a runtime
configuration from a small discrete set. Because the decision changes shapes and
CUDA graphs, implementations pre-build every candidate state and switch
atomically; because estimates are noisy, they smooth with an EMA or fitted model
and apply hysteresis.

## 4. Algorithm / Dataflow

```
after each verify:
  observe num_correct_drafts per request/position
  update estimator (EMA of accept length, or logistic acceptance model)
  periodically:
    target = f(estimate, batch size); if changed and hysteresis allows:
      switch runtime state (backends, CUDA graphs, buffers)
next step: draft with the selected depth, or verify only the selected budget
```

Confidence-scheduled verification is per step: the drafter emits per-slot
confidence, the engine computes survival `prod(conf[0..i])`, ranks all slots and
admits the best `budget` under a latency/cost model. The budget is broadcast so
all TP ranks execute the same shape.

## 5. Data Structures / Tensor Layout

- Candidate depth set — sorted ints; the union across batch-size slots sizes
  runtime buffers.
- Acceptance estimate — EMA of accepted drafts, or per-position intercepts plus
  a shared slope.
- Confidence — `[num_reqs, num_steps]` float32 from a trained head or online
  estimator over draft logits.
- Survival — `[num_reqs*num_steps]` float32 (or bitcast int32), cumulative
  product of per-position confidence.
- Cost tables — draft/verify latency per batch/token size, indexed by graph size.
- Runtime state — attention backends and CUDA-graph runners per candidate depth.

## 6. Cost Model

- **Compute:** the estimator is O(reqs*steps) per step and fits on device;
  switching is rare.
- **Memory:** every candidate depth needs its own graphs and buffers; this
  dominates the cost, so candidate sets are pruned per batch-size slot.
- **Communication:** depth/budget must be identical on all TP ranks; a per-rank
  argmax selects different shapes and desynchronizes collectives.
- **Helps:** heterogeneous traffic, acceptance changing over time, or a large
  batch range no single `K` covers.
- **Does not:** a steady workload with a stable best `K`.

## 7. When It Helps / When It Does Not

- Low batch + high acceptance: raise depth; high batch: lower depth or budget.
- Long context/KV-bound: adapt downward when capacity, not compute, binds.
- Block drafters with per-slot confidence: per-request budget beats one depth.
- MoE data parallel: vLLM disables dynamic depth because DP ranks can pick
  different K and deadlock on DP collectives; non-MoE DP ranks may pick
  independently (`vllm/config/vllm.py:1224-1240`).
- Hybrid/recurrent targets: check that depth switches rebuild state buffers.

## 8. vLLM Implementation

- Dynamic speculative decoding is a batch-size schedule:
  `num_speculative_tokens_per_batch_size` is a list of inclusive
  `(start, end, K)` entries, validated, sorted, gap-filled and expanded into a
  dense `batch_size -> K` lookup. [4ef4492](https://github.com/vllm-project/vllm/commit/4ef4492e9b7a5a7ba295da783d456d45db5eb9d6)
  `vllm/config/speculative.py:565-572`,
  `vllm/v1/spec_decode/dynamic/utils.py:7-143`
- The batch-size schedule is validated with EAGLE, EAGLE-3 and DFlash; other
  methods may or may not work out of the box
  (`docs/features/speculative_decoding/dynamic_speculative_decoding.md:72-75`).
- The scheduler builds the lookup at startup and selects `num_spec_tokens` per
  step; the model runner truncates drafted tokens to that count.
  `vllm/v1/core/sched/scheduler.py:370-380,1789-1795`,
  `vllm/v1/worker/gpu/model_runner.py:2437-2455`
- Dynamic speculative decoding is also disabled with adaptive verification on a
  context-KV-only prefill instance, which schedules no drafts to verify.
  [e3dc02e](https://github.com/vllm-project/vllm/commit/e3dc02e56ca6fe836e77d469d34ea2498d1b8f67)
  `vllm/config/speculative.py:1544-1556`
- Adaptive verification is opt-in (`enable_adaptive_verification`). The config
  docstring still scopes it to DSpark, but the estimator path is built by
  `DraftModelSpeculator`, and XPress added support; DFly rejects it.
  [44e70e0](https://github.com/vllm-project/vllm/commit/44e70e086ad6ae6a0726d3d830c9c8eee5db884b)
  `vllm/v1/worker/gpu/spec_decode/speculator.py:253-257,332-344`,
  `vllm/v1/worker/gpu/spec_decode/dfly/config.py:57-60`
- The estimator predicts position `k`'s conditional acceptance as
  `sigmoid(slope*logit(q_max_k) + intercept_k)`, fitted online; the feature
  reads only `q_k`, so trimming on it stays lossless.
  [44e70e0](https://github.com/vllm-project/vllm/commit/44e70e086ad6ae6a0726d3d830c9c8eee5db884b)
  `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py:8-20,245-343,345-547`
- The refit uses damped Newton steps; non-finite steps and cancellation cases
  are rejected, and the fit is warmed to avoid Triton recompiles.
  `vllm/v1/worker/gpu/spec_decode/acceptance_estimator.py:89-160`
- For DSpark, a trained confidence head takes precedence; without a head the
  estimator supplies confidences.
  `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:85,168-173,275-285`
- `AdaptiveVerificationManager` profiles draft/verify cost curves at startup,
  computes survival from stale confidences, ranks all slots, binary-searches the
  largest threshold admitting the budget, and compacts the verify batch.
  [7f7a32c](https://github.com/vllm-project/vllm/commit/7f7a32cfec0f1bc5b73c37200b86631523a1ea8f)
  `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:59-160,227-296,407-477`
- The budget is broadcast from rank 0 so TP ranks keep one execution shape;
  variable verify lengths use a separate CUDA-graph mode.
  [80ac42b](https://github.com/vllm-project/vllm/commit/80ac42b811ffea9dd8f2d2b1ea67beab5e20f7cf)
  `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py:37-45,469-477`
- Adaptive verification and `use_local_argmax_reduction` are mutually exclusive
  because the estimator needs draft logits. `vllm/config/speculative.py:1557-1568`

## 9. SGLang Implementation

- `AdaptiveStepSlot` tracks acceptance with an EMA:
  `target = clamp(round(ema_accept_len) + 1, ...)`, with separate rise/drop
  thresholds, hysteresis, warmup and update interval.
  [3600a9a](https://github.com/sgl-project/sglang/commit/3600a9ac5f3225c58e3381708c0359be7f9580a9)
  `python/sglang/srt/speculative/adaptive_spec_params.py:151-244`
- Candidate steps can differ per batch-size slot; the union sizes buffers, and
  routing pads to the next captured CUDA-graph size before selecting a slot.
  `python/sglang/srt/speculative/adaptive_spec_params.py:316-350`
- A zero-step candidate disables drafting while draft KV stays warm; a slot
  initialized at zero probes the smallest positive step after one interval.
  [e068355](https://github.com/sgl-project/sglang/commit/e068355831fe9c9433a4fb5e742906cf2cdb225f)
  `python/sglang/srt/speculative/adaptive_spec_params.py:198-216`
- `AdaptiveController` owns discrete runtime states. Each bundles the draft
  attention backend, target verify backend and draft/verify CUDA-graph runners
  for one step count; switching replaces the whole state atomically.
  `python/sglang/srt/speculative/adaptive_runtime_state.py:14-38,59-140`
- Every candidate state is built at startup; after each decode verify the worker
  calls `on_verify_complete`, and activates a state by batch size before
  drafting. `python/sglang/srt/speculative/eagle_worker_v2.py:1641-1647,1711-1724,2087-2097`
- Adaptive support is gated to built-in EAGLE/EAGLE3 with `topk == 1`, without
  attention DP, multi-layer EAGLE or two-batch overlap.
  `python/sglang/srt/speculative/adaptive_spec_params.py:51-90`
- DSpark confidence-scheduled verification uses a trained confidence head or
  the online estimator; the host planner computes a verify-token budget from a
  static confidence-to-token table and cost model.
  [e11c958](https://github.com/sgl-project/sglang/commit/e11c9583e68eac806b6a9fa1057023c72ac184c3)
  `python/sglang/srt/speculative/dspark_components/dspark_planner.py:79-180,414-460`
- `OnlineAcceptanceEstimator` uses the same logistic form (shared slope,
  per-position intercepts, feature `logit(q_max)`), with binned counts, decayed
  history, periodic refit and Newton iterations; it runs identically on every TP
  rank. [e11c958](https://github.com/sgl-project/sglang/commit/e11c9583e68eac806b6a9fa1057023c72ac184c3)
  `python/sglang/srt/speculative/online_acceptance_estimator.py:1-24,46-189`
- The estimator is enabled only when the DSpark draft has no confidence head and
  the planner needs confidences; otherwise the checkpoint head is used.
  `python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py:620-660`
- Per-request verify lengths ride `RaggedVerifyLayout` in `compact` or
  `cap-accept` mode, so a trimmed verify replays a smaller captured graph.
  `python/sglang/srt/speculative/ragged_verify.py:11-90`

## 10. Comparison

vLLM has a coarse batch-size -> depth schedule and a per-step confidence-
scheduled verification. The per-step path is the fine-grained adaptation and
removes most per-deployment `num_speculative_tokens` tuning
(`docs/features/speculative_decoding/adaptive_verification.md:3-11`); the
batch-size schedule is a separate opt-in axis (draft depth) that can coexist
with adaptive verification (verify width); only `prefill_context_kv_only`
disables both (`vllm/config/speculative.py:565,628,1540-1556`).
SGLang adapts depth online from an EMA with per-batch-size candidate sets and
full runtime-state swapping, and separately adds confidence-scheduled
verification for DSpark. Both pre-build graph/backend states per depth; SGLang
makes the swap a controller, vLLM keeps per-method config data. vLLM's
dynamic-SD gate is MoE data parallel or `prefill_context_kv_only`, while DFly
rejects adaptive verification itself (`vllm/config/vllm.py:1224-1244`,
`vllm/config/speculative.py:1540-1556`,
`vllm/v1/worker/gpu/spec_decode/dfly/config.py:57-60`).

## 11. Configuration / Compatibility

- vLLM: `num_speculative_tokens_per_batch_size` (first range starts at 1),
  `enable_adaptive_verification` (DFly rejects), `synthetic_acceptance_*`,
  `use_local_argmax_reduction` (incompatible with adaptive verification).
  `vllm/config/speculative.py:565-572,628-650,1557-1568`
- SGLang: `--speculative-adaptive`, `--speculative-adaptive-config` (JSON with
  per-batch-size `candidate_steps`, `ema_alpha`, `update_interval`,
  `warmup_batches`, `up_hysteresis`, `down_hysteresis`, `ceiling_coeff`).
  `python/sglang/srt/arg_groups/fields/spec.py:273-277`,
  `python/sglang/srt/speculative/adaptive_spec_params.py:28-49`
- Adaptive verification needs a confidence source (trained head or draft
  logits); greedy local-argmax drafting has no `q` to score.
- Every candidate depth needs captured CUDA graphs; memory scales with the
  candidate count.

## 12. Failure Modes / Diagnostics

- **Depth oscillates** -> hysteresis/warmup too small or EMA alpha too high.
- **Regression at high batch** -> candidate set lacks a low enough step, or the
  verify budget is not adapting; check selected step vs batch.
- **Hang/shape mismatch after a switch** -> TP ranks selected different states;
  confirm the decision is broadcast.
- **OOM at startup** -> too many depths/graphs; prune candidates.
- **No adaptation** -> warmup/interval not reached, or estimator disabled.

## 13. Performance Evidence

No measured numbers were produced for this page; commit-message claims are
`提交口径`. Gains depend on the acceptance distribution and batch mix, so values
are `待验证` until measured.

## 14. Related Mechanisms

- `requires` -> `mechanism.speculative-decoding.verify` and
  `mechanism.speculative-decoding.runtime`; `uses` ->
  `mechanism.scheduling.continuous-batching`; `measured_by` -> end-to-end
  metrics; `conflicts_with` -> MoE data parallelism.

## 15. Sources

- vLLM: `vllm/config/speculative.py`, `vllm/v1/spec_decode/dynamic/utils.py`,
  `vllm/v1/worker/gpu/spec_decode/adaptive_verification.py`,
  `acceptance_estimator.py`, `vllm/v1/core/sched/scheduler.py`,
  `vllm/v1/worker/gpu/model_runner.py`.
- SGLang: `python/sglang/srt/speculative/adaptive_spec_params.py`,
  `adaptive_runtime_state.py`, `online_acceptance_estimator.py`,
  `dspark_components/dspark_planner.py`, `dspark_worker_v2.py`,
  `ragged_verify.py`.
