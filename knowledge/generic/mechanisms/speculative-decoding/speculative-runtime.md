---
id: mechanism.speculative-decoding.runtime
type: mechanism
domain: speculative-decoding
family: spec-runtime
title: Speculative Runtime Integration
aliases: [Speculative State, Draft KV, Speculative Scheduling, Speculative CUDA Graph, Draft Placement]
frameworks: [vllm, sglang]
phases: [prefill, decode, cross-phase]
bottlenecks: [hbm-capacity, synchronization, kernel-launch, network]
scope: [engine, gpu, rank-group, replica]
model_patterns: [dense, moe, mla, sparse, hybrid, multimodal]
priority: P0
verified_at: '2026-12-02'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: Speculation adds a draft stage, extra KV slots, a second model and variable-length verify batches to the scheduler and model runner.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Speculative Runtime Integration

## 1. Problem

Speculation adds a draft stage, extra KV slots, a second model and
variable-length verify batches to the scheduler and model runner. Symptoms: OOM
after enabling it although the draft is small, a KV cache admitting far fewer
requests than predicted, a hang when ranks accept different numbers of drafts,
or a draft stage that never uses CUDA graphs because its shape changes.

## 2. First Principles

Every in-flight request needs KV for committed tokens plus the lookahead the
drafter writes ahead of the target's query range; without reservation the
drafter writes OOB or the block table is short. Reserving `L = K + lookahead`
per request cuts max concurrency because KV capacity binds. Rejected drafts
leave entries that must be reclaimed; accepted tokens commit once:

```
committed_len' = committed_len + num_accepted
allocated_slots = committed_len' + K + lookahead
rejected_slots  = num_rejected  (freed or reused next step)
```

Acceptance sets the next step's sequence lengths, so every TP/PP rank must agree
or the next collective deadlocks. Draft is a small fixed-width forward; verify
is a variable-width batch; the runtime gives each a stable shape without a host
sync.

## 3. Mechanism

Treat speculation as two stages with their own resources. The scheduler reserves
lookahead KV and carries draft tokens across steps; the model runner runs draft,
target verify and draft KV catch-up; acceptance publishes the committed length
and rolls back rejected slots. Placement (draft TP/EP/PP/DCP), per-stage CUDA
graphs, KV tiering and P/D handoff are variations on giving the draft stage its
own resources while preserving the target's scheduling contract.

## 4. Algorithm / Dataflow

```
scheduler: allocate committed + K + lookahead; attach draft tokens
runner: draft -> verify -> accept -> rollback -> draft_extend
  draft:  draft tokens + draft KV at lookahead slots
  verify: target forward over anchor + drafts
  accept: num_sampled/num_rejected; commit accepted prefix
  rollback: free/overwrite rejected slots; decrement computed tokens
  draft_extend: catch draft KV up to the new committed prefix
next step: draft reads the updated prefix, reusing freed slots
```

Draft and verify are separate device stages, often separate CUDA graphs;
acceptance is device-side but its counts cross to the scheduler; draft-extend's
shape depends on the accepted length.

## 5. Data Structures / Tensor Layout

- `scheduled_spec_decode_tokens` — `request_id -> list[int]`; `-1` pads a draft.
- `num_lookahead_tokens` / `num_prefill_lookahead_tokens` — margins for the
  scheduler and KV manager; vLLM derives both from the speculator config so
  scheduler and warmup cannot drift.
- Draft KV — separate pool/block table (or fused/sidecar region) and slot
  mappings; DFlash/DSpark may keep only a sliding tail.
- `out_cache_loc` — KV write slots; SGLang slices it `[batch, topk, num_steps]`.
- `FutureMap` — SGLang's pool-indexed relay for cross-iteration values.
- Draft state — recurrent/frozen-KV state saved with the request.
- CUDA graphs — one per draft shape and per verify shape.

## 6. Cost Model

- **Memory:** draft weights + draft KV + lookahead + per-depth graphs; lookahead
  reduces concurrency even when the draft is tiny.
- **Synchronization:** every host read of an acceptance count is a bubble; relay
  buffers and device-side counts keep the loop async.
- **Kernel launch:** draft steps are small; without graphs, launch/Python
  overhead can exceed draft compute at low batch.
- **Communication:** draft TP collectives per draft token; PP relays drafts;
  P/D transfers draft context KV.
- **Helps:** large target, decode-heavy traffic, asynchronous draft/verify.
- **Does not:** KV-capacity-bound serving or a launch-dominated draft.

## 7. When It Helps / When It Does Not

- Low batch, long output: graphs and async relay give the full benefit.
- High concurrency, KV-bound: lookahead can cost more than accepted tokens gain.
- MoE draft with EP: draft all-to-all is a second communication pattern; EPLB
  for the draft is required.
- PP: the draft lives on one stage; other stages need relayed state and
  per-stage graphs that agree on shape.
- P/D: a prefill instance can store only draft context KV and let decode draft.
- Hybrid/recurrent: draft state must roll back, not just token KV.

## 8. vLLM Implementation

- The scheduler derives `num_spec_tokens` and `num_lookahead_tokens` from the
  speculator config, marks whether drafts can be skipped, and reserves KV for
  `1 + K + lookahead` tokens per request. [d608dfa](https://github.com/vllm-project/vllm/commit/d608dfabfdba7e1496e5fef7c66d27c131f59432)
  `vllm/config/vllm.py:708-731`, `vllm/v1/core/sched/scheduler.py:345-405`
- The KV manager takes `num_lookahead_tokens` into `allocate_slots` with layout
  `computed | new | lookahead`; the model runner samples, postprocesses, then
  proposes the next drafts and broadcasts them to non-last PP ranks.
  `vllm/v1/core/kv_cache_manager.py:434-525`,
  `vllm/v1/worker/gpu/model_runner.py:2320-2345,2423-2475`
- Rejected tokens roll `num_computed_tokens` back by `num_rejected` and release
  output placeholders; per-position stats are recorded.
  `vllm/v1/core/sched/scheduler.py:2500-2536`
- Draft models run as a single pipeline stage (`single_pp_stage()`), with tokens
  and hidden states relayed by `PPHandler`. [663dacc](https://github.com/vllm-project/vllm/commit/663daccfb9e1f39f9f9f93034bf87bc709d91c06)
  `vllm/v1/worker/gpu/model_runner.py:635,2468-2476`
- Draft EPLB reuses the target's load balancer when the drafter is MoE; draft
  DCP is configured separately and rewrites the draft parallel config's DCP size.
  [d64414d](https://github.com/vllm-project/vllm/commit/d64414d044a898c6db646dcecd122213accd1732)
  `vllm/config/speculative.py:487-493,1737-1870`,
  `vllm/v1/worker/gpu/spec_decode/speculator.py:165-184`
- `prefill_context_kv_only` makes a DFlash-family drafter on a P/D prefill
  instance store only context KV, with no drafts or lookahead; adaptive/dynamic
  speculation is disabled there. [165156b](https://github.com/vllm-project/vllm/commit/165156b59ba013a6353b70237e11366900cb99d3)
  `vllm/config/speculative.py:638-648`,
  `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:56-62`
- The draft has its own CUDA-graph manager; AR speculators capture draft decodes
  and specialize metadata for dynamic tokens. Mamba/hybrid targets use a
  spec-decode Mamba context so recurrent state commits with accepted tokens.
  `vllm/v1/worker/gpu/spec_decode/autoregressive/speculator.py:24-165`,
  `vllm/v1/worker/mamba_utils.py:734`
- Metrics aggregate per-position draft/accepted stats and log acceptance
  rate/length plus draft/accepted throughput. `vllm/v1/spec_decode/metrics.py:17-110`

## 9. SGLang Implementation

- `BaseSpecWorker` owns the target and draft workers; `EagleDraftWorkerBase`
  exposes `draft()`, `draft_extend()`, graph memory/time and preload metrics.
  `python/sglang/srt/speculative/base_spec_worker.py:136-230`
- `EAGLEWorkerV2.forward_batch_generation` runs draft, verify and draft-extend
  in one call, publishes accepted lengths before draft-extend, and keeps
  `num_steps == 0` as a drafting-off state that still refreshes draft KV.
  `python/sglang/srt/speculative/eagle_worker_v2.py:1732-1810`
- Draft KV locations are assigned per step; EAGLE views the buffer as
  `[batch, topk, num_steps]`, and verify assigns extend locations for the whole
  tree before the target forward.
  `python/sglang/srt/speculative/eagle_utils.py:81-135,503-530`
- Spec-overlap runs the plan stream ahead of the target forward and relays
  accepted tokens/seq-lens through `FutureMap`, avoiding a host round trip.
  [20a6c0a](https://github.com/sgl-project/sglang/commit/20a6c0a63d643825e4be5c809fa685490a25ec0d)
  `python/sglang/srt/managers/overlap_utils.py:309-340`
- EAGLE draft post-process runs inside the draft CUDA graph; draft parallel
  placement comes from the model declaration and EAGLE3/DFlash/non-MoE DSpark
  collapse to one draft TP group. [5622265](https://github.com/sgl-project/sglang/commit/56222658ecf7828f0cbacebbfbe1764142270858)
  `python/sglang/srt/speculative/eagle_draft_cuda_graph_runner.py`,
  `python/sglang/srt/speculative/draft_parallel.py:52-76`
- DSPARK and DFLASH run under decode context parallelism and respect the
  target's DCP layout; under PP the draft lives on the last stage and other
  stages receive a `PPSpecRelayInput` with tokens and tree topology.
  [709b8b3](https://github.com/sgl-project/sglang/commit/709b8b3c79467c67bff11397b62ebe251a62559e)
  `python/sglang/srt/speculative/draft_worker_common.py:1-40`,
  `python/sglang/srt/speculative/pp_spec_relay.py:10-70`
- HiCache plans draft KV backup (fused target pages, packed MTP pools, or
  sidecar); decoupled speculative IO lets the drafter run separately, with the
  verifier sending `DraftSync` and the drafter streaming tails back.
  `python/sglang/srt/speculative/base_spec_worker.py:37-60,343-420`,
  `python/sglang/srt/speculative/decoupled_spec_io.py:1-45`
- Draft checkpoint helpers keep virtual destination indices consistent; per
  request acceptance metrics come from scheduler counters.
  `python/sglang/srt/speculative/draft_checkpoint.py:1-22`,
  `python/sglang/srt/speculative/spec_decoding_metrics.py:24-65`

## 10. Comparison

vLLM derives lookahead from the speculator config and threads it through the
scheduler, KV manager and warmup; PP drafts relay as one stage and request state
holds draft tokens. SGLang separates a draft worker from the target worker, keeps
draft/verify/draft-extend explicit, relays through a pool-indexed `FutureMap`,
and its PP relay carries tree topology. Both require rank-uniform acceptance and
graph-captured draft stages. vLLM's P/D prefill can be context-KV-only; SGLang
has HiCache draft plans and decoupled speculative IO.

## 11. Configuration / Compatibility

- vLLM: `num_speculative_tokens`, `draft_tensor_parallel_size`,
  `draft_decode_context_parallel_size`, `draft_enable_eplb`,
  `prefill_context_kv_only`, and `enforce_eager`.
  `vllm/config/speculative.py:441-648`
- SGLang: `--speculative-num-steps`, `--speculative-eagle-topk`,
  `--speculative-num-draft-tokens`, `--enable-multi-layer-eagle`,
  `--speculative-adaptive`, `--enable-hierarchical-cache`.
  `python/sglang/srt/arg_groups/fields/spec.py:59-77,273-277`
- KV capacity must include the lookahead margin; a config that fits without
  speculation can fail KV admission with it. CUDA graphs must cover each
  draft/verify shape; dynamic depth/ragged verify need specialized graphs.
- PP requires relaying draft state and agreeing on accepted length.

## 12. Failure Modes / Diagnostics

- **OOM/KV admission collapse** -> lookahead and draft KV were not in the
  capacity plan; check margins and graph memory.
- **OOB KV write/block assert** -> scheduler reserved fewer slots than the
  drafter writes; compare `allocate_slots` margin with declared lookahead.
- **Hang after verify** -> accepted lengths differ across ranks; check the
  broadcast/sync path and draft determinism.
- **Draft not using CUDA graphs** -> dynamic shapes or unsupported backend;
  **PP throughput collapse** -> draft split across stages or relay sync.
- **P/D drafts missing context** -> prefill did not store draft context KV.

## 13. Performance Evidence

No measured numbers were produced for this page. One submit-message claim is
recorded as `提交口径`: skipping unused MTP post-attention rows for GLM 5.3 was
reported as a 4.2% end-to-end throughput improvement.
[778f0fe](https://github.com/vllm-project/vllm/commit/778f0fe600242a17229611011d51cf7c7ca63661)
This is not a wiki measurement; values remain `待验证`.

## 14. Related Mechanisms

- `requires` -> `mechanism.kv-cache-state.paged-kv`,
  `mechanism.kv-cache-state.lifecycle`; `requires` ->
  `mechanism.graph-compile.cuda-graph`.
- `uses` -> `mechanism.parallelism.tp`, `mechanism.parallelism.pp`,
  `mechanism.disaggregation.pd`; `extends` ->
  `mechanism.scheduling.continuous-batching`.
- `measured_by` -> `mechanism.observability.end-to-end`.
## 15. Sources

- vLLM: `vllm/config/vllm.py`, `vllm/config/speculative.py`,
  `vllm/v1/core/sched/scheduler.py`, `vllm/v1/core/kv_cache_manager.py`,
  `vllm/v1/worker/gpu/model_runner.py`, `pp_utils.py`, `eplb_utils.py`,
  `vllm/v1/worker/gpu/spec_decode/`, `vllm/v1/spec_decode/metrics.py`.
- SGLang: `python/sglang/srt/speculative/base_spec_worker.py`,
  `eagle_worker_v2.py`, `eagle_utils.py`, `draft_parallel.py`,
  `pp_spec_relay.py`, `decoupled_spec_io.py`, `spec_decoding_metrics.py`,
  `python/sglang/srt/managers/overlap_utils.py`.
