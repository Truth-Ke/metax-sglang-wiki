---
id: mechanism.speculative-decoding.draft
type: mechanism
domain: speculative-decoding
family: draft-model
title: Draft Methods
aliases: [Draft Proposal, Draft Model, EAGLE, EAGLE-2, EAGLE2, EAGLE-3, EAGLE3, MTP, N-gram Draft, Suffix Decoding, DFlash, DSpark]
frameworks: [vllm, sglang]
phases: [decode]
bottlenecks: [hbm-bandwidth, compute, kernel-launch]
scope: [engine, gpu, rank-group]
model_patterns: [dense, moe, mla, hybrid, multimodal]
priority: P0
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: 'A target decode step emits one token but reads the whole weight matrix and the request''s KV cache: HBM-bandwidth bound at small batch, KV/attention bound at large batch.'
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Draft Methods

## 1. Problem

A target decode step emits one token but reads the whole weight matrix and the
request's KV cache: HBM-bandwidth bound at small batch, KV/attention bound at
large batch. The symptom is TPOT/ITL that does not fall when the GPU is not
compute-saturated. Draft methods spend cheap work on future tokens so one target
forward commits several tokens; the proposal method decides acceptance length
and the extra compute/memory the engine pays.

## 2. First Principles

With one target step costing `T` and a `k`-token proposal costing `D(k)`, the
ideal speedup is `(1 + E[A]) / (1 + D(k)/T)`, where `E[A]` is expected accepted
draft tokens. A method helps only while `E[A]` grows faster than normalized draft
cost. Cheaper drafts lower `D(k)` but usually lower acceptance; better drafts
raise `E[A]` but need target state or a second model; more tokens raise the
ceiling but widen verification until tree attention and extra rows dominate.
The verifier, not the drafter, preserves the target distribution; the drafter
controls only the proposal `q` and the chain/tree shape.

## 3. Mechanism

A draft method decides four things: what target state it reads (token ids,
hidden states, auxiliary model), how it turns that into candidates, the proposal
distribution it exposes to verification, and the KV/state it keeps for later
steps. Autoregressive drafters run a small model/head one token at a time;
feature-conditioned heads (EAGLE, EAGLE-3, MTP) reuse target hidden states;
block drafters (DFlash, DSpark, XPress, DSpine, DFly) emit a block in one
forward and add dependency with a light head (DFly is bundled in the target);
retrieval drafters (n-gram, suffix) copy continuations and need no draft weights.
SGLang builds a per-step top-k tree; vLLM's V2 runner proposes chains or blocks.

## 4. Algorithm / Dataflow

```
per iteration:
  1. draft: draft_tokens[num_reqs, K]
     autoregressive/EAGLE/MTP: K serial forwards
     DFlash/XPress/DSpine: one parallel block; DSpark: block + serial Markov
     n-gram/suffix: corpus lookup, no model forward
  2. verify input: chain rows, or a top-k tree (SGLang EAGLE/NGRAM)
  3. one target verify forward over anchor + drafts
  4. accept prefix/tree path; sample bonus/residual; catch draft KV up
```

The serial/parallel boundary is the cost: autoregressive and EAGLE/MTP drafting
is `K` dependent launches; block drafting is one launch plus a cheap head;
retrieval is index work. Verification is one target forward in every case.

## 5. Data Structures / Tensor Layout

- `draft_tokens` — `[max_num_reqs, K]` int64; `-1` is an unfilled slot and a
  reject sentinel.
- `topk_p`, `topk_index` — `[batch, topk]` per step, kept for tree construction
  or rejection sampling.
- `retrieve_index`, `retrieve_next_token`, `retrieve_next_sibling` —
  `[batch, width]` tree topology in SGLang; vLLM's chain verify needs none.
- Draft KV — separate pool/block table when the drafter owns KV; DFlash/DSpark
  may keep only a sliding-window tail.
- `out_cache_loc` — KV write slots; SGLang slices it `[batch, topk, num_steps]`.
- Hidden-state side channel — `[num_tokens, hidden]` plus EAGLE-3 aux layers;
  cached draft logits `[max_num_reqs, K, V]` only for probabilistic drafts.

## 6. Cost Model

- **Compute:** one target forward per iteration; `K*c_ar` for autoregressive/
  EAGLE/MTP, `c_block` for block drafters, near-zero for retrieval; extra verify
  rows reuse the weight read but add attention/MLP.
- **Memory:** draft weights, draft KV, hidden-state buffers; EAGLE/MTP share
  the target embedding and LM head.
- **Communication:** draft TP adds collectives per draft token; local-argmax
  reduction avoids all-gathering the vocabulary.
- **Helps:** large target, decode-heavy requests, high acceptance, low batch.
  **Does not:** high-entropy output, large batch, a drafter costing close to the
  target, or a tree whose attention cost dominates.

## 7. When It Helps / When It Does Not

- Dense target + 1B–8B drafter: helps at low/medium batch. MoE target: only if
  the drafter is cheap; a dense drafter can cost more than activated experts.
- MLA/sparse target: verify rows inherit the compressed/sparse KV layout; draft
  KV may be a smaller separate pool.
- Long context: draft KV and lookahead slots consume HBM capacity and can force
  a smaller batch, erasing the gain.
- Hybrid/recurrent target: draft state must roll back with the recurrent state.
- Retrieval drafters: help on copy-heavy RAG/code workloads, not novel text.

At the pin SGLang's quick guidance makes EAGLE-3 the recommended speed/quality
drafter and EAGLE-2 (`EAGLE`) the broad-compatibility default; MTP, UNO, DFlash,
STANDALONE and NGRAM are selected by checkpoint or workload
(`docs/docs/advanced_features/speculative_decoding.mdx:28-38`). vLLM's method
table puts EAGLE, MTP and draft models in the best-latency class and n-gram and
suffix in the peak-traffic class
(`docs/features/speculative_decoding/README.md:9,26-39`).

## 8. vLLM Implementation

- Method selection is a config literal (`ngram`, `draft_model`, `dfly`,
  `suffix`, `eagle`, `eagle3`, `extract_hidden_states`, `mtp` (other MTP
  model-type names are deprecated aliases of `mtp`), `dflash`, `ngram_gpu`,
  `dspark`); a per-method `SpeculatorConfig` declares
  `uses_target_hidden_states`, `parallel_drafting`, `one_token_draft_decodes`.
  [42379a4](https://github.com/vllm-project/vllm/commit/42379a4c246ce48472f165571d89f962e6c8d97e)
  `vllm/config/speculative.py:107-121`, `:1506-1511`,
  `vllm/v1/worker/gpu/spec_decode/speculator_config.py:34-73`
- `extract_hidden_states` is not a drafter: its config sets
  `proposes_draft_tokens = False` and it exports target activations for training
  or offline analysis
  (`vllm/v1/worker/gpu/spec_decode/extract_hidden_states_config.py:15-21`;
  `docs/features/speculative_decoding/extract_hidden_states.md:1-3`).
  `ngram` and `ngram_gpu` resolve to the same GPU speculator
  (`vllm/v1/worker/gpu/spec_decode/ngram/config.py:11-47`), so they are two
  spellings of one method.
- `init_speculator` resolves the registered `speculator_class` and constructs it
  with the model config, device and optional request state. [42379a4](https://github.com/vllm-project/vllm/commit/42379a4c246ce48472f165571d89f962e6c8d97e)
  `vllm/v1/worker/gpu/spec_decode/__init__.py:14-49`
- EAGLE/EAGLE-3 use `TargetDependentARSpeculator`: target hidden states feed
  `propose()`, and the drafter runs one-token decodes. [a4047d4](https://github.com/vllm-project/vllm/commit/a4047d4ea993fd52038433d87c16e603bee4f214)
  `vllm/v1/worker/gpu/spec_decode/eagle/config.py:34-40`
- MTP reuses the target checkpoint; multi-module MTP runs several MTP layers
  and is a separate speculator. [dec13a3](https://github.com/vllm-project/vllm/commit/dec13a33b712e686b1fa26796d51aba4a2e2b3f5)
  `vllm/v1/worker/gpu/spec_decode/mtp/config.py:18-70`
- N-gram GPU scans history with a per-block longest-match Triton kernel and a
  finalize kernel packing `(n, pos)` so the longest, rightmost match wins; no
  draft model or draft KV. [819852d](https://github.com/vllm-project/vllm/commit/819852df6bffb873304c421f7091b7f8133fa87b)
  `vllm/v1/worker/gpu/spec_decode/ngram/speculator.py:21-149`
- Suffix decoding adds variable-length matching and a device corpus of finished
  responses indexed by the last 2/4 tokens; propose never syncs with the host.
  [190df0b](https://github.com/vllm-project/vllm/commit/190df0b90007eead441d97d3abf6270f84f2c63e)
  `vllm/v1/worker/gpu/spec_decode/suffix/speculator.py:1-16`
- DFlash drafts a block in one parallel forward; DSpark adds anchor-first
  layout and a sequential Markov head. [0bae1d3](https://github.com/vllm-project/vllm/commit/0bae1d38480374365ad77bbea50be225237572ea)
  [f5a8d73](https://github.com/vllm-project/vllm/commit/f5a8d73377d0f0a4e00cba172f9fbd0d50471b07)
  `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py:40`
- XPress refines a fill-in block with Jacobi passes; DSpine reuses DFlash2 and
  scores transition candidates with a serial last-write refinement.
  `vllm/v1/worker/gpu/spec_decode/xpress/speculator.py:16-40`,
  `vllm/v1/worker/gpu/spec_decode/dspine/speculator.py:11-31`
- `StandaloneARSpeculator` runs a plain draft model; greedy draft selection can
  reduce the vocabulary locally.
  `vllm/v1/worker/gpu/spec_decode/standalone_ar/speculator.py:32`
- Draft TP/EP/DCP and LM-head quantization are separate config:
  `draft_tensor_parallel_size`, `draft_decode_context_parallel_size`,
  `draft_enable_eplb`, `draft_lm_head_quantization`. `vllm/config/speculative.py:479-543`

## 9. SGLang Implementation

- Built-ins are enum members (`DFLASH`, `UNO`, `DSPARK`, `DFLY`, `EAGLE`,
  `EAGLE3`, `FROZEN_KV_MTP`, `STANDALONE`, `NGRAM`, `NONE`) sharing the
  `is_*()`/`create_worker()` interface with plugins.
  `python/sglang/srt/speculative/spec_info.py:31-91`
- EAGLE/EAGLE-3 keep `topk_p`/`topk_index` per draft step and build a per-step
  top-k tree; `draft()` proposes and `draft_extend()` catches the draft KV up.
  [815dce0](https://github.com/sgl-project/sglang/commit/815dce0554793d0788faf4eaacf0c7271c070e95)
  `python/sglang/srt/speculative/eagle_info.py:18-30,171-178`,
  `python/sglang/srt/speculative/eagle_worker_v2.py:760,1123,1389`
- N-gram has its own worker and C++ corpus
  (`python/sglang/srt/speculative/ngram_worker.py:80,435`,
  `python/sglang/srt/speculative/cpp_ngram/ngram_corpus.py:11`).
- DFlash has `DFlashWorkerV2` (including DFlash2 sliding-window MLA drafts);
  DSpark has its own component package and worker.
  `python/sglang/srt/speculative/dflash_worker_v2.py:533`,
  `python/sglang/srt/speculative/dspark_components/dspark_worker_v2.py:167`
- DFly is a block drafter with its own worker/request state (added for
  Hunyuan-4-Flash); UNO has a native worker and utilities.
  `python/sglang/srt/speculative/dfly_worker_v2.py:42`,
  `python/sglang/srt/speculative/uno_worker_v2.py:57`
- STANDALONE, FROZEN_KV_MTP and multi-layer EAGLE have distinct workers layered
  on the EAGLE draft worker; frozen-KV MTP keeps draft KV fixed to the target's.
  `python/sglang/srt/speculative/standalone_worker_v2.py:34,134`,
  `python/sglang/srt/speculative/frozen_kv_mtp_worker_v2.py:90,698`,
  `python/sglang/srt/speculative/multi_layer_eagle_worker_v2.py:117,1069`
- FROZEN_KV_MTP is a checkpoint-compatibility path, not a general drafter
  choice: `NEXTN`/`EAGLE` is promoted to it when the draft checkpoint is a
  Gemma 4 assistant (`python/sglang/srt/arg_groups/speculative_hook.py:97-125`).
- Draft parallel placement comes from a model declaration
  (`draft_parallel_spec`); EAGLE3/DFlash/non-MoE DSpark collapse to one draft TP
  group. `python/sglang/srt/speculative/draft_parallel.py:52-76`
- `build_draft_tp_worker` builds draft workers, and `DraftSampler` lets
  CUDA-graph runners own sampling; `num_steps == 0` disables drafting while
  `draft_extend` keeps draft KV warm.
  `python/sglang/srt/speculative/draft_worker_common.py:74,171`,
  `python/sglang/srt/speculative/eagle_worker_v2.py:1774-1788`

## 10. Comparison

vLLM encodes drafter behavior as `SpeculatorConfig` data and has no tree verify
at this pin: proposals are chains or blocks and the verify kernel walks one
candidate per step. SGLang keeps behavior in an enum and builds a top-k tree for
EAGLE/NGRAM, so its verify input carries `retrieve_*` topology and a tree mask.
Both implement EAGLE-3, MTP, n-gram, DFlash and DSpark; vLLM alone also ships
suffix retrieval, XPress, DSpine and LiLiCorr, while SGLang ships UNO and
frozen-KV MTP. vLLM's `extract_hidden_states` is an offline hidden-state export,
not a drafter; SGLang keeps EAGLE-2 (`EAGLE`) as its broad-compatibility
drafter.

## 11. Configuration / Compatibility

- vLLM: `--speculative-config` with `method`, `model`, `num_speculative_tokens`,
  `draft_tensor_parallel_size`, `draft_decode_context_parallel_size`,
  `draft_enable_eplb`, `draft_lm_head_quantization`, `draft_sample_method`,
  `prompt_lookup_min/max`, `suffix_decoding_max_tree_depth`,
  `suffix_decoding_max_cached_requests`, `suffix_decoding_corpus_tokens`.
  `vllm/config/speculative.py:441-710`
- SGLang: `--speculative-algorithm`, `--speculative-num-steps`,
  `--speculative-eagle-topk`, `--speculative-num-draft-tokens`,
  `--enable-multi-layer-eagle`, plus ngram BFS flags.
  `python/sglang/srt/arg_groups/fields/spec.py:59-67,284-300`
- Draft and target vocabularies must match unless the method defines a mapping;
  vLLM detects the method from the draft `hf_config.model_type` and rejects a
  mismatch. `vllm/v1/worker/gpu/spec_decode/mtp/config.py:22-44`

## 12. Failure Modes / Diagnostics

- **Acceptance collapses after a model/quantization change** -> tokenizer/vocab
  or hidden-state mismatch; **TPOT rises while acceptance is fine** -> draft
  cost/collectives dominate; compare draft and target forward time.
- **OOM after enabling speculation** -> draft weights + KV + lookahead; reduce
  K or draft TP, or use retrieval.
- **Outputs differ from non-speculative** -> a lossy acceptance rule or a
  vocab-mapping bug, not the drafter; re-test greedy.
- **Method rejected at startup** -> unsupported combination, e.g. PCP without
  `supports_pcp`. `vllm/v1/worker/gpu/spec_decode/speculator_config.py:177-189`

## 13. Performance Evidence

No measured numbers were produced for this page; the formula is a cost model,
not a benchmark. No commit here carries a numeric claim, so speedups are
`待验证`; commit-message numbers are `提交口径`.

## 14. Related Mechanisms

- `implements` -> `mechanism.speculative-decoding.verify`; `requires` ->
  `mechanism.kv-cache-state.paged-kv` and `hybrid-state` for draft KV/state.
- `uses` -> `mechanism.speculative-decoding.runtime`.
- `alternative_to` -> `mechanism.scheduling.continuous-batching` (both raise
  tokens per target forward); `measured_by` -> end-to-end metrics.

## 15. Sources

- vLLM: `vllm/config/speculative.py`, `vllm/v1/worker/gpu/spec_decode/`
  (`speculator_config.py`, `speculator.py`, `eagle/`, `mtp/`, `ngram/`,
  `suffix/`, `dflash/`, `dspark/`, `xpress/`, `dspine/`, `standalone_ar/`).
- SGLang: `python/sglang/srt/speculative/` (`spec_info.py`, `spec_registry.py`,
  `eagle_worker_v2.py`, `eagle_info.py`, `ngram_worker.py`,
  `dflash_worker_v2.py`, `dspark_components/`, `dfly_worker_v2.py`,
  `uno_worker_v2.py`, `standalone_worker_v2.py`, `frozen_kv_mtp_worker_v2.py`).
- Papers: Leviathan et al. (2023); Chen et al. (2023); EAGLE (2024); Block
  Verification (2024); SuffixDecoding (2024).
