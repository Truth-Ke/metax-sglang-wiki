---
id: mechanism.sampling-structured-output.structured
type: mechanism
domain: sampling-structured-output
family: structured-output
title: Structured Output
aliases: [Constrained Decoding, Grammar-Guided Decoding, JSON Schema, Regex Constraint, Token Masking, XGrammar, Guidance, LLGuidance]
frameworks: [vllm, sglang]
phases: [decode, frontend]
bottlenecks: [cpu, kernel-launch, synchronization]
scope: [engine, frontend, gpu]
model_patterns: [dense, moe, mla]
priority: P1
verified_at: '2026-12-03'
source_pins:
  vllm: df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  sglang: 49c9d75462ff8b7192c20f117bbd861d4dffd3ad
confidence: verified
description: A JSON schema, regex, EBNF grammar or choice list defines a language, but the model's vocabulary does not know the constraint.
platforms: [agnostic]
branch: []
status: stable
sources:
- resource: https://github.com/vllm-project/vllm/commit/df7c5d91e8dc1d2c28991ee4cb08d13908b36cb3
  role: primary
- resource: https://github.com/sgl-project/sglang/commit/49c9d75462ff8b7192c20f117bbd861d4dffd3ad
  role: primary
---

# Structured Output

## 1. Problem

A JSON schema, regex, EBNF grammar or choice list defines a language, but the
model's vocabulary does not know the constraint. Unconstrained decoding produces
invalid output, burns retries and breaks parsers. Symptoms: a JSON parse-failure
rate, tool-call retries, or TPOT doubling when structured output is enabled.
Masking is simple but adds a per-step mask; jump-forward needs retokenization;
compilation and state caching add frontend cost.

## 2. First Principles

A grammar defines a language over bytes/characters. Token-level constrained
decoding lifts it to an FSM over the tokenizer vocabulary: from the current
state, each token either keeps the FSM valid or not. Each step the engine
computes the allowed set, masks the rest to `-inf`, samples, then advances the
FSM. Mask cost is `O(rows*ceil(V/32))` words to fill and `O(rows*V)` to apply;
compilation is one-time per unique `(type, canonical string)` and cached, so the
steady-state cost is mask fill/apply unless every request has a unique schema.
Correctness: the mask must follow all committed tokens, rejected drafts must not
advance the FSM, and the mask must be identical on every TP rank.

## 3. Mechanism

The invariant: a token is sampled only if appending it keeps the output a prefix
of some string in the grammar's language. The engine keeps a per-request grammar
object, fills a bitmask from the current state, applies it before sampling, and
advances or rolls back the matcher with accepted tokens. Compiled grammars are
cached/reused; structured output is a sampling stage, not a separate loop.

## 4. Algorithm / Dataflow

```
admission: canonicalize the constraint; cache lookup; async compile on miss;
           wait for readiness before scheduling
each step: fill one mask row per structured request from matcher state;
           move/apply the mask; sample; advance matcher over accepted tokens,
           roll back rejected drafts; finish/mask EOS if terminated
```

Compile/queue is a scheduling barrier. With TP/DP/PP, readiness and failures
must be synchronized or ranks schedule different batches.

## 5. Data Structures / Tensor Layout

- Token bitmask — `[rows, ceil(V/32)]` int32; bit `t` means token `t` allowed.
  vLLM allocates a CPU mask initialized to all-allowed (`-1`); SGLang allocates
  a backend-specific vocab mask.
- Grammar object — compiled grammar + matcher (xgrammar `GrammarMatcher`,
  outlines `RegexGuide`, llguidance matcher) + terminated flag.
- Compiled cache — `(type, spec) -> grammar`, LRU-bounded by bytes; entries
  report `memory_size_bytes`.
- Structured request — params, grammar future/instance, reasoning boundary,
  masked reasoning-end ids; verify mask is a tree mask over draft nodes.

## 6. Cost Model

- **CPU:** one row is `V/32` words plus FSM work; at 128k vocab and batch 256
  this is 1M words per step, so a Python loop is the bottleneck.
- **GPU:** applying reads `rows*V` bits; trivial versus a model forward.
- **Compile:** milliseconds to seconds; async hides it but a cold cache delays
  TTFT. **Memory:** compiled grammars hold vocabulary-sized tables.
- **Helps:** reused constraints and batched fill; high invalid-token rate.
- **Does not:** a unique complex schema per request, or a Python mask loop at
  large batch.

## 7. When It Helps / When It Does Not

- JSON/tool-calling: high schema reuse; cache hit rate is the key metric.
- Regex: compile cost varies wildly; a pathological regex can dominate.
- CFG/EBNF: larger automata; xgrammar/llguidance are built for this.
- Speculation: the mask must cover the draft tree and invalid drafts must be
  trimmed or rejected; engines differ most here.
- Reasoning models: the constraint often starts after the reasoning boundary.
- Long output: mask cost is constant per step.

## 8. vLLM Implementation

- Constraint kinds are `JSON`, `JSON_OBJECT`, `REGEX`, `GRAMMAR`, `CHOICE`,
  `STRUCTURAL_TAG`; the interface is `accept_tokens`, `validate_tokens`
  (non-advancing, returns the accepted prefix), `rollback`, `fill_bitmask`,
  `is_terminated`, `reset`, and a false accept must leave state unchanged.
  `vllm/v1/structured_output/backend_types.py:19-25,34-100`
- `StructuredOutputManager` compiles on a thread pool and stores a future on the
  request; async compilation is disabled with `external_launcher` because
  per-rank timing would break determinism.
  `vllm/v1/structured_output/__init__.py:49-96,162-205`
- The manager keeps one backend instance per backend name and dispatches by the
  request's resolved backend; the frontend still rejects request-level backend
  selection. [46d94c9](https://github.com/vllm-project/vllm/commit/46d94c97ce051f4038f921bf6965310fb727355a)
  `vllm/v1/structured_output/__init__.py:114-160`,
  `vllm/sampling_params.py:1250-1275`
- The engine default is `backend = "auto"`: `auto` validates with xgrammar
  first and falls back to guidance (or outlines for tokenizers/schemas guidance
  cannot take), storing the resolved backend on the request.
  [9323a31](https://github.com/vllm-project/vllm/commit/9323a3153b20d4a2ca7ac04a2784609d6ce656e0)
  `vllm/config/structured_outputs.py:14-37`,
  `vllm/v1/structured_output/backend_xgrammar.py:234-305`,
  `vllm/sampling_params.py:1393-1437`
- The bitmask is allocated on CPU all-allowed; fill is parallelized across
  requests with a thread pool above a batch threshold. [7e6544c](https://github.com/vllm-project/vllm/commit/7e6544c7978364fcb8178f4ab8b1325e45880aa9)
  `vllm/v1/structured_output/utils.py:45-58`,
  `vllm/v1/structured_output/__init__.py:70-96,205-235`
- The scheduler builds the mask for scheduled structured requests (one row per
  speculative position plus a bonus row), passes it to the runner, and advances
  the grammar over accepted tokens. `vllm/v1/core/sched/scheduler.py:2373-2395,2595-2615`
- Under speculation the manager trims `-1` padding and grammar-invalid suffixes;
  invalid drafts are preserved for the rejection sampler rather than silently
  accepted. [c4f2bb4](https://github.com/vllm-project/vllm/commit/c4f2bb4abbdbad9ed5b0a71acd0bd585056eeab8)
  `vllm/v1/structured_output/__init__.py:330-350`,
  `vllm/v1/structured_output/utils.py:60-73`
- Reasoning parsers gate where the constraint starts: the manager finds the
  reasoning end in prompt/spec tokens, masks implicit reasoning-end tokens, and
  only constrains content after it. `vllm/v1/structured_output/__init__.py:260-330`
- Jump-forward is not implemented at this pin; the only reference is a comment
  pointing at xgrammar's `find_jump_forward_string` (searched
  `jump_forward`/`jump-forward`, no live call path). EOS stop-token ids are
  passed to the compiler and masked until the grammar terminates.
  `vllm/v1/structured_output/backend_xgrammar.py:239-240`,
  `vllm/v1/structured_output/backend_types.py:101-130`

## 9. SGLang Implementation
- `BaseGrammarObject` is the per-request interface: `accept_token`,
  `try_accept_tokens`, `rollback`, `is_terminated`, mask allocate/fill/move/
  apply, `copy`, `memory_size_bytes`.
  `python/sglang/srt/constrained/base_grammar_backend.py:59-135`
- `BaseGrammarBackend` dispatches json/regex/ebnf/structural_tag; compiled
  grammars live in an LRU cache bounded by host bytes (1 GiB default, nominal
  1 MiB per entry without a size API). [b83d28a](https://github.com/sgl-project/sglang/commit/b83d28a905e74c789fff73f736a7a6980f8ea668)
  `python/sglang/srt/constrained/base_grammar_backend.py:195-225,323-375`
- xgrammar is the default backend (`--grammar-backend` unset resolves to
  xgrammar) and fills a bitmask from its matcher; tool choice is fully
  supported only there. Outlines and llguidance are alternate backends, not the
  default; outlines fills from a `RegexGuide`.
  `python/sglang/srt/arg_groups/serving_hook.py:252-257`,
  `docs/docs/advanced_features/tool_parser.mdx:505`
  [b77a02c](https://github.com/sgl-project/sglang/commit/b77a02cdfdb4cd58be3ebc6a66d076832c309cfc)
  `python/sglang/srt/constrained/xgrammar_backend.py:100-200`,
  `python/sglang/srt/constrained/outlines_backend.py:44-85`
- llguidance is a third backend with native batched mask generation; a rejected
  token must not poison the matcher, and an EOS id the grammar ends on is
  accepted. `python/sglang/srt/constrained/llguidance_backend.py:89-220`
- The grammar manager owns admission (canonicalize, check cache, queue compile,
  release only when ready) and synchronizes readiness/failure across DP/TP ranks
  in PP0 and later PP ranks. `python/sglang/srt/constrained/grammar_manager.py:40-300`
- `build_grammar_mask` fills one row per request; finished/terminated/non-grammar
  rows keep the unconstrained value, and `apply_grammar_mask` is a sampling
  stage built once per launch from `SamplingBatchInfo.grammars`.
  `python/sglang/srt/sampling/grammar_mask.py:34-72`,
  `python/sglang/srt/sampling/sampling_pipeline.py:1-27`
- Under speculative verify, `build_verify_grammar_mask` DFS-walks the draft tree:
  a node is allowed only if its parent's mask allows its token; host traversal
  runs after the target launch and before the mask is applied.
  `python/sglang/srt/sampling/grammar_mask.py:80-229`
- The scheduler owns host-side matching; `facts.grammar` defers the sample under
  overlap so the mask sees the advanced grammar.
  `python/sglang/srt/sampling/grammar_mask.py:1-20`,
  `python/sglang/srt/speculative/spec_info.py:172-180`
- Jump-forward was removed from SGLang. Only an inert override remains:
  `InklingJsonGrammar.try_jump_forward` returns `None` and
  `jump_and_retokenize` raises. [935cda9](https://github.com/sgl-project/sglang/commit/935cda944b82d4828e9efb6606cd449afa4cd71c)
  `python/sglang/srt/constrained/inkling2_grammar.py:229-233`
- The reasoner wrapper relaxes constraints during reasoning, switches on the
  answer, and applies a token filter at the transition; DFly verify
  advances/rejects grammar and custom processors per verify row.
  [98ef99e](https://github.com/sgl-project/sglang/commit/98ef99e6ef13e5fcc859d93b8f5499fa18df6806)
  `python/sglang/srt/constrained/reasoner_grammar_backend.py:43-200`,
  `python/sglang/srt/sampling/sampling_pipeline.py:187-260`

## 10. Comparison

vLLM's manager is engine-level with per-backend instances and a request future;
SGLang's grammar manager is scheduler-owned and synchronizes readiness across
DP/TP/PP. vLLM allocates one CPU bitmask for all speculative rows and
parallel-fills it; SGLang lets each backend allocate/fill its own mask. Both
prefer xgrammar by default, support outlines/guidance-class alternates, and
cache compiled grammars; SGLang also exposes llguidance. vLLM has no
jump-forward path at this pin; SGLang removed it. For speculation, vLLM trims
invalid drafts; SGLang DFS-builds a tree mask.
## 11. Configuration / Compatibility

- vLLM: `--structured-outputs-config.backend` (default `auto`, which resolves
  to `xgrammar` first and falls back to `guidance`/`outlines`; explicit
  `xgrammar`, `guidance`, `outlines` also exist), `disable_any_whitespace`,
  `disable_additional_properties`, `reasoning_parser`,
  `reasoning_parser_plugin`, `enable_in_reasoning`.
  `vllm/config/structured_outputs.py:14-37`,
  `vllm/sampling_params.py:1393-1437`
- SGLang: `--grammar-backend` (default `xgrammar`; `outlines` and `llguidance`
  are alternates; `none` disables), per-request `json_schema`, `regex`, `ebnf`,
  `structural_tag`, plus `custom_params` for reasoning grammar/token filters.
  `python/sglang/srt/arg_groups/serving_hook.py:252-257`,
  `python/sglang/srt/constrained/base_grammar_backend.py:413-430`,
  `python/sglang/srt/sampling/sampling_params.py:173-200`
- A constraint must be expressible by the selected backend; xgrammar rejects
  some JSON-schema features and `auto` may route to guidance. Grammar state is
  per request and must survive preemption; compiled grammars are shared, matcher
  state is not. Speculation needs grammar-aware draft validation.
  `vllm/v1/structured_output/backend_xgrammar.py:330-465`

## 12. Failure Modes / Diagnostics

- **Request stuck before first token** -> compile future not ready or ranks
  disagree; **invalid output despite a mask** -> stale state, mask applied after
  sampling, or a fused sampler ignored it.
- **TPOT doubles** -> CPU mask-fill tail or per-request compile; check cache hit
  rate and fill parallelism.
- **Host RSS grows unbounded** -> compiled cache unbounded or entries
  under-report size.
- **Spec verify accepts an invalid draft** -> tree mask missing or the grammar
  advanced over rejected drafts; **reasoning constrained early** -> boundary not
  detected, check the reasoner parser and `enable_in_reasoning`.

## 13. Performance Evidence

No measured numbers were produced for this page. The 1 GiB SGLang cache budget
and 128-row parallel-fill threshold are constants, not measured optima. Any
mask-fill, compile or TPOT impact is `待验证`; commit-message claims are `提交口径`.

## 14. Related Mechanisms

- `uses` -> `mechanism.sampling-structured-output.sampling` (mask stage) and
  `mechanism.request-frontend.chat-template` (reasoning/tool boundaries).
- `requires` -> `mechanism.speculative-decoding.verify` for grammar-aware draft
  validation; `measured_by` -> `mechanism.observability.end-to-end`;
  `conflicts_with` -> jump-forward decoding (removed; retokenization).

## 15. Sources

- vLLM: `vllm/v1/structured_output/` (`__init__.py`, `backend_types.py`,
  `backend_xgrammar.py`, `backend_guidance.py`, `backend_outlines.py`,
  `utils.py`, `request.py`), `vllm/config/structured_outputs.py`,
  `vllm/sampling_params.py`, `vllm/v1/core/sched/scheduler.py`.
- SGLang: `python/sglang/srt/constrained/` (`base_grammar_backend.py`,
  `grammar_manager.py`, `xgrammar_backend.py`, `outlines_backend.py`,
  `llguidance_backend.py`, `reasoner_grammar_backend.py`,
  `inkling2_grammar.py`), `python/sglang/srt/sampling/grammar_mask.py`,
  `sampling_pipeline.py`; xgrammar/outlines/llguidance docs at each pinned
  version.
