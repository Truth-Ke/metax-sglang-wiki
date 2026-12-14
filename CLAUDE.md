# MetaX MACA sglang Wiki — schema and navigation

A repository-as-skill knowledge base for the **MetaX (沐曦) MACA fork of SGLang**. The primary
navigation is the branch baseline and the subsystem map; the evidence is the fork's own commits
(1,522 MetaX-authored commits, all triaged) and source paths.

Scope is framework-level MetaX differences: serving, scheduling, PD/HiCache lifecycle, parallelism
topology, quantization dispatch, startup defaults and failure modes. Operator-kernel and
communication-library internals are out of scope except where they change framework-visible
behavior (then record the interface, switch and constraint, not the implementation).

## Navigation

```bash
python3 scripts/knowledge_query.py search "<query>" --platform c500 -k 8
python3 scripts/knowledge_query.py discover --json
python3 scripts/kb.py query "<question>"
python3 scripts/kb.py get <id> --follow-sources
python3 scripts/kb.py grep "<regex>" --only knowledge
python3 scripts/kb.py matrix
```

Direct:

1. `knowledge/metax/topics/overview.md` — branch baseline and reading map.
2. `knowledge/metax/topics/differences.md` — cr1 vs 0522 vs upstream.
3. `knowledge/metax/` — subsystem pages and YAML assets.
4. `knowledge/generic/` — generic vLLM/SGLang mechanisms.
5. `sources/metax/` — commit corpora and source maps.
6. `data/` — schemas, tags, pins, commit ledger.

## Page types

See `references/schema.md`. ID prefixes: `upstream-*`, `src-*`, `doc-*`, `topic-*`, `hw-*`,
`cap-*`, `recipe-*`, `pitfall-*`, `hyp-*`.

## Status vocabulary

- capability: `supported`, `partially_supported`, `internal_only`, `not_exposed`, `unsupported`, `unknown`.
- recipe: `measured`, `reproduced`, `recommended`; only measured/reproduced may carry performance conclusions.
- hypothesis: `open`, `testing`, `rejected`, `confirmed`.

## Evidence levels

`source_verified` > `commit_verified` > `doc_verified` > `synthesized`. Timestamps: every knowledge
page carries `verified_at`; re-check before relying on a version-sensitive claim.

## Writing rules

1. Every claim carries `file:line` or a commit hash; line numbers are taken from the stated branch tip.
2. Label cr1 (`release/v0.5.22-cr1`) vs 0522 (`release/v0.5.22`) explicitly.
3. Write the current best form only; no evolution narrative.
4. Unmeasured performance numbers are marked “待验证” and keep their original source.
5. No other-engine or H200 implementation details.
6. Run `python3 scripts/add_commit_refs.py` after adding a page; never hand-write provenance.

## Quality gates

```bash
python3 scripts/kb.py validate
python3 scripts/kb.py index
python3 -m pytest -q tests
```
