KernelWiki 的查询功能是为 **LLM agent 检索** 设计的，而不是为人类浏览设计的——这是理解其设计的第一性原理。

## 第一性原理：让 agent 用最少轮次、以可溯源的方式拿到可信答案

整个查询体系围绕一条服务链路设计：**自然语言问题 → 结构化入口 → 页面 → 原始证据**。每一层都对应"服务好"的一个具体诉求：

1. **多入口、低歧义**：agent 不知道页面在哪，所以提供 5 条互补路径——统一关键词搜索 `query.py`、按 ID 取页 `get_page.py`、正则全文 `grep_wiki.py`、预生成索引 `queries/by-*.md`、以及 `references/primer.md` 主题地图。不同提问方式（按症状/按技术/按硬件/按 repo）都有确定性入口。 [1](#0-0) 

2. **受控词表 + 别名消解**：检索失败的最大原因是词汇不匹配。`data/tags.yaml` 是 80+ 受控标签，`data/aliases.yaml` 把 `UMMA→tcgen05`、`B200→sm100` 等同义词归一化，`query.py` 在打分和过滤时都做 alias 展开。 [2](#0-1) 

3. **frontmatter 即索引**：不做向量库、不做外部索引服务——每页的 YAML frontmatter（tags/techniques/hardware_features/symptoms/confidence 等）就是结构化元数据，`query.py` 直接扫描全部 2265 页做过滤+打分（title 10 分 > tags 5 分 > body 最多 3 分）。简单、确定、可验证。 [3](#0-2) 

4. **可溯源性（provenance）**：wiki 页必须通过 `sources:` 字段引用 Layer-1 原始 PR/blog/doc，`get_page.py --follow-sources` 一键展开证据链。agent 的回答能回溯到上游 PR，而不是凭合成页自说自话。 [4](#0-3) 

5. **可信度分级 + 输出契约**：`confidence`（verified > source-reported > inferred > experimental）和 `reproducibility`（≥snippet 由 validator 强制）让 agent 知道该多信一条结论；SKILL.md 的 Output Pattern 明确规定引用页面 ID、标注 confidence、性能声明必须带全部 6 个字段。 [5](#0-4) 

6. **索引是生成的，不是手写的**：`queries/` 下 6 个交叉索引由 `scripts/generate-indices.py` 从 frontmatter 自动重建，保证入口永远和内容一致——"服务好"的前提是入口不腐烂。 [6](#0-5) 

## 一句话总结

第一性原理是：**检索质量 = 结构化元数据 × 受控词表 × 证据链**。与其做一个聪明的搜索引擎，不如把知识组织成"任何笨查询都能找到、且每条结论都能溯源"的形态——确定性优于相关性排序，可验证性优于覆盖率。

### Citations

**File:** SKILL.md (L36-84)
```markdown
### Path 1: Unified search (preferred for natural language)

```bash
python3 scripts/query.py "how to fuse gate-up dual GEMM on Blackwell"
python3 scripts/query.py --tag nvfp4 --type kernel
python3 scripts/query.py --repo cutlass --limit 20
python3 scripts/query.py --symptom tail-effect --compact
```

Filters: `--type`, `--tag`, `--repo`, `--language`, `--architecture`,
`--symptom`, `--confidence`, `--limit`, `--compact`, `--paths-only`. `--tag`
and `--architecture` accept aliases — `--tag UMMA` matches `tcgen05`,
`--architecture B200` matches `sm100`, etc.

### Path 2: Fetch a specific page by id or path

```bash
python3 scripts/get_page.py kernel-flash-attention-4
python3 scripts/get_page.py pr-cutlass-2472
python3 scripts/get_page.py kernel-flash-attention-4 --follow-sources
python3 scripts/get_page.py kernel-flash-attention-4 --body-only
```

### Path 3: Regex text search across wiki bodies and PR pages

```bash
python3 scripts/grep_wiki.py "tcgen05\\.fence"
python3 scripts/grep_wiki.py "2-CTA backward" --only wiki
python3 scripts/grep_wiki.py "nvfp4" "block_scale" --any
```

### Path 4: Pre-built cross-reference indices

Auto-generated under `queries/`:

- `queries/by-problem.md` — symptom → pattern page → candidate techniques
- `queries/by-technique.md` — 15 techniques with architectures, confidence, reproducibility, source count
- `queries/by-hardware-feature.md` — tcgen05/tmem/clc/tma/nvfp4/etc. → related wiki + PR pages
- `queries/by-kernel-type.md` — gemm/attention/moe/mla/gated-delta-net → pages
- `queries/by-language.md` — cute-dsl/cuda-cpp/ptx/triton → guide page + related kernels/sources
- `queries/by-repo.md` — all 2179 PRs across cutlass/sglang/vllm/flashinfer/pytorch/DeepGEMM

### Path 5: Primer, schema, examples

Companion docs under `references/`:

- `references/primer.md` — topic map: hardware features, techniques, symptoms, canonical page IDs. Read this first when the question is broad.
- `references/schema.md` — condensed frontmatter schema, confidence rules, reproducibility ladder, controlled vocabulary, canonical aliases.
- `references/examples.md` — 10 worked query patterns mapping user questions → command sequences → synthesis.
```

**File:** SKILL.md (L86-95)
```markdown
## Output Pattern

When answering from this KB:

1. **Cite specific pages** with paths (e.g., `wiki/kernels/flash-attention-4.md`) and IDs (`kernel-flash-attention-4`).
2. **Follow `sources:` fields** to trace claims back to PRs/blogs/docs.
3. **Respect confidence levels** — `verified` > `source-reported` > `inferred` > `experimental`. Call out when a claim is `experimental` or `inferred`.
4. **Include code snippets** from wiki pages when they exist — technique/kernel/language pages are guaranteed `snippet`-reproducibility (validator-enforced).
5. **Report performance claims with all six fields** — `gpu`, `dtype`, `shape`, `metric`, `value`, `source_id`.

```

**File:** scripts/query.py (L30-64)
```python
def load_alias_expansions():
    """Return a dict mapping lowercased alias → canonical term, loaded from data/aliases.yaml.

    Each canonical is also mapped to itself, so lookups always return something
    sensible when the user already types the canonical form.
    """
    global _ALIAS_CACHE
    if _ALIAS_CACHE is not None:
        return _ALIAS_CACHE
    out = {}
    aliases_path = WIKI_ROOT / "data" / "aliases.yaml"
    try:
        raw = yaml.safe_load(aliases_path.read_text(encoding="utf-8")) or {}
    except Exception:
        _ALIAS_CACHE = {}
        return _ALIAS_CACHE
    for canonical, variants in raw.items():
        if not isinstance(canonical, str):
            continue
        out.setdefault(canonical.lower(), canonical)
        for v in (variants or []):
            if isinstance(v, str):
                out.setdefault(v.lower(), canonical)
    _ALIAS_CACHE = out
    return out


def expand_keyword(kw):
    """Return a list of search variants for a keyword: the original plus any
    canonical term the alias map points to."""
    aliases = load_alias_expansions()
    canonical = aliases.get(kw.lower())
    if canonical and canonical.lower() != kw.lower():
        return [kw, canonical]
    return [kw]
```

**File:** scripts/query.py (L114-142)
```python
def score_keyword_match(fm, body, keywords):
    """Score a page by keyword matches in title, tags, and body (title > tags > body).

    Each user keyword is expanded through the alias map so that typing 'UMMA'
    also scores 'tcgen05', 'B200' also scores 'sm100', etc.
    """
    score = 0
    title_text = str(fm.get("title", "")).lower()
    tag_text = " ".join(
        str(v) for k in ("tags", "techniques", "hardware_features", "kernel_types",
                          "languages", "aliases", "symptoms")
        for v in (fm.get(k) or [])
    ).lower()
    body_lower = body.lower()
    for kw in keywords:
        best_variant_score = 0
        for variant in expand_keyword(kw):
            v_l = variant.lower()
            variant_score = 0
            if v_l in title_text:
                variant_score += 10
            if v_l in tag_text:
                variant_score += 5
            body_hits = body_lower.count(v_l)
            variant_score += min(body_hits, 3)
            if variant_score > best_variant_score:
                best_variant_score = variant_score
        score += best_variant_score
    return score
```

**File:** CLAUDE.md (L44-46)
```markdown
### Layer 3: Queries (`queries/`)
Auto-generated cross-referenced indices. **Do not edit manually** — regenerated by `scripts/generate-indices.py`.

```
KernelWiki 是一个**面向 LLM agent 检索的结构化知识库**，主题是 Blackwell (SM100) / Hopper (SM90) GPU kernel 优化。其组织方式可以概括为"三层架构 + schema 驱动 + 生成式索引"。

## 三层架构

```mermaid
flowchart TD
    L1["Layer 1: sources/ 原始证据<br/>prs/ contests/ docs/ blogs/"]
    L2["Layer 2: wiki/ 合成知识页<br/>hardware/ techniques/ patterns/<br/>kernels/ languages/ migration/"]
    L3["Layer 3: queries/ 自动生成的交叉索引<br/>by-problem / by-technique / by-hardware / by-repo ..."]
    L1 -->|"sources: 字段引用"| L2
    L2 -->|"frontmatter 扫描"| L3
```

- **Layer 1 `sources/`**：原始数据，一 PR 一文件（`sources/prs/{repo}/PR-{N}.md`），外加竞赛题、官方文档摘要、博客摘要。每文件有唯一 `id`。 [1](#1-0) 
- **Layer 2 `wiki/`**：合成知识页，按 6 个类目分目录——`hardware/`（tcgen05、TMEM、CLC、TMA）、`techniques/`（warp specialization、pipelining）、`patterns/`（症状→方案诊断）、`kernels/`（FA4、DeepGEMM 案例）、`languages/`（CuTe DSL、Triton、CUDA C++、PTX）、`migration/`（Hopper→Blackwell）。 [2](#1-1) 
- **Layer 3 `queries/`**：交叉索引，由 `scripts/generate-indices.py` 从 frontmatter 自动重建，**禁止手改**。 [3](#1-2) 

## 目录全景

| 目录 | 角色 |
|---|---|
| `sources/` | Layer 1 原始证据 |
| `wiki/` | Layer 2 合成页 |
| `queries/` | Layer 3 生成索引 |
| `data/` | 治理层：`schemas.yaml`、`tags.yaml`（受控词表）、`aliases.yaml`（别名）、`inclusion-policy.yaml`、候选 PR 清单等 |
| `candidates/` | 各 repo（cutlass/sglang/vllm/flashinfer/pytorch/deepgemm）的候选 PR 台账 |
| `scripts/` | 工具链：`validate.py`、`generate-indices.py`、`query.py`、`get_page.py`、`grep_wiki.py`、`generate-pr-pages.py` 等 |
| `references/` | primer、schema 速查、查询示例 |
| `artifacts/` | 构建/审计产物 |

## 方法论：schema 驱动的"证据 → 合成 → 索引"流水线

1. **Schema 先行**：每种页面类型有固定 ID 前缀（`pr-`、`hw-`、`technique-`、`pattern-`、`kernel-`、`lang-`、`migration-`）和必填字段，定义在 `data/schemas.yaml`，由 `scripts/validate.py` 强制校验。 [4](#1-3) 

2. **受控词表**：所有 tag 必须在 `data/tags.yaml` 注册，未知 tag 被 validator 拒绝；`data/aliases.yaml` 维护同义词归一化（`UMMA=tcgen05`、`B200=sm100`）。 [5](#1-4) 

3. **可信度与可复现性分级**：`confidence` 四级（verified > source-reported > inferred > experimental），`reproducibility` 五级阶梯（concept → benchmarked），technique/kernel/language 页强制 ≥ `snippet`。 [6](#1-5) 

4. **性能声明结构化**：`performance_claims` 必须带 `gpu/dtype/shape/metric/value/source_id`，杜绝无出处的跑分数字。 [7](#1-6) 

5. **范围纪律**：Blackwell-first（SM90 内容须显式标注 `blackwell_relevance`）、kernel-only（排除 DeepEP/DualPipe 等分布式主题）、英文为规范语言、四种一等 DSL。 [8](#1-7) 

## 一句话方法论

**把知识库当代码库治理**：原始证据（sources）与合成结论（wiki）分离，结论必须引用证据；元数据即索引，索引由脚本生成而非手写；一切字段有 schema、一切词表有注册表、一切声明有置信度——用 validator 保证"任何 agent 查询到的内容都是结构化、可溯源、分级可信的"。

### Citations

**File:** CLAUDE.md (L28-33)
```markdown
### Layer 1: Sources (`sources/`)
Raw data. Each file has YAML frontmatter with a unique `id`.
- `sources/prs/{repo}/PR-{N}.md` — One file per relevant PR
- `sources/contests/{contest}/*.md` — Competition problems and solutions
- `sources/docs/*.md` — Official NVIDIA doc summaries
- `sources/blogs/*.md` — Community blog post summaries
```

**File:** CLAUDE.md (L35-42)
```markdown
### Layer 2: Wiki (`wiki/`)
Synthesized knowledge pages. Cross-referenced by `id`.
- `wiki/hardware/` — Hardware feature pages (tcgen05, TMEM, CLC, TMA, etc.)
- `wiki/techniques/` — Optimization techniques (warp specialization, pipelining, etc.)
- `wiki/patterns/` — Problem → solution diagnosis (low SM util → CLC, etc.)
- `wiki/kernels/` — Kernel case studies (FlashAttention-4, DeepGEMM, etc.)
- `wiki/languages/` — DSL/language guides (CuTe DSL, Triton, CUDA C++, PTX)
- `wiki/migration/` — Hopper → Blackwell migration patterns
```

**File:** CLAUDE.md (L44-45)
```markdown
### Layer 3: Queries (`queries/`)
Auto-generated cross-referenced indices. **Do not edit manually** — regenerated by `scripts/generate-indices.py`.
```

**File:** CLAUDE.md (L47-62)
```markdown
## Page Types and Required Fields

See `data/schemas.yaml` for full schema definitions. Summary:

| Page Type | ID Prefix | Key Required Fields |
|-----------|-----------|---------------------|
| source-pr | pr- | repo, pr, title, author, date, url, source_category, architectures, tags, techniques, hardware_features, kernel_types, languages, captured_at, status |
| source-doc | doc- | title, url, source_category, architectures, tags, retrieved_at |
| source-blog | blog- | title, author, url, source_category, architectures, tags, retrieved_at |
| source-contest | contest- | title, source_category, architectures, tags |
| wiki-hardware | hw- | title, type=hardware, architectures, tags, confidence, related, sources, aliases |
| wiki-technique | technique- | title, type=technique, architectures, tags, confidence, reproducibility(>=snippet), prerequisites, related, sources |
| wiki-pattern | pattern- | title, type=pattern, tags, symptoms, candidate_techniques, related, sources |
| wiki-kernel | kernel- | title, type=kernel, architectures, tags, confidence, reproducibility(>=snippet), kernel_types, languages, related, sources, performance_claims |
| wiki-language | lang- | title, type=language, tags, related, sources, reproducibility(>=snippet) |
| wiki-migration | migration- | title, type=migration, from_arch, to_arch, tags, related, sources, blackwell_relevance |
```

**File:** CLAUDE.md (L64-73)
```markdown
## Controlled Vocabulary

All tags must appear in `data/tags.yaml`. Unknown tags are rejected by the validator.

Alias mappings in `data/aliases.yaml` map canonical terms to known synonyms:
- `tcgen05` = UMMA = tensor_core_gen05
- `tmem` = tensor-memory = TMEM
- `clc` = Cluster Launch Control = CLC
- `sm100` = Blackwell = B200
- `sm90` = Hopper = H100
```

**File:** CLAUDE.md (L75-90)
```markdown
## Confidence Rules

- `verified`: official-doc + upstream-code evidence
- `source-reported`: >= 1 authoritative source (paper, official blog, major repo)
- `inferred`: synthesized from multiple sources
- `experimental`: undocumented, PTX tricks, version-sensitive

## Reproducibility Levels

- `concept`: text description only
- `pseudocode`: language-agnostic algorithm
- `snippet`: compilable code fragment
- `runnable`: self-contained buildable example
- `benchmarked`: runnable + perf numbers with env metadata

**Minimum for technique/kernel/language pages**: `snippet`
```

**File:** CLAUDE.md (L92-103)
```markdown
## Performance Claim Format

```yaml
performance_claims:
  - gpu: B200
    dtype: bf16
    shape: "M=4096, N=4096, K=4096"
    metric: TFLOPS
    value: 1605
    utilization: "71%"
    source_id: doc-flash-attention-4
```
```

**File:** CLAUDE.md (L112-117)
```markdown
## Scope Rules

- **Blackwell-first**: SM100 content is primary. SM90 only with explicit `blackwell_relevance`.
- **Kernel-only**: No distributed system topics (DeepEP, DualPipe, EPLB excluded).
- **English canonical**: All content in English.
- **First-class DSLs**: CuTe DSL, CUDA C++, PTX, Triton. Others mentioned but no dedicated pages.
```
