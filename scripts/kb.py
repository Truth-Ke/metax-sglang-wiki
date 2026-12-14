#!/usr/bin/env python3
"""MetaXWiki CLI: query, get, grep, status, matrix, validate, index."""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kb_root import ROOT  # noqa: E402
from _ledger import lookup_hash  # noqa: E402
from _provenance import (  # noqa: E402
    END,
    START,
    corpus_urls_for,
    load_repos,
    load_source_meta,
    pin_url,
    pinned_urls_for,
)
from _yaml_compat import yaml  # noqa: E402

MD_DIRS = ["sources", "knowledge"]
YAML_DIRS = ["knowledge/metax/capabilities", "knowledge/metax/recipes",
             "knowledge/metax/pitfalls", "knowledge/metax/hypotheses"]
INDEX_NAME = "index.md"
ID_PREFIX = {
    "source-upstream": "upstream-",
    "source-metax": "src-",
    "source-doc": "doc-",
    "topic": "topic-",
    "hardware": "hw-",
    "capability": "cap-",
    "recipe": "recipe-",
    "pitfall": "pitfall-",
    "hypothesis": "hyp-",
}
STATUS_ORDER = ["supported", "partially_supported", "internal_only", "not_exposed", "unsupported", "unknown"]
TYPE_PRIORITY = {"topic": 0, "hardware": 1, "capability": 2, "recipe": 3, "pitfall": 4,
                 "hypothesis": 5, "source-metax": 6, "source-upstream": 7, "source-doc": 8}
# Small relevance bonus so synthesized answers outrank raw/hypothesis pages at similar scores.
TYPE_BOOST = {"topic": 2, "pitfall": 2, "capability": 1, "recipe": 1, "hardware": 0,
              "source-metax": 0, "source-doc": 0, "source-upstream": -1, "hypothesis": -20}
HARDWARE_WORDS = {"c500", "c550", "c600u", "maca", "metax", "mxmaca", "wave64"}
VERSION_TOKEN_RE = re.compile(r"^\d+(?:\.\d+)?[A-Za-z]$")


def load_yaml(path: Path):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def split_frontmatter(text: str, strict: bool = False):
    m = re.match(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?(.*)$", text, re.DOTALL)
    if not m:
        return None, text
    try:
        fm = yaml.safe_load(m.group(1))
    except Exception as e:
        if strict:
            raise ValueError(f'invalid YAML frontmatter: {e}') from e
        return None, text
    if strict and fm is not None and not isinstance(fm, dict):
        raise ValueError(f'frontmatter is not a mapping: {type(fm).__name__}')
    return (fm if isinstance(fm, dict) else None), m.group(2)


def page_from_md(path: Path):
    if path.name == INDEX_NAME:
        return None
    try:
        fm, body = split_frontmatter(path.read_text(encoding="utf-8", errors="replace"), strict=True)
    except ValueError as e:
        raise ValueError(f'{path.relative_to(ROOT)}: {e}') from e
    if not fm:
        return None
    return {"fm": fm, "body": body or "", "path": path.relative_to(ROOT).as_posix()}


def load_pages(include_queries=False):
    pages = []
    for d in MD_DIRS:
        base = ROOT / d
        if base.is_dir():
            for p in sorted(base.rglob("*.md")):
                page = page_from_md(p)
                if page:
                    pages.append(page)
    for d in YAML_DIRS:
        base = ROOT / d
        if base.is_dir():
            for p in sorted(base.rglob("*.yaml")):
                fm = load_yaml(p)
                if isinstance(fm, dict):
                    pages.append({"fm": fm, "body": "", "path": p.relative_to(ROOT).as_posix()})
    return pages


def load_aliases():
    out = {}
    path = ROOT / "data" / "aliases.yaml"
    if path.is_file():
        raw = load_yaml(path) or {}
        for canonical, variants in raw.items():
            out.setdefault(str(canonical).lower(), str(canonical))
            for v in variants or []:
                out.setdefault(str(v).lower(), str(canonical))
    return out


def aliases_for(kw, aliases):
    """Every spelling of ``kw``'s canonical term: the query word, the canonical, and all its variants.

    Expanding to the whole synonym group is what lets a query say ``DSV4.1`` while a page writes
    ``DeepSeek-V4.1`` (or the reverse). Scoring takes the best variant, so extra spellings cannot
    lower a page that already matched the query word.
    """
    canonical = aliases.get(kw.lower())
    if not canonical:
        return [kw]
    variants = [key for key, value in aliases.items() if value.lower() == canonical.lower()]
    return list(dict.fromkeys([kw, canonical, *variants]))


def page_type(p):
    return p["fm"].get("type", "unknown")


def knowledge_scope_of(p):
    fm = p["fm"]
    scope_map = fm.get("scope") if isinstance(fm.get("scope"), dict) else {}
    scope = str(fm.get("knowledge_scope") or scope_map.get("knowledge") or "").lower()
    # Generic mechanism pages declare their platform scope under `scope`, not
    # `knowledge_scope`; treat the whole generic bundle as the common layer.
    if not scope and p.get("path", "").startswith("knowledge/generic/"):
        return "common"
    return scope


def match_tag(p, tag, aliases):
    want = {t.lower() for t in aliases_for(tag, aliases)}
    vals = set()
    for key in ("tags", "capability_ids", "aliases"):
        v = p["fm"].get(key) or []
        if isinstance(v, str):
            v = [v]
        vals.update(str(x).lower() for x in v)
    # Machine-readable records often carry no tags; allow the ID to stand in
    # (cap-int8-kv for --tag int8-kv, pitfall-pd-swa-mismatch for --tag pd).
    if any(t in str(p["fm"].get("id", "")).lower() for t in want):
        return True
    return bool(want & vals)


def as_list(value):
    if value is None:
        return []
    return [value] if isinstance(value, str) else list(value)


def page_repo(p):
    """Return the declared repo, treating MetaX evidence records as implicit metax-sglang."""
    key = repo_key(p["fm"].get("repo"))
    if key:
        return key
    if page_type(p) in ("capability", "recipe", "pitfall", "hypothesis"):
        return "metax-sglang"
    return ""


def hardware_text(p):
    fm = p["fm"]
    scope = fm.get("scope") or {}
    parts = list(as_list(scope.get("hardware")))
    parts += list(as_list(fm.get("hardware_support")))
    parts += list(as_list(fm.get("tags")))
    parts.append(str(fm.get("title", "")))
    return " ".join(str(x) for x in parts).lower()


SHORT_ASCII = re.compile(r"^[0-9A-Za-z_]{1,3}$")


def token_count(haystack, needle):
    """Count a token; short ASCII tokens must be whole words (no 'pp' in 'Hopper')."""
    if not needle:
        return 0
    if SHORT_ASCII.match(needle):
        return len(re.findall(r"(?<![0-9A-Za-z_])" + re.escape(needle) + r"(?![0-9A-Za-z_])", haystack))
    return haystack.count(needle)


def flatten_text(value):
    """Flatten YAML scalars/lists/maps into one searchable string."""
    if isinstance(value, dict):
        return " ".join(flatten_text(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return " ".join(flatten_text(v) for v in value)
    return str(value)


def score_page(p, words, aliases, cap_hardware=False):
    fm = p["fm"]
    title = str(fm.get("title", "")).lower()
    tag_text = " ".join(
        str(x)
        for k in ("tags", "aliases", "status", "public_api", "capability_ids")
        for x in (fm.get(k) or [] if isinstance(fm.get(k) or [], list) else [fm.get(k)])
    ).lower()
    text = p["body"].lower()
    if not text:
        # YAML records have no body; index the operational fields an agent
        # actually searches by, not just implementation metadata.
        parts = []
        for k in ("internal_implementation", "model_support", "hardware_support",
                  "constraints", "limitations", "notes", "performance", "scope",
                  "workload", "topology", "config", "baseline", "result", "environment",
                  "symptom", "root_cause", "diagnosis", "fix", "verification",
                  "affected_versions", "phenomenon", "suspected_causes", "cheapest_test",
                  "impact"):
            if k in fm:
                parts.append(flatten_text(fm[k]))
        text = " ".join(parts).lower()
    score = 0
    for w in words:
        best = 0
        for variant in aliases_for(w, aliases):
            v = variant.lower()
            s = 0
            if token_count(title, v):
                s += 10
            if token_count(tag_text, v):
                s += 5
            s += min(token_count(text, v), 3)
            best = max(best, s)
        if cap_hardware and w.lower() in HARDWARE_WORDS:
            best = min(best, 2)
        # Alias expansion can produce a hyphenated phrase (e.g. sleep-wakeup)
        # while the page writes the words separately. Accept the split form
        # only when every part is present, so Qwen3-0.6B cannot match Qwen3.5.
        if best == 0 and "-" in w:
            parts = [x for x in w.split("-") if x]
            haystack = title + " " + tag_text + " " + text
            if len(parts) > 1 and all(token_count(haystack, part) for part in parts):
                best = 5
        score += best
    return score


CJK_RE = re.compile(r"[\u4e00-\u9fff]")

#: Chinese question filler that carries no topic; a single such token would otherwise match every page.
CJK_QUERY_STOPWORDS = frozenset(
    {
        "\u600e\u4e48\u529e", "\u600e\u4e48", "\u5982\u4f55", "\u4e3a\u4ec0\u4e48", "\u4ec0\u4e48", "\u662f\u5426", "\u53ef\u4ee5", "\u9700\u8981", "\u4e00\u4e2a",
        "\u54ea\u91cc", "\u54ea\u4e9b", "\u591a\u5c11", "\u9ad8", "\u4f4e", "\u6162", "\u5feb", "\u597d", "\u574f", "\u4e86", "\u5417", "\u7684",
    }
)


def translate_query_text(text, aliases):
    """Translate known Chinese phrases to canonical English terms.

    English aliases are handled by aliases_for() during scoring; expanding them
    here would duplicate tokens (and shorter aliases could rewrite the result).
    """
    pairs = sorted(aliases.items(), key=lambda kv: len(kv[0]), reverse=True)
    lowered = text.lower()
    out = text
    for alias, canonical in pairs:
        if not alias or not CJK_RE.search(alias):
            continue
        if alias in lowered:
            # case-insensitive replace on the original text, padded so the
            # canonical term cannot fuse with surrounding CJK characters
            out = re.sub(re.escape(alias), f" {canonical} ", out, flags=re.I)
            lowered = out.lower()
    # split CJK from Latin/digits (e.g. "\u4e0a\u5f00\u542fprefix" -> "\u4e0a\u5f00\u542f prefix")
    out = re.sub(r"(?<=[\u4e00-\u9fff])(?=[0-9A-Za-z_])|(?<=[0-9A-Za-z_])(?=[\u4e00-\u9fff])", " ", out)
    # Keep . and - inside tokens so model names/version phrases stay exact
    # (Qwen3-0.6B is not Qwen3.5), then trim sentence punctuation at the edges.
    out = re.sub(r"[^0-9A-Za-z_\u4e00-\u9fff.-]+", " ", out)
    out = " ".join(tok.strip(".-") for tok in out.split())
    return out



def route_exists(blob, method, path):
    """Return whether a literal route path and HTTP method exist in source."""
    if "{" in path or "<" in path:
        base = path.split("{")[0].split("<")[0].rstrip("/")
        return bool(base) and base in blob
    dec = re.search(
        r"\." + method.lower() + r"\(\s*['\"]" + re.escape(path) + r"['\"]", blob)
    add = re.search(
        r"add_api_route\(\s*['\"]" + re.escape(path) +
        r"['\"][\s\S]{0,300}?methods\s*=\s*\[[^\]]*['\"]" +
        method.lower() + r"['\"]", blob, re.I)
    return path in blob and bool(dec or add)

def repo_key(value):
    """Normalize a repo name so `metax-sglang` and `MetaX-MACA/sglang` match."""
    return str(value or "").rsplit("/", 1)[-1].lower()


def cmd_query(args):
    aliases = load_aliases()
    cjk_query = any(CJK_RE.search(w) for w in args.words)
    args.words = [translate_query_text(w, aliases) for w in args.words]
    pages = load_pages()
    words = [
        tok
        for w in args.words
        for tok in w.split()
        if tok.strip() and tok.strip().lower() not in CJK_QUERY_STOPWORDS
    ]
    # A trailing hardware qualifier should not drown content terms. Cap its
    # contribution when the query has at least two non-hardware terms, unless
    # the query is explicitly about a hardware property (sparsity, bandwidth...).
    hardware_context = {"sparsity", "specs", "nvlink", "hbm3e", "tflops",
                        "bandwidth", "memory"}
    content_words = [w for w in words if w.lower() not in HARDWARE_WORDS]
    hardware_positions = [
        i for i, w in enumerate(words) if w.lower() in HARDWARE_WORDS
    ]
    cap_hardware = (
        any(w.lower() in HARDWARE_WORDS for w in words)
        # Only a trailing qualifier is capped; a leading "C550 ..." is the subject.
        and hardware_positions
        and min(hardware_positions) > 0
        and len(content_words) >= 2
        and not any(w.lower() in hardware_context for w in content_words)
    )
    score_words = words
    version_terms = [w.lower() for w in words if VERSION_TOKEN_RE.match(w)]
    hits = []
    for p in pages:
        fm = p["fm"]
        if args.type and page_type(p) != args.type:
            continue
        if args.status and str(fm.get("status", "")) != args.status:
            continue
        if args.confidence and str(fm.get("confidence", "")) != args.confidence:
            continue
        if args.repo and page_repo(p) != repo_key(args.repo):
            continue
        if args.tag and not match_tag(p, args.tag, aliases):
            continue
        if args.scope:
            if knowledge_scope_of(p) != args.scope.lower():
                continue
        if version_terms:
            haystack = (str(p["fm"]).lower() + " " + p["body"].lower())
            if not all(token_count(haystack, term) for term in version_terms):
                continue
        if args.hardware:
            text = hardware_text(p)
            want = args.hardware.lower()
            terms = {want}
            if want in ("c500", "c550", "c600u"):
                terms |= {want, "maca", "metax"}
            if not any(term in text for term in terms):
                continue
        if args.branch:
            tags = {str(x).lower() for x in (fm.get("tags") or [])}
            hay = (str(fm.get("branches") or "") + " " + " ".join(tags) + " "
                   + p["body"][:4000]).lower()
            if args.branch.lower() not in hay:
                continue
        if args.model:
            tags = {str(x).lower() for x in (fm.get("tags") or [])}
            hay = (str(fm.get("model_support") or "") + " " + " ".join(tags) + " "
                   + str(fm.get("title") or "") + " " + p["body"]).lower()
            terms = {t.lower() for t in aliases_for(args.model, aliases)}
            if not any(term in hay for term in terms):
                continue
        score = score_page(p, score_words, aliases, cap_hardware=cap_hardware) if score_words else 0
        if score_words and score == 0:
            continue
        hits.append((score, p))
    metax_first = ("topic", "capability", "pitfall", "recipe")
    branch_query = {"cr1", "0522"} <= {w.lower() for w in words}

    def final_score(score, p):
        t = page_type(p)
        b = TYPE_BOOST.get(t, 0)
        if cjk_query and t in metax_first:
            b += 8  # Chinese questions in this KB are MetaX-first
        if branch_query:
            tags = {str(x).lower() for x in (p["fm"].get("tags") or [])}
            if "branch-split" in tags:
                b += 15  # "cr1 vs 0522" belongs on the branch comparison page, not a subsystem page
        return score + b

    hits.sort(key=lambda x: (-final_score(x[0], x[1]),
                             TYPE_PRIORITY.get(page_type(x[1]), 99),
                             str(x[1]["fm"].get("title", ""))))
    total = len(hits)
    hits = hits[: args.limit]
    if getattr(args, "json", False):
        payload = {
            "total": total,
            "search": {
                "scope": args.scope or "",
                "branch": args.branch or "",
                "model": args.model or "",
                "type": args.type or "",
            },
            "results": [
                {
                    "score": score,
                    "id": p["fm"].get("id"),
                    "type": page_type(p),
                    "title": p["fm"].get("title"),
                    "path": p["path"],
                    "status": p["fm"].get("status"),
                    "knowledge_scope": knowledge_scope_of(p),
                    "tags": p["fm"].get("tags") or [],
                }
                for score, p in hits
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return 0 if hits else 1
    for score, p in hits:
        fm = p["fm"]
        if args.compact:
            print(f"{fm.get('id','?'):<48} {page_type(p):<17} {fm.get('status',''):<20} {p['path']}")
        else:
            print(f"[{score:>2}] {fm.get('id','?')}  ({page_type(p)})")
            print(f"     {fm.get('title','')}")
            print(f"     {p['path']}  status={fm.get('status','-')} tags={','.join(map(str, fm.get('tags', [])[:5]))}")
    if not hits:
        filters = [f"scope={args.scope}" if args.scope else "",
                   f"branch={args.branch}" if args.branch else "",
                   f"model={args.model}" if args.model else "",
                   f"type={args.type}" if args.type else ""]
        print("no matches (" + ", ".join(f for f in filters if f) + ")" if any(filters)
              else "no matches", file=sys.stderr)
        return 1
    if total > len(hits):
        print(f"# showing {len(hits)} of {total} matches; raise --limit to see more", file=sys.stderr)
    return 0


def by_id():
    pages = load_pages()
    table = {}
    for p in pages:
        pid = p["fm"].get("id")
        if pid:
            table[str(pid)] = p
        table[p["path"]] = p
        table[Path(p["path"]).stem] = p
    return table


def print_page(p, body_only=False, as_json=False):
    if as_json:
        print(json.dumps(
            {"path": p["path"], "frontmatter": p["fm"], "body": p["body"]},
            ensure_ascii=False, indent=2, default=str))
        return
    if body_only and not p["body"]:
        print("YAML-only page; showing frontmatter because there is no body.", file=sys.stderr)
        print(yaml.safe_dump(p["fm"], sort_keys=False, allow_unicode=True).rstrip())
        return
    if not body_only:
        print("---")
        print(yaml.safe_dump(p["fm"], sort_keys=False, allow_unicode=True).rstrip())
        print("---")
    if p["body"]:
        print(p["body"].rstrip())


def cmd_get(args):
    table = by_id()
    p = table.get(args.id_or_path)
    if not p:
        print(f"not found: {args.id_or_path}", file=sys.stderr)
        return 1
    linked = []
    if args.follow_sources:
        refs = []
        for key in ("sources", "related", "capability_ids"):
            v = p["fm"].get(key) or []
            if isinstance(v, str):
                v = [v]
            refs.extend(str(x) for x in v)
        seen = {p["fm"].get("id")}
        for lid in refs:
            q = table.get(lid)
            if q and q["fm"].get("id") not in seen:
                seen.add(q["fm"].get("id"))
                linked.append(q)
    if getattr(args, "json", False):
        payload = {
            "path": p["path"],
            "frontmatter": p["fm"],
            "body": p["body"],
            "followed": [
                {"id": q["fm"].get("id"), "path": q["path"], "title": q["fm"].get("title")}
                for q in linked
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2, default=str))
        return 0
    print_page(p, args.body_only)
    for q in linked:
        print(f"\n\n===== {q['fm'].get('id')} ({q['path']}) =====\n")
        print_page(q, body_only=False)
    return 0


def cmd_grep(args):
    base_dirs = [args.only] if args.only else MD_DIRS + YAML_DIRS
    pats = [re.compile(x, re.I) for x in args.patterns]
    any_mode = args.any
    count = 0
    for d in base_dirs:
        base = ROOT / d
        if not base.is_dir():
            continue
        exts = ("*.md", "*.yaml")
        files = []
        for ext in exts:
            files.extend(base.rglob(ext))
        for p in sorted(files):
            text = p.read_text(encoding="utf-8", errors="replace")
            lines = text.splitlines()
            hits = []
            for i, line in enumerate(lines, 1):
                ok = any(r.search(line) for r in pats) if any_mode else all(r.search(line) for r in pats)
                if ok:
                    hits.append((i, line.strip()[:240]))
            if hits:
                print(f"\n{p.relative_to(ROOT)}")
                for i, line in hits[: args.limit]:
                    print(f"  {i}: {line}")
                if len(hits) > args.limit:
                    print(f"  # showing {args.limit} of {len(hits)} matches in this file; raise --limit to see more",
                          file=sys.stderr)
                count += 1
    return 0 if count else 1


def cmd_status(args):
    pages = load_pages()
    types = Counter(page_type(p) for p in pages)
    statuses = Counter(str(p["fm"].get("status", "")) for p in pages if p["fm"].get("status"))
    knowledge_types = {"topic", "capability", "recipe", "pitfall", "hypothesis", "hardware", "mechanism"}
    scopes = Counter(
        knowledge_scope_of(p) or "unset"
        for p in pages if page_type(p) in knowledge_types
    )
    coverage = {}
    for repo in ("metax",):
        cov = ROOT / "data" / f"commit-coverage-{repo}.yaml"
        if cov.is_file():
            d = load_yaml(cov) or {}
            coverage[repo] = {"total_commits": d.get("total_commits"),
                              "date_range": d.get("date_range")}
    latest = max((str(p["fm"].get("verified_at", "")) for p in pages), default="")
    if getattr(args, "json", False):
        print(json.dumps({
            "root": str(ROOT),
            "pages": len(pages),
            "types": dict(sorted(types.items())),
            "statuses": dict(sorted(statuses.items())),
            "knowledge_scopes": dict(sorted(scopes.items())),
            "commit_coverage": coverage,
            "latest_verified_at": latest,
        }, ensure_ascii=False, indent=2, default=str))
        return 0
    print(f"root: {ROOT}")
    print(f"pages: {len(pages)}")
    for k, v in sorted(types.items()):
        print(f"  type {k:<18} {v}")
    print("statuses:")
    for k, v in sorted(statuses.items()):
        print(f"  {k:<22} {v}")
    print("knowledge scopes:")
    for k, v in sorted(scopes.items()):
        print(f"  {k:<22} {v}")
    for repo, d in coverage.items():
        print(f"commit coverage {repo}: {d.get('total_commits')} commits {d.get('date_range')}")
    print(f"latest verified_at: {latest}")
    return 0


def cmd_matrix(args):
    caps = [p for p in load_pages() if page_type(p) == "capability"]
    caps.sort(key=lambda p: (STATUS_ORDER.index(p["fm"].get("status")) if p["fm"].get("status") in STATUS_ORDER else 99,
                             str(p["fm"].get("title", ""))))
    print("| Capability | Status | Scope | Public API | Key constraint |")
    print("|---|---|---|---|---|")
    for p in caps:
        fm = p["fm"]
        api = fm.get("public_api") or []
        if isinstance(api, str):
            api = [api]
        cons = fm.get("constraints") or []
        if isinstance(cons, str):
            cons = [cons]
        esc = lambda s: str(s).replace("|", "\\|").replace("\n", " ")
        scope = knowledge_scope_of(p) or "-"
        print(f"| [{esc(fm.get('title'))}]({p['path']}) | `{fm.get('status')}` | `{scope}` | {esc('; '.join(api[:2]))} | {esc(cons[0] if cons else '')} |")
    return 0


def body_links(p):
    text = p["body"]
    out = []
    for m in re.finditer(r"\[[^\]]*\]\(([^)]+)\)", text):
        target = m.group(1).split("#")[0].strip()
        if not target or "://" in target or target.startswith("mailto:"):
            continue
        out.append(target)
    return out


def resolve_link(p, target):
    if target.startswith("/"):
        return (ROOT / target.lstrip("/")).exists()
    return (ROOT / p["path"]).parent.joinpath(target).resolve().exists()


def cmd_validate(args):
    schemas = load_yaml(ROOT / "data" / "schemas.yaml")
    tags_raw = load_yaml(ROOT / "data" / "tags.yaml") or {}
    valid_tags = set()
    for v in tags_raw.values():
        if isinstance(v, list):
            valid_tags.update(map(str, v))
    try:
        pages = load_pages()
    except ValueError as e:
        print(f"FAIL: 1 error(s)\n - {e}")
        return 1
    errors = []

    def _dup_top_keys(text):
        keys = re.findall(r"^([A-Za-z0-9_.-]+):", text, re.M)
        return sorted({k for k in keys if keys.count(k) > 1})

    for rel in ("data/aliases.yaml", "data/tags.yaml", "data/schemas.yaml", "data/repos.yaml"):
        f = ROOT / rel
        if f.is_file():
            for k in _dup_top_keys(f.read_text(encoding="utf-8")):
                errors.append(f"{rel}: duplicate top-level key {k!r}")
    for p in pages:
        if p["path"].endswith(".yaml"):
            for k in _dup_top_keys((ROOT / p["path"]).read_text(encoding="utf-8")):
                errors.append(f"{p['path']}: duplicate top-level key {k!r}")
        elif p.get("body") and p["path"].endswith(".md"):
            m = re.match(r"^---\s*\n(.*?)\n---", (ROOT / p["path"]).read_text(encoding="utf-8"), re.S)
            if m:
                for k in _dup_top_keys(m.group(1)):
                    errors.append(f"{p['path']}: duplicate frontmatter key {k!r}")
    ids, refs = {}, defaultdict(list)
    for p in pages:
        fm, rel = p["fm"], p["path"]
        t = fm.get("type")
        if t not in schemas:
            errors.append(f"{rel}: unknown type {t!r}")
            continue
        schema = schemas[t]
        for key in schema.get("required", []):
            val = fm.get(key)
            if key == "tests" and val == []:
                continue
            if key not in fm or val in (None, "", []):
                errors.append(f"{rel}: missing required field {key!r}")
        for key in ("id", "title", "type", "status", "confidence", "evidence_level"):
            if key in fm and fm[key] is not None and not isinstance(fm[key], str):
                errors.append(f"{rel}: {key} must be a string, got {type(fm[key]).__name__}")
        constraint = schema.get("constraints", {}) or {}
        for key, allowed in constraint.items():
            if key.endswith("_status"):
                continue
            if key in fm and isinstance(allowed, list) and fm[key] not in allowed:
                errors.append(f"{rel}: {key}={fm[key]!r} not in {allowed}")
        scope_map = fm.get("scope") if isinstance(fm.get("scope"), dict) else {}
        knowledge_scope = fm.get("knowledge_scope") or scope_map.get("knowledge")
        if knowledge_scope not in (None, "") and knowledge_scope not in (
            "common", "metax", "branch", "mixed"
        ):
            errors.append(f"{rel}: invalid knowledge_scope {knowledge_scope!r}")
        if t == "pitfall":
            rc = fm.get("root_cause") or {}
            if not isinstance(rc, dict) or rc.get("status") != "confirmed":
                errors.append(f"{rel}: pitfall root_cause.status must be 'confirmed'")
        if t == "capability" and fm.get("status") not in STATUS_ORDER:
            errors.append(f"{rel}: invalid capability status {fm.get('status')!r}")
        pid = fm.get("id")
        if pid:
            if pid in ids:
                errors.append(f"{rel}: duplicate id {pid!r} also at {ids[pid]}")
            ids[pid] = rel
            pref = ID_PREFIX.get(t)
            if pref and not str(pid).startswith(pref):
                errors.append(f"{rel}: id {pid!r} must start with {pref!r}")
        for tag in fm.get("tags") or []:
            if str(tag) not in valid_tags:
                errors.append(f"{rel}: unknown tag {tag!r}")
        if t in ("capability", "recipe"):
            for key in ("constraints", "limitations"):
                v = fm.get(key) or []
                if isinstance(v, str):
                    v = [v]
                for item in v:
                    if not isinstance(item, str):
                        errors.append(f"{rel}: {key} entry is not a string: {item!r}")
        for key in ("sources", "related", "capability_ids", "hypotheses"):
            v = fm.get(key) or []
            if isinstance(v, str):
                v = [v]
            for r in v:
                # Mapping-form sources ({resource, role}) are external URLs, not page refs.
                if isinstance(r, dict):
                    continue
                refs[str(r)].append(rel)
        for target in body_links(p):
            if not resolve_link(p, target):
                errors.append(f"{rel}: broken relative link {target!r}")
        blob = p["body"] + "\n" + str(fm)
        if "file://" in blob:
            errors.append(f"{rel}: avoid file:// links; use a repo-relative path")
        if re.search(r"\]\(/[^)]*\)", p["body"]):
            errors.append(f"{rel}: avoid absolute local links in body")
    for ref, owners in sorted(refs.items()):
        if ref not in ids:
            errors.append(f"unresolved reference {ref!r} used by {', '.join(owners)}")

    cov_path = ROOT / "data" / "commit-coverage-metax.yaml"
    cov = load_yaml(cov_path) or {}
    total = cov.get("total_commits")
    pc = cov.get("primary_counts") or {}
    if not isinstance(total, int) or sum(int(v) for v in pc.values()) != total:
        errors.append("commit-coverage-metax.yaml: primary_counts do not sum to total_commits")
    ledger = ROOT / "data" / "commit-ledger-metax.tsv"
    corpus = ROOT / "data" / "metax_commits.tsv"
    corpus_hashes = {ln.split("\t", 1)[0] for ln in corpus.read_text().splitlines() if ln}
    led_lines = [ln for ln in ledger.read_text().splitlines() if ln.strip()]
    led_hashes: list[str] = []
    led_rows: list[dict[str, str]] = []
    if led_lines and led_lines[0].split("\t")[:1] == ["hash"]:
        led_rows = list(csv.DictReader(led_lines, delimiter="\t"))
        led_hashes = [str(r.get("hash") or "") for r in led_rows]
        required = {
            "hash", "date", "subject", "url", "primary_topic", "status",
            "pinned", "branches", "change_id", "pinned_twin", "supersession",
        }
        missing = sorted(required - set(led_rows[0] if led_rows else {}))
        if missing:
            errors.append(f"{ledger.name}: missing columns {', '.join(missing)}")
        base_url = str((load_repos().get("metax-sglang") or {}).get("url") or "")
        for r in led_rows:
            h = str(r.get("hash") or "")
            if str(r.get("url") or "") != f"{base_url}/commit/{h}":
                errors.append(f"{ledger.name}: {h[:9]}: url does not match the pinned repo")
                break
            if str(r.get("pinned") or "") not in ("cr1", "0522", "both", "none"):
                errors.append(f"{ledger.name}: {h[:9]}: invalid pinned {r.get('pinned')!r}")
                break
    else:
        led_hashes = [ln.split("\t", 1)[0] for ln in led_lines]
    if isinstance(total, int) and len(led_hashes) != total:
        errors.append(f"{ledger.name}: {len(led_hashes)} rows, expected {total}")
    if len(set(led_hashes)) != len(led_hashes):
        errors.append(f"{ledger.name}: duplicate commit hashes")
    if set(led_hashes) != corpus_hashes:
        errors.append(f"{ledger.name}: hashes do not match {corpus.name}")
    if led_rows:
        pinned = Counter(str(r.get("pinned") or "") for r in led_rows)
        declared = cov.get("pinned_counts") or {}
        if declared:
            declared = {str(k): int(v) for k, v in declared.items()}
            # A declared zero (e.g. no commit reached both pins) is not a missing key.
            if {k: v for k, v in pinned.items() if v} != {k: v for k, v in declared.items() if v}:
                errors.append(
                    f"commit-coverage-metax.yaml: pinned_counts {declared} do not match ledger {dict(pinned)}"
                )
        twins = sum(1 for r in led_rows if str(r.get("pinned_twin") or ""))
        if cov.get("pinned_twins") is not None and int(cov["pinned_twins"]) != twins:
            errors.append(
                f"commit-coverage-metax.yaml: pinned_twins {cov['pinned_twins']} do not match ledger {twins}"
            )
        supersession = sum(1 for r in led_rows if str(r.get("supersession") or ""))
        declared_sup = cov.get("supersession_candidates")
        if declared_sup is not None and int(declared_sup) != supersession:
            errors.append(
                f"commit-coverage-metax.yaml: supersession_candidates {declared_sup} "
                f"do not match ledger {supersession}"
            )

    repos = load_repos()
    repo_cfg = repos.get("metax-sglang") or {}
    checkout = Path(str(repo_cfg.get("checkout") or ""))
    have_checkout = checkout.is_dir()

    def git_hashes(hashes):
        """Return the subset of hashes that resolve to commits, in one git call."""
        hashes = sorted({str(h) for h in hashes if h})
        if not hashes:
            return set()
        r = subprocess.run(["git", "-C", str(checkout), "cat-file",
                            "--batch-check=%(objectname) %(objecttype)"],
                           input="\n".join(hashes) + "\n", capture_output=True, text=True)
        found = set()
        out = r.stdout.splitlines()
        for h, line in zip(hashes, out):
            parts = line.split()
            if len(parts) == 2 and parts[1] == "commit":
                found.add(h)
        return found

    all_hashes = []
    for p in pages:
        t = page_type(p)
        if t == "source-upstream":
            all_hashes.extend(p["fm"].get("commits") or [])
        elif t == "source-metax":
            all_hashes.append(p["fm"].get("commit"))
    existing_hashes = git_hashes(all_hashes) if have_checkout else set()

    for p in pages:
        t, fm = page_type(p), p["fm"]
        if t == "source-upstream":
            if fm.get("repo") != "metax-sglang":
                errors.append(f"{p['path']}: source-upstream repo must be metax-sglang")
                continue
            if str(fm.get("head_commit")) != str(repo_cfg.get("commit")):
                errors.append(f"{p['path']}: head_commit != metax-sglang pin")
            if str(fm.get("repo_url")) != str(repo_cfg.get("url")):
                errors.append(f"{p['path']}: repo_url != metax-sglang url")
            expected = [f"{repo_cfg.get('url')}/commit/{h}" for h in (fm.get("commits") or [])]
            if list(fm.get("commit_urls") or []) != expected:
                errors.append(f"{p['path']}: commit_urls must mirror commits")
            if have_checkout:
                for h in fm.get("commits") or []:
                    hs = str(h)
                    if not re.fullmatch(r"[0-9a-f]{7,40}", hs):
                        errors.append(f"{p['path']}: bad commit hash {h!r}")
                    elif hs not in existing_hashes:
                        errors.append(f"{p['path']}: commit {h} not found in metax-sglang")
        elif t == "source-metax":
            if str(fm.get("commit_url")) != pin_url("metax-sglang"):
                errors.append(f"{p['path']}: commit_url != metax-sglang pin")
            if str(fm.get("head_commit")) != str(repo_cfg.get("commit")):
                errors.append(f"{p['path']}: head_commit != metax-sglang pin")
            if have_checkout:
                for h in (fm.get("commit"),):
                    if h and str(h) not in existing_hashes:
                        errors.append(f"{p['path']}: engine commit {h} not found")

    for d in MD_DIRS:
        disk = {
            q.relative_to(ROOT).as_posix()
            for q in (ROOT / d).rglob("*.md")
            if q.name != INDEX_NAME
        }
        loaded = {q["path"] for q in pages if q["path"].startswith(d + "/")}
        for missing in sorted(disk - loaded):
            errors.append(f"{missing}: Markdown file did not load (frontmatter missing/invalid)")

    path_re = re.compile(
        r"(?<![\w/.-])((?:python/sglang/|srt/|kernels/|rust/|docs/|test/|scripts/|benchmark/|sgl-kernel/)"
        r"[A-Za-z0-9_./-]+\.(?:py|md|cu|cuh|cc|h|yaml|yml|sh|txt)):(\d+)(?:-(\d+))?")
    line_cache = {}
    if have_checkout:
        wt0522 = Path(str((repo_cfg.get("companion") or {}).get("checkout") or ""))

        def resolve_source(rel):
            cands = [checkout / rel, checkout / "python" / "sglang" / rel,
                     checkout / "python" / rel, checkout / "sgl-kernel" / rel]
            for c in cands:
                if c.is_file():
                    return c
            if wt0522.is_dir():
                c0522 = [wt0522 / rel, wt0522 / "python" / "sglang" / rel,
                         wt0522 / "python" / rel, wt0522 / "sgl-kernel" / rel]
                for c in c0522:
                    if c.is_file():
                        return c
            for cand_rel in (rel, f"python/sglang/{rel}", f"python/{rel}", f"sgl-kernel/{rel}"):
                key = "exists:" + cand_rel
                ok = line_cache.get(key)
                if ok is None:
                    ok = subprocess.run(
                        ["git", "-C", str(checkout), "cat-file", "-e",
                         f"origin/release/v0.5.22:{cand_rel}"],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
                    line_cache[key] = ok
                if ok:
                    return ("git0522", cand_rel)
            return None

        def git0522_lines(rel):
            key = "git0522:" + rel
            n = line_cache.get(key)
            if n is None:
                r = subprocess.run(["git", "-C", str(checkout), "show",
                                    f"origin/release/v0.5.22:{rel}"],
                                   capture_output=True, text=True)
                n = len(r.stdout.splitlines()) if r.returncode == 0 else 0
                line_cache[key] = n
            return n
        for p in pages:
            # Generic pages cite upstream vLLM/SGLang pins, not the MetaX fork tip.
            if p["path"].startswith("knowledge/generic/"):
                continue
            text = p["body"] + "\n" + "\n".join(
                str(v) for k, v in p["fm"].items() if k not in ("sources", "related", "commit_refs"))
            for m in path_re.finditer(text):
                rel, a, b = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
                f = resolve_source(rel)
                if f is None:
                    errors.append(f"{p['path']}: reference to missing file {rel}")
                    continue
                if isinstance(f, tuple):
                    n = git0522_lines(f[1])
                else:
                    n = line_cache.get(str(f))
                    if n is None:
                        n = sum(1 for _ in open(f, errors="ignore"))
                        line_cache[str(f)] = n
                if a < 1 or b > n or a > b:
                    errors.append(f"{p['path']}: line reference out of bounds/inverted {rel}:{a}-{b} "
                                  f"(file has {n} lines)")
        by_name = defaultdict(list)
        for base in (checkout / "python" / "sglang", checkout / "sgl-kernel" / "python"):
            if base.is_dir():
                for f in base.rglob("*.py"):
                    by_name[f.name].append(f)
        bare_re = re.compile(r"(?<![\w/.-])([A-Za-z0-9_][A-Za-z0-9_.-]*\.py):(\d+)(?:-(\d+))?")
        bare_cache = {}
        for p in pages:
            if p["path"].startswith("knowledge/generic/"):
                continue
            for m in bare_re.finditer(p["body"]):
                name, a, b = m.group(1), int(m.group(2)), int(m.group(3) or m.group(2))
                cands = by_name.get(name, [])
                if not cands:
                    continue
                limits = []
                for f in cands:
                    n = bare_cache.get(str(f))
                    if n is None:
                        n = sum(1 for _ in open(f, errors="ignore"))
                        bare_cache[str(f)] = n
                    limits.append(n)
                if a < 1 or b > max(limits) or a > b:
                    errors.append(f"{p['path']}: line reference out of bounds/inverted {name}:{a}-{b} "
                                  f"(max candidate has {max(limits)} lines)")
        symbols = set()
        cap_apis = []
        for p in pages:
            if page_type(p) != "capability":
                continue
            apis = p["fm"].get("public_api") or []
            if isinstance(apis, str):
                apis = [apis]
            cap_apis.append((p, apis))
            for api in apis:
                s = str(api)
                for fl in re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", s):
                    symbols.update((fl, fl[2:].replace("-", "_")))
                symbols.update(re.findall(r"\b((?:SGLANG|MX)_[A-Z0-9_]+)", s))
        found_symbols = set()
        if symbols:
            r = subprocess.run(["git", "-C", str(checkout), "grep", "-F", "-o", "-f", "-", "--",
                                "python/sglang", "rust"],
                               input="\n".join(sorted(symbols)) + "\n",
                               capture_output=True, text=True)
            for line in r.stdout.splitlines():
                found_symbols.add(line.rsplit(":", 1)[-1])
        for p, apis in cap_apis:
            for api in apis:
                s = str(api)
                for fl in re.findall(r"(?<![\w-])(--[a-z0-9][a-z0-9-]*)", s):
                    if not any(v in found_symbols for v in (fl, fl[2:].replace("-", "_"))):
                        errors.append(f"{p['path']}: public flag {fl} not found in fork sources")
                for ev in re.findall(r"\b((?:SGLANG|MX)_[A-Z0-9_]+)", s):
                    if ev not in found_symbols:
                        errors.append(f"{p['path']}: public env {ev} not found in fork sources")
    else:
        print("WARN: metax-sglang checkout not found; commit/path checks skipped", file=sys.stderr)

    prov_meta = load_source_meta()
    commit_url_re = re.compile(r"https://github\.com/[^/\s]+/[^/\s]+/commit/[0-9a-f]{7,40}")
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    for name, cfg in repos.items():
        if str(cfg.get("commit")) not in readme_text:
            errors.append(f"README.md: missing {name} pin {cfg.get('commit')}")
        comp = cfg.get("companion") or {}
        if comp.get("commit") and str(comp["commit"]) not in readme_text:
            errors.append(f"README.md: missing {name} companion pin {comp['commit']}")

    def known_commit_url(u):
        for cfg in repos.values():
            prefix = str(cfg.get("url")) + "/commit/"
            if u.startswith(prefix) and re.fullmatch(r"[0-9a-f]{7,40}", u[len(prefix):]):
                return True
        return False

    pin_urls_all = {pin_url(r) for r in repos}

    def check_ref_urls(path, urls):
        for u in urls:
            if not known_commit_url(u):
                errors.append(f"{path}: unknown commit URL {u}")
            elif u not in pin_urls_all and lookup_hash(u) is None:
                errors.append(f"{path}: commit URL not in ledger: {u}")

    for p in pages:
        t, fm = page_type(p), p["fm"]
        if t not in ("topic", "capability", "recipe", "pitfall", "hypothesis", "hardware"):
            continue
        expected_pinned = set(pinned_urls_for(p, prov_meta))
        expected_corpus = set(corpus_urls_for(p, prov_meta))
        if t in ("topic", "hardware"):
            m = re.search(re.escape(START) + r"(.*?)" + re.escape(END), p["body"], re.S)
            if not m:
                errors.append(f"{p['path']}: missing commit-provenance footer")
                continue
            text = m.group(1)
            pinned_part, _, corpus_part = text.partition("Corpus history")
            found_pinned = set(commit_url_re.findall(pinned_part))
            found_corpus = set(commit_url_re.findall(corpus_part))
        else:
            c_refs = fm.get("commit_refs")
            c_pin = fm.get("commit_refs_pinned")
            c_corpus = fm.get("commit_refs_corpus")
            if not isinstance(c_refs, list) or not c_refs:
                errors.append(f"{p['path']}: missing commit_refs")
                continue
            if not isinstance(c_pin, list) or not isinstance(c_corpus, list):
                errors.append(f"{p['path']}: missing commit_refs_pinned/commit_refs_corpus")
                continue
            found_pinned = {str(x) for x in c_pin}
            found_corpus = {str(x) for x in c_corpus}
            union = {str(x) for x in c_refs}
            if union != found_pinned | found_corpus:
                errors.append(f"{p['path']}: commit_refs != pinned | corpus")
            if found_pinned & found_corpus:
                errors.append(f"{p['path']}: pinned/corpus commit refs overlap")
        if found_pinned != expected_pinned:
            errors.append(
                f"{p['path']}: pinned refs mismatch (missing {len(expected_pinned - found_pinned)}, "
                f"extra {len(found_pinned - expected_pinned)})")
        if found_corpus != expected_corpus:
            errors.append(
                f"{p['path']}: corpus refs mismatch (missing {len(expected_corpus - found_corpus)}, "
                f"extra {len(found_corpus - expected_corpus)})")
        check_ref_urls(p["path"], found_pinned | found_corpus)

    for name, content in sorted(render_indices(write_to_disk=False).items()):
        path = ROOT / "queries" / name
        if not path.is_file() or path.read_text() != content:
            errors.append(f"queries/{name}: stale generated index; run `python3 scripts/kb.py index`")
    if errors:
        print(f"FAIL: {len(errors)} error(s)")
        for e in errors:
            print(" -", e)
        return 1
    print(f"OK: {len(pages)} pages, {len(ids)} ids, {len(valid_tags)} tags, 0 errors")
    return 0


def render_indices(write_to_disk=True):
    pages = load_pages()
    bytype = defaultdict(list)
    for p in pages:
        bytype[page_type(p)].append(p)
    qdir = ROOT / "queries"
    if write_to_disk:
        qdir.mkdir(exist_ok=True)
    rendered = {}

    def link(p):
        return f"../{p['path']}"

    def write(name, title, header, rows):
        ncols = header.count("|") - 1
        lines = [f"# {title}", "", "> Auto-generated by `python3 scripts/kb.py index`. Do not edit.", "", header, "|" + "---|" * ncols]
        lines.extend(rows)
        content = "\n".join(lines) + "\n"
        rendered[name] = content
        if write_to_disk:
            (qdir / name).write_text(content)

    def esc(v):
        """Escape Markdown table cell separators."""
        return str(v).replace("|", "\\|")

    def clip(v, n=80):
        """Truncate a cell with an ellipsis so readers know it was cut."""
        s = str(v)
        return esc(s if len(s) <= n else s[: n - 1].rstrip() + "…")

    rows = []
    for p in sorted(bytype["topic"], key=lambda x: str(x["fm"].get("title"))):
        fm = p["fm"]
        rows.append(f"| [{esc(fm.get('title'))}]({link(p)}) | `{fm.get('id')}` | {esc(', '.join(map(str, fm.get('tags', [])[:4])))} | {fm.get('confidence')} |")
    write("by-topic.md", "Topics", "| Topic | ID | Tags | Confidence |", rows)

    rows = []
    for p in sorted(bytype["capability"], key=lambda x: (STATUS_ORDER.index(x["fm"].get("status")) if x["fm"].get("status") in STATUS_ORDER else 99, str(x["fm"].get("title")))):
        fm = p["fm"]
        api = fm.get("public_api") or []
        if isinstance(api, str):
            api = [api]
        rows.append(f"| [{esc(fm.get('title'))}]({link(p)}) | `{fm.get('status')}` | {esc(', '.join(map(str, api[:2])))} | `{fm.get('id')}` |")
    write("by-capability.md", "Capabilities", "| Capability | Status | Public API | ID |", rows)

    rows = []
    for p in sorted(bytype["capability"], key=lambda x: str(x["fm"].get("title"))):
        fm = p["fm"]
        api = fm.get("public_api") or []
        if isinstance(api, str):
            api = [api]
        if not api or all(str(x).strip().lower().startswith("none") for x in api):
            continue
        rows.append(f"| [{esc(fm.get('title'))}]({link(p)}) | `{fm.get('status')}` | {esc(', '.join(map(str, api[:3])))} | {fm.get('id')} |")
    write("by-interface.md", "Public interfaces", "| Capability | Status | Public API | ID |", rows)

    rows = []
    for p in sorted(bytype["recipe"], key=lambda x: str(x["fm"].get("title"))):
        fm = p["fm"]
        rows.append(f"| [{esc(fm.get('title'))}]({link(p)}) | `{fm.get('status')}` | {fm.get('verified_at')} | `{fm.get('id')}` |")
    write("by-recipe.md", "Recipes", "| Recipe | Status | Verified | ID |", rows)

    rows = []
    for p in sorted(bytype["pitfall"], key=lambda x: str(x["fm"].get("title"))):
        fm = p["fm"]
        rows.append(f"| [{esc(fm.get('title'))}]({link(p)}) | {clip(fm.get('symptom',''))} | `{fm.get('id')}` | {fm.get('verified_at')} |")
    write("by-symptom.md", "Pitfalls by symptom", "| Pitfall | Symptom | ID | Verified |", rows)

    rows = []
    for p in sorted(bytype["source-upstream"], key=lambda x: (str(x["fm"].get("repo")), str(x["fm"].get("title")))):
        fm = p["fm"]
        rows.append(f"| [{esc(fm.get('title'))}]({link(p)}) | {esc(fm.get('repo'))} | {fm.get('commit_count')} | {esc(fm.get('date_range'))} |")
    write("by-upstream.md", "Commit corpora（提交语料）", "| Source | Repo | Commits | Date range |", rows)

    rows = []
    for p in sorted(bytype["hypothesis"], key=lambda x: str(x["fm"].get("title"))):
        fm = p["fm"]
        rows.append(f"| [{esc(fm.get('title'))}]({link(p)}) | `{fm.get('status')}` | {clip(fm.get('phenomenon',''))} | `{fm.get('id')}` |")
    write("by-hypothesis.md", "Unverified hypotheses", "| Hypothesis | Status | Phenomenon | ID |", rows)
    if write_to_disk:
        print(f"wrote {len(list(qdir.glob('*.md')))} query pages")
    return rendered


def cmd_index(args):
    render_indices()
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("query")
    q.add_argument("words", nargs="*")
    q.add_argument("--type")
    q.add_argument("--tag")
    q.add_argument("--status")
    q.add_argument("--confidence")
    q.add_argument("--repo",
                   help="filter by repo (org prefix optional); MetaX capability/recipe/"
                        "pitfall/hypothesis records are implicit metax-sglang; topic pages are excluded")
    q.add_argument("--hardware")
    q.add_argument("--branch", help="filter by release branch token, e.g. cr1, v0522, v0519")
    q.add_argument("--model", help="filter by model name/tag, e.g. Kimi-K3, DeepSeek-V4.1")
    q.add_argument(
        "--scope",
        choices=("common", "metax", "branch", "mixed"),
        help="filter by knowledge scope: common (upstream SGLang), metax (MACA-specific), "
        "branch (cr1 vs 0522), mixed (a page covering both)",
    )
    q.add_argument("--limit", type=int, default=10)
    q.add_argument("--compact", action="store_true")
    q.add_argument("--json", action="store_true", help="emit structured JSON")
    q.set_defaults(func=cmd_query)

    g = sub.add_parser("get")
    g.add_argument("id_or_path")
    g.add_argument("--follow-sources", action="store_true")
    g.add_argument("--body-only", action="store_true",
                   help="print only the Markdown body; YAML-only pages print frontmatter with a warning")
    g.add_argument("--json", action="store_true", help="emit structured JSON")
    g.set_defaults(func=cmd_get)

    gr = sub.add_parser("grep")
    gr.add_argument("patterns", nargs="+")
    gr.add_argument("--only")
    gr.add_argument("--any", action="store_true")
    gr.add_argument("--limit", type=int, default=20)
    gr.set_defaults(func=cmd_grep)

    st = sub.add_parser("status")
    st.add_argument("--json", action="store_true", help="emit structured JSON")
    st.set_defaults(func=cmd_status)

    mx = sub.add_parser("matrix")
    mx.set_defaults(func=cmd_matrix)

    va = sub.add_parser("validate")
    va.set_defaults(func=cmd_validate)

    ix = sub.add_parser("index")
    ix.set_defaults(func=cmd_index)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
