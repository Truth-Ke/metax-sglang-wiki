"""Shared commit-provenance helpers for the wiki generator and validator."""
from __future__ import annotations

import os
import re
from pathlib import Path

from _kb_root import ROOT
from _ledger import classify_url, lookup_hash
from _yaml_compat import yaml

CANON = ["metax-sglang"]
DISPLAY = {"metax-sglang": "MetaX SGLang"}
START = "<!-- commit-provenance:start -->"
END = "<!-- commit-provenance:end -->"
FM_RE = re.compile(r"^---\s*\r?\n(.*?)\r?\n---\s*\r?\n?", re.DOTALL)


def load_repos():
    with open(ROOT / "data" / "repos.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def pin_url(repo: str) -> str:
    r = load_repos()[repo]
    return f"{r['url']}/commit/{r['commit']}"


def commit_url(repo: str, h: str) -> str:
    return f"{load_repos()[repo]['url']}/commit/{h}"


def parse_fm(text: str):
    m = FM_RE.match(text)
    if not m:
        return None, text
    try:
        fm = yaml.safe_load(m.group(1))
    except Exception:
        return None, text
    return (fm if isinstance(fm, dict) else None), text[m.end():]


def load_source_meta():
    """id -> {type, repo, urls, doc_url, path} for every sources/ page."""
    meta = {}
    for sub in ("metax", "docs"):
        base = ROOT / "sources" / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*.md")):
            fm, _ = parse_fm(p.read_text(encoding="utf-8", errors="replace"))
            if not fm or not fm.get("id"):
                continue
            t = fm.get("type")
            info = {"type": t, "path": p.relative_to(ROOT).as_posix(),
                    "title": str(fm.get("title") or p.stem)}
            if t == "source-upstream":
                repo = fm.get("repo")
                info["repo"] = repo
                info["urls"] = [commit_url(repo, str(h)) for h in (fm.get("commits") or [])]
            elif t == "source-metax":
                info["repo"] = "metax-sglang"
                info["urls"] = [pin_url("metax-sglang")]
            elif t == "source-doc":
                info["doc_url"] = fm.get("url")
                info["local_path"] = fm.get("local_path")
            meta[str(fm["id"])] = info
    return meta


def _sources(fm):
    src = fm.get("sources") or []
    return [src] if isinstance(src, str) else [str(x) for x in src]


def repos_for(fm, meta):
    """Repos whose evidence this page uses; metaX sglang is always the KB snapshot."""
    repos = {"metax-sglang"}
    docs = []
    for sid in _sources(fm):
        info = meta.get(sid)
        if not info:
            continue
        if info["type"] == "source-upstream":
            repos.add(info["repo"])
        elif info["type"] == "source-doc":
            docs.append(info)
    return [r for r in CANON if r in repos], docs


def commit_urls_for(fm, meta):
    repos, _ = repos_for(fm, meta)
    urls = [pin_url(r) for r in repos]
    for sid in _sources(fm):
        info = meta.get(sid)
        if info and info["type"] == "source-upstream":
            urls.extend(info.get("urls") or [])
    seen, out = set(), []
    for u in urls:
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


COMMIT_URL_RE = re.compile(r"https?://[^\s)\]\"'<>]+/commit/([0-9a-f]{7,40})")
BARE_HASH_RE = re.compile(r"(?<![0-9A-Za-z_])[0-9a-f]{9,40}(?![0-9A-Za-z_])")
PROVENANCE_KEYS = ("commit_refs", "commit_refs_pinned", "commit_refs_corpus")


def _explicit_hashes(page, meta):
    """Commit hashes the page itself cites, in order, excluding generated refs."""
    fm = page["fm"]
    if page.get("body"):
        text = page["body"].split(START, 1)[0]
    else:
        clean = {k: v for k, v in fm.items() if k not in PROVENANCE_KEYS}
        text = yaml.safe_dump(clean, allow_unicode=True, sort_keys=False)
    seen, out = set(), []

    def add(h):
        row = lookup_hash(h)
        resolved = str(row["hash"]) if row else h
        if resolved not in seen:
            seen.add(resolved)
            out.append(resolved)

    for h in COMMIT_URL_RE.findall(text):
        add(h)
    for h in BARE_HASH_RE.findall(text):
        if lookup_hash(h):
            add(h)
    return out


def _url_for_hash(h, meta):
    for info in meta.values():
        if info.get("repo") and info.get("urls"):
            base = next((u.rsplit("/commit/", 1)[0] for u in info["urls"]
                         if u.endswith("/commit/" + h)), None)
            if base:
                return f"{base}/commit/{h}"
    repo = load_repos().get("metax-sglang") or {}
    return f"{repo.get('url')}/commit/{h}"


def _split_explicit(page, meta):
    pinned, corpus = [], []
    for h in _explicit_hashes(page, meta):
        url = _url_for_hash(h, meta)
        kind = classify_url(url)
        (pinned if kind == "pinned" else corpus).append(url)
    return pinned, corpus


def pinned_urls_for(page, meta):
    """Pin URLs plus pinned commits the page explicitly cites."""
    repos, _ = repos_for(page["fm"], meta)
    urls = [pin_url(r) for r in repos]
    pinned, _ = _split_explicit(page, meta)
    urls.extend(pinned)
    return list(dict.fromkeys(urls))


def corpus_urls_for(page, meta):
    """Historical commits the page cites; never includes current-state evidence."""
    _, corpus = _split_explicit(page, meta)
    pin_set = set(pinned_urls_for(page, meta))
    return [u for u in dict.fromkeys(corpus) if u not in pin_set]


def _ledger_label(url):
    row = lookup_hash(url)
    if row is None:
        return "not in ledger"
    bits = [str(row.get("branches") or ""), str(row.get("date") or "")]
    return ", ".join(b for b in bits if b)


def _link(url, short_chars=9):
    return f"[`{url.rsplit('/', 1)[-1][:short_chars]}`]({url})"


def _source_links(page, meta):
    links = []
    for sid in _sources(page["fm"]):
        info = meta.get(sid)
        if not info:
            continue
        rel = os.path.relpath(ROOT / info["path"], (ROOT / page["path"]).parent)
        parts = Path(info["path"]).parts
        label = Path(info["path"]).stem
        if "upstream" in parts:
            label = f"{parts[2]}/{label}"
        elif "metax" in parts:
            label = f"metax/{label}"
        links.append((label, rel))
    return links


def render_footer(page, meta):
    fm = page["fm"]
    repos, docs = repos_for(fm, meta)
    pinned = pinned_urls_for(page, meta)
    corpus = corpus_urls_for(page, meta)
    pin_urls = {pin_url(r) for r in repos}
    pinned_commits = [u for u in pinned if u not in pin_urls]
    lines = [START, "## Commit provenance", "",
             "Pinned evidence (current-state; these pins and commits are reachable from them):", ""]
    for r in repos:
        info = load_repos()[r]
        short = str(info["commit"])[:8]
        label = "KB snapshot" if r == "metax-sglang" else "corpus snapshot"
        lines.append(f"- **{DISPLAY[r]}** @ [`{short}`]({pin_url(r)}) ({info['date']}) — {label}")
    if pinned_commits:
        lines.append("- Pinned commits cited by this page:")
        for u in pinned_commits:
            lines.append(f"  - {_link(u)} — {_ledger_label(u)}")
    if corpus:
        lines += ["", "Corpus history (not current-state evidence; kept for traceability):", ""]
        for u in corpus:
            lines.append(f"- {_link(u)} — {_ledger_label(u)}")
    for info in docs:
        target = info.get("local_path") or info.get("doc_url")
        if not target:
            continue
        if target.startswith(("http://", "https://")):
            link = target
        else:
            link = os.path.relpath(ROOT / target, (ROOT / page["path"]).parent)
        lines.append(f"- **{info.get('title', 'Hardware/doc source')}** — [{target}]({link})")
    links = _source_links(page, meta)
    if links:
        lines.append("- Source pages: " + ", ".join(f"[{n}]({p})" for n, p in links))
    lines.append(END)
    return "\n".join(lines) + "\n"


def _yaml_url_block(key, urls):
    if not urls:
        return f"{key}: []"
    return f"{key}:\n" + "\n".join(f"- {u}" for u in urls)


def render_yaml_refs(page, meta):
    pinned = pinned_urls_for(page, meta)
    corpus = corpus_urls_for(page, meta)
    union = pinned + corpus
    return "\n".join((
        _yaml_url_block("commit_refs", union),
        _yaml_url_block("commit_refs_pinned", pinned),
        _yaml_url_block("commit_refs_corpus", corpus),
    )) + "\n"


def splice_footer(text: str, footer: str) -> str:
    if START in text and END in text:
        return re.sub(re.escape(START) + r".*?" + re.escape(END) + r"\s*", footer,
                      text, flags=re.DOTALL)
    return text.rstrip() + "\n\n" + footer


def drop_top_key(fm_text: str, key: str) -> str:
    out, skipping = [], False
    for line in fm_text.splitlines():
        if re.match(rf"^{re.escape(key)}:", line):
            skipping = True
            continue
        if skipping:
            if line.startswith((" ", "\t", "- ")) or not line.strip():
                continue
            skipping = False
        out.append(line)
    return "\n".join(out)


def set_fm_block(text: str, key: str, block: str) -> str:
    """Insert or replace a top-level YAML block in a Markdown frontmatter."""
    m = FM_RE.match(text)
    if not m:
        raise ValueError("no frontmatter")
    fm_text = drop_top_key(m.group(1), key).rstrip()
    fm_text = fm_text + "\n" + block.rstrip()
    return "---\n" + fm_text + "\n---\n" + text[m.end():]


def append_yaml_key(text: str, key: str, block: str) -> str:
    text = drop_top_key(text, key).rstrip()
    return text + "\n" + block


def append_yaml_keys(text: str, keys, block: str) -> str:
    for key in keys:
        text = drop_top_key(text, key).rstrip()
    return text + "\n" + block
