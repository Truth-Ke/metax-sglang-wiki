#!/usr/bin/env python3
"""Add/update pinned commit URLs on every knowledge page.

Markdown knowledge pages get a `## Commit provenance` footer with clickable links;
YAML pages get a `commit_refs:` list. Source pages get `repo_url`/`head_commit`
and, for upstream sources, `commit_urls` mirroring the representative commits.

Idempotent: run after changing `data/repos.yaml` or adding a page.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _kb_root import ROOT  # noqa: E402
from _provenance import (  # noqa: E402
    append_yaml_keys,
    load_repos,
    load_source_meta,
    parse_fm,
    render_footer,
    render_yaml_refs,
    set_fm_block,
    splice_footer,
)
from kb import load_pages, page_type  # noqa: E402

KNOWLEDGE = {"topic", "capability", "recipe", "pitfall", "hypothesis", "hardware"}
MARKDOWN = {"topic", "hardware"}


def update_source_page(page, text, repos):
    fm = page["fm"]
    t = page_type(page)
    if t == "source-upstream":
        repo = fm["repo"]
        r = repos[repo]
        text = set_fm_block(text, "repo_url", f"repo_url: {r['url']}")
        text = set_fm_block(text, "head_commit", f"head_commit: '{r['commit']}'")
        urls = [f"{r['url']}/commit/{h}" for h in (fm.get("commits") or [])]
        block = "commit_urls:\n" + "\n".join(f"  - {u}" for u in urls)
        text = set_fm_block(text, "commit_urls", block)
    elif t == "source-metax":
        r = repos["metax-sglang"]
        text = set_fm_block(text, "repo_url", f"repo_url: {r['url']}")
        text = set_fm_block(text, "head_commit", f"head_commit: '{r['commit']}'")
        text = set_fm_block(text, "commit_url", f"commit_url: {r['url']}/commit/{r['commit']}")
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="report stale/missing refs without writing")
    args = ap.parse_args()

    repos = load_repos()
    meta = load_source_meta()
    pages = load_pages()
    changed = []
    for page in pages:
        t = page_type(page)
        path = ROOT / page["path"]
        text = path.read_text(encoding="utf-8")
        if t in ("source-upstream", "source-metax"):
            new = update_source_page(page, text, repos)
        elif t in KNOWLEDGE:
            if t in MARKDOWN:
                new = splice_footer(text, render_footer(page, meta))
            else:
                new = append_yaml_keys(
                    text, ("commit_refs", "commit_refs_pinned", "commit_refs_corpus"),
                    render_yaml_refs(page, meta))
        else:
            continue
        if new != text:
            changed.append(page["path"])
            if not args.check:
                path.write_text(new, encoding="utf-8")
    if args.check:
        for p in changed:
            print(f"stale: {p}")
        print(f"{len(changed)} page(s) need commit refs")
        return 1 if changed else 0
    print(f"updated {len(changed)} page(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
