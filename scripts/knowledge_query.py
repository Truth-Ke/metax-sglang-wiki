#!/usr/bin/env python3
"""Query the prepared MetaXWiki knowledge index (cannbot-compatible CLI)."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _knowledge_core import (  # noqa: E402
    BILINGUAL_SEARCH_SCHEMA,
    BRANCHES,
    DISCOVERY_SCHEMA,
    DOMAINS,
    KnowledgeError,
    LIFECYCLES,
    PLATFORMS,
    SEARCH_SCHEMA,
    default_platform_from_config,
    find_root,
    load_index_cards,
    read_index_meta,
    score_text,
    verify_index,
)


def fail(kind: str, message: str) -> int:
    payload = {"error_kind": kind, "message": message}
    text = json.dumps(payload, ensure_ascii=False)
    print(text)
    print(text, file=sys.stderr)
    return 2


def split_global(argv: list[str]) -> tuple[str | None, list[str]]:
    root = None
    out = []
    i = 0
    while i < len(argv):
        if argv[i] == "--knowledge-root" and i + 1 < len(argv):
            root = argv[i + 1]
            i += 2
            continue
        if argv[i].startswith("--knowledge-root="):
            root = argv[i].split("=", 1)[1]
            i += 1
            continue
        out.append(argv[i])
        i += 1
    return root, out


def index_block(meta: dict) -> dict:
    return {
        "schema_version": meta.get("schema_version"),
        "index_version": int(meta.get("index_version", 0)),
        "content_fingerprint": meta.get("content_fingerprint"),
        "card_count": int(meta.get("card_count", 0)),
    }


def card_match(card: dict, args) -> bool:
    if args.domain and card["domain"] != args.domain:
        return False
    if args.technology and card["technology"] != args.technology:
        return False
    if args.type and card["profile"] != args.type:
        return False
    if args.status != "all" and card["status"] != args.status:
        return False
    if args.tag:
        have = set(card["tags"])
        if not set(args.tag).issubset(have):
            return False
    if args.task:
        want = args.task if args.task.startswith("task.") else f"task.{args.task}"
        if want not in card["tags"]:
            return False
    if args.platform:
        cards_plats = set(card["platforms"])
        for p in args.platform:
            if "agnostic" not in cards_plats and p not in cards_plats:
                return False
    if args.branch and card["branches"]:
        have = set(card["branches"])
        if not set(args.branch).issubset(have):
            return False
    if args.source_technology or args.target_technology:
        # Not registered in this domain; explicit no-op keeps the flag contract.
        pass
    return True


def run_search(cards: list[dict], args, meta: dict) -> list[dict]:
    results = []
    for card in cards:
        if not card_match(card, args):
            continue
        score = score_text(card, args.query, args.match == "literal")
        if score <= 0:
            continue
        results.append((score, card))
    results.sort(key=lambda x: (-x[0], x[1]["path"]))
    return results


def hit(card: dict, rank: int, score: float, extra: dict | None = None) -> dict:
    out = {
        "rank": rank,
        "score": score,
        "path": card["path"],
        "local_path": card["local_path"],
        "title": card["title"],
        "description": card["description"],
        "domain": card["domain"],
        "technology": card["technology"],
        "type": card["type"],
        "profile": card["profile"],
        "status": card["status"],
        "trust_tier": "unverified",
        "platforms": card["platforms"],
        "branches": card["branches"],
        "tags": card["tags"],
        "sources": card["sources"][:2],
        "card_sha256": card["card_sha256"],
        "line_count": card["line_count"],
    }
    if extra:
        out.update(extra)
    return out


def request_fingerprint(args) -> str:
    payload = {
        "query": args.query,
        "alt_query": args.alt_query,
        "domain": args.domain,
        "technology": args.technology,
        "type": args.type,
        "task": args.task,
        "tag": args.tag or [],
        "platform": args.platform or [],
        "branch": args.branch or [],
        "status": args.status,
        "match": args.match,
        "k": args.k,
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def discover(root: Path) -> dict:
    meta = verify_index(root, level="full")
    cards = load_index_cards(root)
    domains: dict[str, int] = {}
    technologies: dict[str, int] = {}
    types: dict[str, int] = {}
    profiles: dict[str, int] = {}
    statuses: dict[str, int] = {}
    for c in cards:
        domains[c["domain"]] = domains.get(c["domain"], 0) + 1
        technologies[c["technology"]] = technologies.get(c["technology"], 0) + 1
        types[c["type"]] = types.get(c["type"], 0) + 1
        profiles[c["profile"]] = profiles.get(c["profile"], 0) + 1
        statuses[c["status"]] = statuses.get(c["status"], 0) + 1
    return {
        "schema_version": DISCOVERY_SCHEMA,
        "root": str(root),
        "cards": len(cards),
        "domains": dict(sorted(domains.items())),
        "technologies": dict(sorted(technologies.items())),
        "types": dict(sorted(types.items())),
        "profiles": dict(sorted(profiles.items())),
        "statuses": dict(sorted(statuses.items())),
        "index": index_block(meta),
    }


def search(root: Path, args) -> dict:
    meta = verify_index(root, level="full")
    cards = load_index_cards(root)
    base = run_search(cards, args, meta)
    if not args.alt_query:
        results = [hit(c, i + 1, s) for i, (s, c) in enumerate(base[: args.k])]
        return {
            "schema_version": SEARCH_SCHEMA,
            "request_sha256": request_fingerprint(args),
            "query": args.query,
            "match": args.match,
            "count": len(results),
            "results": results,
            "index": index_block(meta),
        }
    alt = argparse.Namespace(**vars(args))
    alt.query = args.alt_query
    alt.alt_query = None
    alt_results = run_search(cards, alt, meta)
    merged = []
    seen = set()
    for i in range(max(len(base), len(alt_results))):
        for leg, arr in (("original", base), ("alt", alt_results)):
            if i < len(arr):
                score, card = arr[i]
                if card["path"] in seen:
                    continue
                seen.add(card["path"])
                merged.append(
                    (
                        card,
                        score,
                        {
                            "bilingual": {
                                "original_rank": i + 1 if leg == "original" else None,
                                "alt_rank": i + 1 if leg == "alt" else None,
                                "score_leg": leg,
                                "original_score": score if leg == "original" else None,
                                "alt_score": score if leg == "alt" else None,
                            }
                        },
                    )
                )
    results = [hit(c, i + 1, s, extra) for i, (c, s, extra) in enumerate(merged[: args.k])]
    return {
        "schema_version": BILINGUAL_SEARCH_SCHEMA,
        "request_sha256": request_fingerprint(args),
        "query": args.query,
        "alt_query": args.alt_query,
        "match": args.match,
        "fusion": {
            "method": "rank-interleave",
            "order": "original-first",
            "original_hits": len(base),
            "alt_hits": len(alt_results),
        },
        "count": len(results),
        "results": results,
        "index": index_block(meta),
    }


def text_output(payload: dict) -> str:
    lines = [f"query: {payload['query']}  count: {payload['count']}"]
    for r in payload["results"]:
        lines.append(
            f"  {r['rank']}. [{r['title']}]({r['path']}.md)  score={r['score']}\n"
            f"     {r['description']}\n"
            f"     path={r['path']}  lines={r['line_count']}  platforms={','.join(r['platforms'])}"
        )
    return "\n".join(lines)


def write_receipt(path: str, payload: dict) -> None:
    target = Path(path).expanduser()
    if target.exists() or target.is_symlink():
        raise KnowledgeError("invalid_argument", f"receipt already exists: {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(target)


def main() -> int:
    root_arg, argv = split_global(sys.argv[1:])
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("discover")
    d.add_argument("--json", action="store_true")

    s = sub.add_parser("search")
    s.add_argument("--query", required=True)
    s.add_argument("--decision", default=None)
    s.add_argument("--domain", choices=sorted(DOMAINS), default=None)
    s.add_argument("--technology", default=None)
    s.add_argument("--type", default=None)
    s.add_argument("--task", default=None)
    s.add_argument("--tag", action="append", default=[])
    s.add_argument("--platform", action="append", default=[])
    s.add_argument("--branch", action="append", default=[])
    s.add_argument("--all-platforms", action="store_true")
    s.add_argument("--include-unlocated", action="store_true")
    s.add_argument("--include-shared", action="store_true")
    s.add_argument("--source-technology", default=None)
    s.add_argument("--target-technology", default=None)
    s.add_argument("--status", choices=["stable", "draft", "deprecated", "all"], default="stable")
    s.add_argument("--match", choices=["text", "literal"], default="text")
    s.add_argument("--alt-query", default=None)
    s.add_argument("-k", "--k", "--limit", dest="k", type=int, default=10)
    s.add_argument("--json", action="store_true")
    s.add_argument("--text", action="store_true")
    s.add_argument("--receipt", default=None)
    args = ap.parse_args(argv)

    try:
        root = find_root(root_arg)
        if args.cmd == "discover":
            payload = discover(root)
            if args.json:
                print(json.dumps(payload, ensure_ascii=False, indent=2))
            else:
                print(f"root: {payload['root']}")
                print(f"cards: {payload['cards']}")
                for key in ("domains", "technologies", "types", "profiles", "statuses"):
                    print(f"{key}: {payload[key]}")
                print(f"index: {payload['index']}")
            return 0

        if args.k <= 0:
            raise KnowledgeError("invalid_argument", "limit must be > 0")
        if args.alt_query is not None:
            if args.match != "text":
                raise KnowledgeError("invalid_argument", "--alt-query requires --match text")
            if not args.alt_query.strip() or args.alt_query.strip().lower() == args.query.strip().lower():
                raise KnowledgeError("invalid_argument", "alt-query must differ from query")
        args.platform = [p.strip().lower() for p in args.platform if p.strip()]
        args.branch = [b.strip().lower() for b in args.branch if b.strip()]
        for p in args.platform:
            if p not in PLATFORMS:
                raise KnowledgeError("invalid_argument", f"unknown platform: {p}")
        for b in args.branch:
            if b not in BRANCHES:
                raise KnowledgeError("invalid_argument", f"unknown branch: {b}")
        if not args.platform and not args.all_platforms and not args.include_unlocated:
            default = default_platform_from_config(root)
            if not default:
                raise KnowledgeError(
                    "platform_missing",
                    "search requires --platform (or METAXWIKI_KNOWLEDGE_PLATFORM)",
                )
            if default not in PLATFORMS:
                raise KnowledgeError("invalid_argument", f"unknown default platform: {default}")
            args.platform = [default]
        payload = search(root, args)
        if args.receipt:
            write_receipt(args.receipt, payload)
        if args.text and not args.json:
            print(text_output(payload))
        else:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    except KnowledgeError as e:
        return fail(e.kind, e.message)


if __name__ == "__main__":
    raise SystemExit(main())
