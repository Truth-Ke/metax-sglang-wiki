#!/usr/bin/env python3
"""Build or verify the MetaXWiki knowledge index (cannbot-compatible contract)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _knowledge_core import (  # noqa: E402
    KnowledgeError,
    build_index,
    find_root,
    index_path,
    verify_index,
)


def error(kind: str, message: str) -> int:
    payload = {"error_kind": kind, "message": message}
    text = json.dumps(payload, ensure_ascii=False)
    print(text)
    print(text, file=sys.stderr)
    return 2


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--knowledge-root", default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--json", action="store_true")
    v = sub.add_parser("verify")
    v.add_argument("--level", choices=["quick", "full"], default="quick")
    v.add_argument("--json", action="store_true")
    args = ap.parse_args()
    try:
        root = find_root(args.knowledge_root)
        if args.cmd == "build":
            meta = build_index(root)
            out = {"ok": True, "index_path": str(index_path(root)), **meta}
        else:
            meta = verify_index(root, level=args.level)
            out = {"ok": True, "level": args.level, "index_path": str(index_path(root)), **meta}
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except KnowledgeError as e:
        return error(e.kind, e.message)


if __name__ == "__main__":
    raise SystemExit(main())
