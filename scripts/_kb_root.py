"""Locate the MetaXWiki root from this script."""
from __future__ import annotations

import os
import sys
from pathlib import Path


def _valid(p: Path) -> bool:
    return (p / "data" / "schemas.yaml").is_file() and (p / "knowledge").is_dir()


def resolve() -> Path:
    env = os.environ.get("METAX_WIKI_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if _valid(p):
            return p
        print(f"ERROR: METAX_WIKI_ROOT={env!r} is not a MetaXWiki root", file=sys.stderr)
        sys.exit(2)
    default = Path(__file__).resolve().parent.parent
    if _valid(default):
        return default
    for start in (Path.cwd().resolve(), Path(__file__).resolve().parent):
        for p in [start, *start.parents]:
            if _valid(p):
                return p
    print("ERROR: could not locate MetaXWiki root", file=sys.stderr)
    sys.exit(2)


ROOT = resolve()
