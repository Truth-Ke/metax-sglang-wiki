"""Commit-ledger lookup and pinned/corpus classification."""
from __future__ import annotations

import csv
from functools import lru_cache

from _kb_root import ROOT

LEDGER_REL = "data/commit-ledger-metax.tsv"
PINNED_VALUES = {"cr1", "0522", "both"}


@lru_cache(maxsize=1)
def load_ledger():
    """hash -> row for every MetaX commit in the ledger."""
    path = ROOT / LEDGER_REL
    with open(path, newline="", encoding="utf-8") as f:
        return {
            row["hash"]: row
            for row in csv.DictReader(f, delimiter="\t")
            if row.get("hash")
        }


@lru_cache(maxsize=1)
def _prefix_index():
    index = {}
    for h in load_ledger():
        index.setdefault(h[:9], []).append(h)
    return index


def lookup_hash(value: str):
    """Resolve a full hash or 9+ character URL suffix to a ledger row."""
    h = str(value).rstrip("/").rsplit("/", 1)[-1].strip().lower()
    rows = load_ledger()
    if h in rows:
        return rows[h]
    if len(h) < 9:
        return None
    matches = _prefix_index().get(h[:9], [])
    return rows[matches[0]] if len(matches) == 1 else None


def is_pinned_row(row) -> bool:
    return bool(row) and str(row.get("pinned") or "") in PINNED_VALUES


def classify_url(url: str) -> str:
    """Return 'pinned', 'corpus', or 'unknown' for a commit URL."""
    row = lookup_hash(url)
    if row is None:
        return "unknown"
    return "pinned" if is_pinned_row(row) else "corpus"


def short(h: str) -> str:
    return str(h)[:9]
