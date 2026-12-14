#!/usr/bin/env python3
"""Cache-free quality gates plus a hashed snapshot manifest.

The wiki lives under a gitignored .vscode directory, so it needs its own
reproducible snapshot. This script removes bytecode/test caches, runs the
gates with `python -B` (no .pyc, no pytest cache), and writes a local
`audit/snapshot-manifest.json` (gitignored, never committed) with SHA-256 for
every tracked file.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXCLUDE_DIRS = {".git", "__pycache__", ".pytest_cache", ".mypy_cache", "audit"}
EXCLUDE_SUFFIX = {".pyc", ".pyo"}
EXCLUDE_FILES = {"audit/snapshot-manifest.json"}


def clean_caches():
    for name in ("__pycache__", ".pytest_cache", ".mypy_cache"):
        for p in ROOT.rglob(name):
            if p.is_dir():
                shutil.rmtree(p, ignore_errors=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cmd):
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, env=env)
    print(f"$ {' '.join(cmd)}\n{r.stdout.strip()}")
    if r.returncode:
        print(r.stderr.strip(), file=sys.stderr)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-clean", action="store_true")
    ap.add_argument("--no-gates", action="store_true")
    ap.add_argument("--out", default="audit/snapshot-manifest.json")
    args = ap.parse_args()
    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_clean:
        clean_caches()
    gates = {}
    if not args.no_gates:
        steps = [
            ("index", [sys.executable, "-B", "scripts/kb.py", "index"]),
            ("validate", [sys.executable, "-B", "scripts/kb.py", "validate"]),
            ("pytest", [sys.executable, "-B", "-m", "pytest", "-q",
                        "-p", "no:cacheprovider", "tests"]),
        ]
        for name, cmd in steps:
            r = run(cmd)
            gates[name] = {"exit": r.returncode,
                           "stdout": r.stdout[-4000:], "stderr": r.stderr[-2000:]}
    status = run([sys.executable, "-B", "scripts/kb.py", "status"])

    files = {}
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(ROOT)
        if any(part in EXCLUDE_DIRS for part in rel.parts):
            continue
        if p.suffix in EXCLUDE_SUFFIX or rel.as_posix() in EXCLUDE_FILES:
            continue
        files[rel.as_posix()] = sha256(p)

    git_commit = None
    head_commit = None
    worktree_dirty = None
    git_toplevel = None
    wiki_gitignored = None
    r = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                       capture_output=True, text=True)
    if r.returncode == 0:
        head_commit = r.stdout.strip()
        t = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--show-toplevel"],
                           capture_output=True, text=True)
        if t.returncode == 0:
            git_toplevel = t.stdout.strip()
        s = subprocess.run(["git", "-C", str(ROOT), "status", "--porcelain",
                            "--untracked-files=all", "--", "."],
                           capture_output=True, text=True)
        if s.returncode == 0:
            dirty_lines = [ln for ln in s.stdout.splitlines()
                           if "audit/snapshot-manifest.json" not in ln]
            worktree_dirty = bool(dirty_lines)
            git_commit = None if worktree_dirty else head_commit
        ig = subprocess.run(["git", "-C", str(ROOT), "check-ignore", "-q", "."],
                            capture_output=True)
        wiki_gitignored = ig.returncode == 0

    manifest = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git_commit,
        "head_commit": head_commit,
        "git_toplevel": git_toplevel,
        "wiki_gitignored": wiki_gitignored,
        "worktree_dirty": worktree_dirty,
        "file_count": len(files),
        "status": status.stdout.strip(),
        "gates": gates,
        "files": files,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}: {len(files)} files, "
          f"gates={'ok' if all(g['exit'] == 0 for g in gates.values()) else 'FAIL'}")
    return 0 if all(g["exit"] == 0 for g in gates.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
