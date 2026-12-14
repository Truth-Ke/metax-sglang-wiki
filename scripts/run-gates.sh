#!/bin/bash
# Run the full MetaXWiki quality gate.
set -u
cd "$(dirname "$0")/.."
python3 scripts/add_commit_refs.py || exit 1
python3 scripts/knowledge_index.py build || exit 1
python3 scripts/knowledge_index.py verify --level full || exit 1
python3 scripts/kb.py index || exit 1
python3 scripts/kb.py validate
python3 -m pytest -q tests
