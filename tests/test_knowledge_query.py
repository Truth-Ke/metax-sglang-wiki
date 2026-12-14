"""Contract tests for the cannbot-compatible knowledge interface."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
ENV = {**os.environ, "METAXWIKI_KNOWLEDGE_ROOT": str(ROOT)}


def run(*args: str):
    return subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=ENV,
        text=True,
        capture_output=True,
    )


def test_index_build_and_discover():
    r = run("scripts/knowledge_index.py", "build")
    assert r.returncode == 0, r.stderr
    r = run("scripts/knowledge_query.py", "discover", "--json")
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert payload["schema_version"] == "knowledge-discovery.v1"
    assert payload["cards"] >= 80
    assert payload["index"]["content_fingerprint"]
    assert set(payload["profiles"]) >= {"topics", "capabilities", "pitfalls"}


def test_search_fails_closed_without_platform():
    r = run("scripts/knowledge_query.py", "search", "--query", "kpool")
    assert r.returncode == 2
    assert json.loads(r.stdout)["error_kind"] == "platform_missing"


def test_search_returns_locators():
    r = run(
        "scripts/knowledge_query.py",
        "search",
        "--query",
        "PD peer draft",
        "--platform",
        "c500",
        "-k",
        "3",
    )
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    assert payload["schema_version"] == "knowledge-search.v5"
    assert payload["count"] >= 1
    paths = [x["path"] for x in payload["results"]]
    assert "metax/capabilities/cap-pd-peer-draft" in paths
    first = payload["results"][0]
    for key in ("rank", "score", "path", "local_path", "title", "description",
                "type", "status", "platforms", "sources", "card_sha256"):
        assert key in first


def test_branch_filter_is_strict():
    r = run(
        "scripts/knowledge_query.py",
        "search",
        "--query",
        "kpool",
        "--platform",
        "c500",
        "--branch",
        "cr1",
        "-k",
        "10",
    )
    assert r.returncode == 0, r.stderr
    payload = json.loads(r.stdout)
    for hit in payload["results"]:
        # Branch-unscoped (generic) cards are allowed; branch-scoped cards must match.
        if hit["branches"]:
            assert "cr1" in hit["branches"], hit["path"]


def test_read_card_pagination():
    sys.path.insert(0, str(ROOT / "scripts"))
    from _knowledge_core import find_root, read_card

    root = find_root(str(ROOT))
    first = read_card(root, "metax/capabilities/cap-pd-peer-draft", limit=10)
    assert first["returned_lines"] == 10
    assert first["truncated"] is True
    assert first["next_offset"] == 10
    second = read_card(root, first["path"], offset=first["next_offset"], limit=500)
    assert second["offset"] == 10
    assert second["truncated"] is False


def test_mcp_tools_contract():
    requests = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "search",
                "arguments": {"query": "PD peer draft", "platform": ["c500"], "limit": 2},
            },
        },
    ]
    proc = subprocess.run(
        [sys.executable, "mcp-server/server.py"],
        cwd=ROOT,
        env=ENV,
        input="\n".join(json.dumps(x) for x in requests) + "\n",
        text=True,
        capture_output=True,
    )
    lines = [json.loads(x) for x in proc.stdout.splitlines() if x.strip()]
    assert lines[0]["result"]["serverInfo"]["name"] == "metaxwiki-knowledge"
    tools = {t["name"] for t in lines[1]["result"]["tools"]}
    assert tools == {"discover", "search", "read_card"}
    payload = json.loads(lines[2]["result"]["content"][0]["text"])
    assert payload["schema_version"] == "knowledge-search.v5"
