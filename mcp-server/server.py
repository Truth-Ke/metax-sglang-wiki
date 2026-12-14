#!/usr/bin/env python3
"""Minimal stdio MCP server exposing discover/search/read_card.

Read-only: it never writes receipts, artifacts, or knowledge cards.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
sys.path.insert(0, str(SCRIPTS))

from _knowledge_core import KnowledgeError, find_root, read_card  # noqa: E402
from knowledge_query import discover, search  # noqa: E402

TOOLS = [
    {
        "name": "discover",
        "description": "Show knowledge coverage counts and index provenance.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "search",
        "description": "Return ranked card locators; read the card before answering.",
        "inputSchema": {
            "type": "object",
            "required": ["query"],
            "properties": {
                "query": {"type": "string"},
                "platform": {"type": "array", "items": {"type": "string"}},
                "branch": {"type": "array", "items": {"type": "string"}},
                "match": {"enum": ["text", "literal"]},
                "limit": {"type": "integer", "minimum": 1},
                "alt_query": {"type": "string"},
                "decision": {"type": "string"},
                "domain": {"type": "string"},
                "technology": {"type": "string"},
                "type": {"type": "string"},
                "task": {"type": "string"},
                "tag": {"type": "array", "items": {"type": "string"}},
                "status": {"enum": ["stable", "draft", "deprecated", "all"]},
                "include_unlocated": {"type": "boolean"},
                "include_shared": {"type": "boolean"},
                "source_technology": {"type": "string"},
                "target_technology": {"type": "string"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "read_card",
        "description": "Read the full card body with pagination; search results are locators.",
        "inputSchema": {
            "type": "object",
            "required": ["path"],
            "properties": {
                "path": {"type": "string"},
                "offset": {"type": "integer", "minimum": 0},
                "limit": {"type": "integer", "minimum": 1, "maximum": 500},
            },
            "additionalProperties": False,
        },
    },
]


def default_search_args(arguments: dict) -> SimpleNamespace:
    def lst(key):
        val = arguments.get(key)
        return [str(x) for x in val] if isinstance(val, list) else []

    return SimpleNamespace(
        query=str(arguments.get("query") or ""),
        alt_query=arguments.get("alt_query"),
        decision=arguments.get("decision"),
        domain=arguments.get("domain"),
        technology=arguments.get("technology"),
        type=arguments.get("type"),
        task=arguments.get("task"),
        tag=lst("tag"),
        platform=lst("platform"),
        branch=lst("branch"),
        all_platforms=bool(arguments.get("all_platforms")),
        include_unlocated=bool(arguments.get("include_unlocated")),
        include_shared=bool(arguments.get("include_shared")),
        source_technology=arguments.get("source_technology"),
        target_technology=arguments.get("target_technology"),
        status=arguments.get("status") or "stable",
        match=arguments.get("match") or "text",
        k=int(arguments.get("limit") or 10),
        json=True,
        text=False,
        receipt=None,
    )


def call_tool(root: Path, name: str, arguments: dict) -> dict:
    if name == "discover":
        return discover(root)
    if name == "search":
        args = default_search_args(arguments)
        if not args.query.strip():
            raise KnowledgeError("invalid_argument", "query is required")
        if args.k <= 0:
            raise KnowledgeError("invalid_argument", "limit must be > 0")
        if args.alt_query is not None:
            if args.match != "text":
                raise KnowledgeError("invalid_argument", "alt_query requires match=text")
            if not args.alt_query.strip() or args.alt_query.strip().lower() == args.query.strip().lower():
                raise KnowledgeError("invalid_argument", "alt_query must differ from query")
        return search(root, args)
    if name == "read_card":
        path = str(arguments.get("path") or "")
        if not path:
            raise KnowledgeError("invalid_argument", "path is required")
        return read_card(
            root,
            path,
            offset=int(arguments.get("offset") or 0),
            limit=int(arguments.get("limit") or 200),
        )
    raise KnowledgeError("invalid_argument", f"unknown tool: {name}")


def reply(msg_id, result=None, error=None):
    payload = {"jsonrpc": "2.0", "id": msg_id}
    if error is not None:
        payload["error"] = error
    else:
        payload["result"] = result
    print(json.dumps(payload, ensure_ascii=False), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--knowledge-root", default=None)
    args = ap.parse_args()
    root = find_root(args.knowledge_root)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            reply(None, error={"code": -32700, "message": "parse error"})
            continue
        method = req.get("method", "")
        msg_id = req.get("id")
        if method == "initialize":
            reply(
                msg_id,
                {
                    "protocolVersion": req.get("params", {}).get("protocolVersion", "2025-06-18"),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "metaxwiki-knowledge", "version": "0.1.0"},
                },
            )
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            reply(msg_id, {})
        elif method == "tools/list":
            reply(msg_id, {"tools": TOOLS})
        elif method == "tools/call":
            params = req.get("params") or {}
            name = params.get("name")
            arguments = params.get("arguments") or {}
            try:
                result = call_tool(root, name, arguments)
                reply(
                    msg_id,
                    {
                        "content": [
                            {"type": "text", "text": json.dumps(result, ensure_ascii=False)}
                        ],
                        "isError": False,
                    },
                )
            except KnowledgeError as e:
                payload = {"error_kind": e.kind, "message": e.message}
                reply(
                    msg_id,
                    {
                        "content": [
                            {"type": "text", "text": json.dumps(payload, ensure_ascii=False)}
                        ],
                        "isError": True,
                    },
                )
        else:
            reply(msg_id, error={"code": -32601, "message": f"method not found: {method}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
