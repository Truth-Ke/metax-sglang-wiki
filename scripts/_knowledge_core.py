"""Core for the MetaXWiki knowledge bundle.

Implements the cannbot-knowledge external contract: a content-fingerprinted
index and deterministic lexical search over `knowledge/` cards.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _yaml_compat import yaml  # noqa: E402

INDEX_SCHEMA = "metaxwiki-knowledge-index.v1"
DISCOVERY_SCHEMA = "knowledge-discovery.v1"
SEARCH_SCHEMA = "knowledge-search.v5"
BILINGUAL_SEARCH_SCHEMA = "knowledge-search.v6"
INDEX_VERSION = 1

INDEX_REL = Path("artifacts/indexes/knowledge.sqlite3")

PLATFORMS = {"c500", "c550", "c600u", "agnostic"}
BRANCHES = {"cr1", "v0522"}
DOMAINS = {"generic", "metax"}
TECHNOLOGIES = {"vllm", "sglang", "maca", "generic"}
PROFILE_TYPES = {
    "topics": "Topic",
    "capabilities": "Capability",
    "pitfalls": "Pitfall",
    "debug": "Debug",
    "recipes": "Recipe",
    "hypotheses": "Hypothesis",
    "hardware": "Hardware",
    "unique-changes": "UniqueChange",
    "concepts": "Concept",
    "mechanisms": "Mechanism",
}
LIFECYCLES = {"stable", "draft", "deprecated"}


def find_root(explicit: str | None = None) -> Path:
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not (p / "knowledge").is_dir():
            raise KnowledgeError("invalid_argument", f"not a knowledge root: {p}")
        return p
    env = os.environ.get("METAXWIKI_KNOWLEDGE_ROOT")
    if env:
        p = Path(env).expanduser().resolve()
        if not (p / "knowledge").is_dir():
            raise KnowledgeError("invalid_argument", f"METAXWIKI_KNOWLEDGE_ROOT invalid: {p}")
        return p
    start = Path.cwd().resolve()
    for base in [start, *start.parents]:
        cfg = base / ".metaxwiki" / "knowledge.env"
        if cfg.is_file():
            for line in cfg.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("export "):
                    line = line[7:].strip()
                if line.startswith("METAXWIKI_KNOWLEDGE_ROOT="):
                    val = line.split("=", 1)[1].strip().strip("'\"")
                    p = Path(val).expanduser().resolve()
                    if (p / "knowledge").is_dir():
                        return p
                    raise KnowledgeError("invalid_argument", f"configured root invalid: {p}")
    p = Path(__file__).resolve().parent.parent
    if (p / "knowledge").is_dir():
        return p
    raise KnowledgeError("invalid_argument", "could not locate a knowledge root")


class KnowledgeError(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind
        self.message = message


def default_platform_from_config(root: Path) -> str | None:
    env = os.environ.get("METAXWIKI_KNOWLEDGE_PLATFORM")
    if env:
        return env.strip().lower()
    for base in [Path.cwd().resolve(), *Path.cwd().resolve().parents]:
        cfg = base / ".metaxwiki" / "knowledge.env"
        if cfg.is_file():
            for line in cfg.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if line.startswith("export "):
                    line = line[7:].strip()
                if line.startswith("METAXWIKI_KNOWLEDGE_PLATFORM="):
                    return line.split("=", 1)[1].strip().strip("'\"").lower()
    return None


def split_frontmatter(text: str):
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end < 0:
        raise ValueError("unterminated frontmatter")
    fm = yaml.safe_load(text[4:end]) or {}
    if not isinstance(fm, dict):
        raise ValueError("frontmatter is not a mapping")
    return fm, text[end + 5 :]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def card_files(root: Path) -> list[Path]:
    out = []
    for p in sorted((root / "knowledge").rglob("*")):
        if not p.is_file() or p.name == "index.md":
            continue
        if p.suffix in (".md", ".yaml"):
            out.append(p)
    return out


def _first_sentence(text: str, limit: int = 220) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return ""
    for sep in ("。", ". ", "；", ";"):
        idx = text.find(sep)
        if 0 < idx < limit:
            return text[: idx + len(sep)].strip()
    return text[:limit].strip()


def _platforms(fm: dict) -> list[str]:
    raw = fm.get("platforms")
    if isinstance(raw, list) and raw:
        return [str(x).lower() for x in raw]
    scope = fm.get("scope") if isinstance(fm.get("scope"), dict) else {}
    hw = []
    if isinstance(scope.get("hardware"), list):
        hw += [str(x).lower() for x in scope["hardware"]]
    env = fm.get("environment") if isinstance(fm.get("environment"), dict) else {}
    if isinstance(env.get("hardware"), list):
        hw += [str(x).lower() for x in env["hardware"]]
    text = str(fm.get("hardware_support") or "").lower()
    for token in ("c500", "c550", "c600u"):
        if token in text:
            hw.append(token)
    hw = [h for h in hw if h in PLATFORMS]
    if not hw:
        # MetaX wiki scope defaults to the three MACA SKUs unless a page says agnostic.
        return ["c500", "c550", "c600u"]
    return sorted(set(hw))


def _branches(fm: dict) -> list[str]:
    raw = fm.get("branch")
    if isinstance(raw, list):
        return [str(x).lower() for x in raw if str(x).lower() in BRANCHES]
    pinned = str(fm.get("pinned") or "").lower()
    if pinned == "both":
        return ["cr1", "v0522"]
    if pinned in BRANCHES:
        return [pinned]
    if pinned == "historical":
        return []
    env = fm.get("environment") if isinstance(fm.get("environment"), dict) else {}
    vals = []
    if isinstance(env.get("branches"), list):
        vals += [str(x).lower() for x in env["branches"]]
    if isinstance(fm.get("affected_versions"), list):
        vals += [str(x).lower() for x in fm["affected_versions"]]
    vals = [v for v in vals if v in BRANCHES]
    return sorted(set(vals)) or ["cr1", "v0522"]


def _lifecycle(fm: dict) -> str:
    status = str(fm.get("status") or "").lower()
    if status in LIFECYCLES:
        return status
    if str(fm.get("pinned") or "").lower() == "historical":
        return "deprecated"
    return "stable"


def _source_map(root: Path) -> dict[str, str]:
    """Map source page ids to a primary resource (commit URL / doc URL / path)."""
    out: dict[str, str] = {}
    base = root / "sources"
    if not base.is_dir():
        return out
    for p in sorted(base.rglob("*.md")):
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
            fm, _ = split_frontmatter(text)
        except ValueError:
            continue
        if not isinstance(fm, dict) or not fm.get("id"):
            continue
        candidates = []
        for key in ("commit_url", "url"):
            if fm.get(key):
                candidates.append(str(fm[key]))
        for key in ("commit_urls", "commits"):
            vals = fm.get(key)
            if isinstance(vals, list) and vals:
                v = vals[0]
                candidates.append(str(v))
        if candidates:
            out[str(fm["id"])] = candidates[0]
    return out


def _sources(fm: dict, root: Path, source_map: dict[str, str] | None = None) -> list[dict]:
    raw = fm.get("sources") or []
    out = []
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict) and item.get("resource"):
                out.append({"resource": str(item["resource"]), "role": str(item.get("role") or "reference")})
            elif isinstance(item, str):
                resource = (source_map or {}).get(item, item)
                out.append({"resource": resource, "role": "reference"})
    return out


def _description(fm: dict, body: str) -> str:
    for key in ("description", "symptom", "difference", "title"):
        val = fm.get(key)
        if val:
            return _first_sentence(val)
    if body:
        stripped = re.sub(r"^#.*$", "", body, flags=re.M)
        return _first_sentence(stripped)
    return ""


def _type(fm: dict, profile: str) -> str:
    if profile in PROFILE_TYPES:
        return PROFILE_TYPES[profile]
    page_type = str(fm.get("type") or "").lower()
    mapping = {
        "topic": "Topic",
        "capability": "Capability",
        "pitfall": "Pitfall",
        "recipe": "Recipe",
        "hypothesis": "Hypothesis",
        "hardware": "Hardware",
    }
    return mapping.get(page_type, "Concept")


def _profile(rel: str) -> str:
    parts = rel.split("/")
    if len(parts) >= 4 and parts[0] == "knowledge" and parts[1] == "metax":
        return parts[2]
    if len(parts) >= 4 and parts[0] == "knowledge" and parts[1] == "generic":
        return parts[2]
    return "topics"


def load_cards(root: Path) -> list[dict]:
    cards = []
    seen = set()
    source_map = _source_map(root)
    for p in card_files(root):
        rel = p.relative_to(root).as_posix()
        text = p.read_text(encoding="utf-8", errors="replace")
        if p.suffix == ".yaml":
            fm = yaml.safe_load(text) or {}
            body = ""
        else:
            fm, body = split_frontmatter(text)
        if not isinstance(fm, dict):
            raise KnowledgeError("index_stale", f"{rel}: frontmatter is not a mapping")
        cid = str(fm.get("id") or "")
        if not cid:
            raise KnowledgeError("index_stale", f"{rel}: missing id")
        if cid in seen:
            raise KnowledgeError("index_stale", f"{rel}: duplicate id {cid}")
        seen.add(cid)
        profile = _profile(rel)
        card_path = rel[len("knowledge/") :]
        if card_path.endswith(p.suffix):
            card_path = card_path[: -len(p.suffix)]
        cards.append(
            {
                "id": cid,
                "path": card_path,
                "local_path": str(p.resolve()),
                "rel": rel,
                "profile": profile,
                "type": _type(fm, profile),
                "domain": "metax" if "/metax/" in rel else "generic",
                "technology": "maca" if "/metax/" in rel else "generic",
                "title": str(fm.get("title") or cid),
                "description": _description(fm, body),
                "body": body,
                "status": _lifecycle(fm),
                "support_status": str(fm.get("status") or ""),
                "platforms": _platforms(fm),
                "branches": _branches(fm),
                "tags": [str(t) for t in (fm.get("tags") or [])],
                "sources": _sources(fm, root, source_map),
                "line_count": text.count("\n") + 1,
                "card_sha256": sha256_bytes(text.encode("utf-8")),
            }
        )
    return cards


def content_fingerprint(cards: list[dict]) -> str:
    h = hashlib.sha256()
    for c in sorted(cards, key=lambda x: x["rel"]):
        h.update(c["rel"].encode())
        h.update(b"\0")
        h.update(c["card_sha256"].encode())
        h.update(b"\n")
    return h.hexdigest()


def index_path(root: Path) -> Path:
    return root / INDEX_REL


def build_index(root: Path) -> dict:
    cards = load_cards(root)
    fp = content_fingerprint(cards)
    out = index_path(root)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    if tmp.exists():
        tmp.unlink()
    con = sqlite3.connect(tmp)
    con.execute(
        "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
    )
    con.execute(
        """CREATE TABLE cards (
        id TEXT PRIMARY KEY, path TEXT NOT NULL, rel TEXT NOT NULL,
        profile TEXT, okf_type TEXT, domain TEXT, technology TEXT,
        title TEXT, description TEXT, body TEXT, status TEXT,
        platforms TEXT, branches TEXT, tags TEXT, sources TEXT,
        line_count INTEGER, card_sha256 TEXT)"""
    )
    for c in cards:
        con.execute(
            "INSERT INTO cards VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                c["id"], c["path"], c["rel"], c["profile"], c["type"], c["domain"],
                c["technology"], c["title"], c["description"], c["body"], c["status"],
                json.dumps(c["platforms"]), json.dumps(c["branches"]),
                json.dumps(c["tags"], ensure_ascii=False),
                json.dumps(c["sources"], ensure_ascii=False),
                c["line_count"], c["card_sha256"],
            ),
        )
    meta = {
        "schema_version": INDEX_SCHEMA,
        "index_version": INDEX_VERSION,
        "content_fingerprint": fp,
        "card_count": len(cards),
        "built_at": __import__("datetime").datetime.now(
            __import__("datetime").timezone.utc
        ).isoformat(timespec="seconds"),
    }
    con.executemany("INSERT INTO meta VALUES (?,?)", [(k, str(v)) for k, v in meta.items()])
    con.commit()
    con.close()
    if out.exists():
        out.unlink()
    tmp.replace(out)
    return meta


def read_index_meta(root: Path) -> dict:
    out = index_path(root)
    if not out.is_file():
        raise KnowledgeError("index_missing", f"index missing: {out}")
    con = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
    try:
        meta = dict(con.execute("SELECT key, value FROM meta"))
    finally:
        con.close()
    meta["card_count"] = int(meta.get("card_count", 0))
    meta["index_version"] = int(meta.get("index_version", 0))
    return meta


def verify_index(root: Path, level: str = "quick") -> dict:
    meta = read_index_meta(root)
    if int(meta.get("index_version", 0)) != INDEX_VERSION:
        raise KnowledgeError("index_stale", "index version mismatch")
    if level != "quick":
        cards = load_cards(root)
        fp = content_fingerprint(cards)
        if fp != meta.get("content_fingerprint"):
            raise KnowledgeError("index_stale", "index content fingerprint is stale")
        if len(cards) != meta.get("card_count"):
            raise KnowledgeError("index_stale", "index card count mismatch")
    return meta


def load_index_cards(root: Path) -> list[dict]:
    out = index_path(root)
    con = sqlite3.connect(f"file:{out}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute("SELECT * FROM cards").fetchall()
    finally:
        con.close()
    cards = []
    for r in rows:
        d = dict(r)
        d["platforms"] = json.loads(d["platforms"])
        d["branches"] = json.loads(d["branches"])
        d["tags"] = json.loads(d["tags"])
        d["sources"] = json.loads(d["sources"])
        d["type"] = d["okf_type"]
        d["local_path"] = str((root / d["rel"]).resolve())
        cards.append(d)
    return cards


def read_card(root: Path, card_path: str, offset: int = 0, limit: int = 200) -> dict:
    """Read one knowledge card with the cannbot-compatible pagination contract."""
    meta = verify_index(root, level="full")
    raw = card_path.strip()
    if raw.startswith("/"):
        raw = raw[1:]
    if raw.endswith(".md") or raw.endswith(".yaml"):
        rel = "knowledge/" + raw
    else:
        rel = None
        for cand in ("knowledge/" + raw + ".md", "knowledge/" + raw + ".yaml"):
            if (root / cand).is_file():
                rel = cand
                break
        if rel is None:
            raise KnowledgeError("path_not_indexed", f"path not indexed: {card_path}")
    p = (root / rel).resolve()
    try:
        p.relative_to((root / "knowledge").resolve())
    except ValueError:
        raise KnowledgeError("path_out_of_bundle", f"path outside knowledge bundle: {card_path}")
    if not p.is_file() or p.name == "index.md":
        raise KnowledgeError("path_not_indexed", f"path not indexed: {card_path}")
    text = p.read_text(encoding="utf-8", errors="replace")
    if p.suffix == ".yaml":
        fm = yaml.safe_load(text) or {}
        body = ""
    else:
        fm, body = split_frontmatter(text)
    lines = text.splitlines()
    total = len(lines)
    if offset < 0:
        raise KnowledgeError("invalid_argument", "offset must be >= 0")
    limit = max(1, min(int(limit), 500))
    if offset > total:
        raise KnowledgeError("offset_out_of_range", f"offset {offset} > total {total}")
    chunk = lines[offset : offset + limit]
    returned = len(chunk)
    truncated = offset + returned < total
    links = []
    if body:
        for m in re.finditer(r"\[([^\]]*)\]\(([^)\s]+)\)", body):
            target = m.group(2)
            if target.startswith(("http://", "https://", "mailto:", "#", "/")):
                continue
            core, frag = target, ""
            if "#" in core:
                core, frag = core.split("#", 1)
                frag = "#" + frag
            tp = (p.parent / core).resolve()
            try:
                tp.relative_to((root / "knowledge").resolve())
            except ValueError:
                continue
            if not tp.is_file():
                continue
            rel_link = tp.relative_to(root / "knowledge").as_posix()
            if rel_link.endswith(p.suffix):
                rel_link = rel_link[: -len(tp.suffix)]
            links.append({"text": m.group(1), "path": rel_link + frag})
    cards = [c for c in load_index_cards(root) if c["rel"] == rel]
    if not cards:
        raise KnowledgeError("path_not_indexed", f"path not in index: {card_path}")
    card = cards[0]
    return {
        "path": card["path"],
        "title": card["title"],
        "type": card["type"],
        "status": card["status"],
        "card_sha256": card["card_sha256"],
        "total_lines": total,
        "offset": offset,
        "returned_lines": returned,
        "truncated": truncated,
        "next_offset": offset + returned if truncated else None,
        "content": "\n".join(chunk),
        "frontmatter": fm,
        "sources": card["sources"],
        "links": links,
        "index": {
            "schema_version": meta.get("schema_version"),
            "index_version": int(meta.get("index_version", 0)),
            "content_fingerprint": meta.get("content_fingerprint"),
            "card_count": int(meta.get("card_count", 0)),
        },
    }


def score_text(card: dict, query: str, literal: bool) -> float:
    q = query.strip().lower()
    if not q:
        return 0.0
    title = str(card.get("title") or "").lower()
    desc = str(card.get("description") or "").lower()
    tags = " ".join(card.get("tags") or []).lower()
    body = str(card.get("body") or "").lower()
    if literal:
        hay = "\n".join((title, desc, tags, body))
        if q not in hay:
            return 0.0
        if q == title:
            return 100.0
        if q in title:
            return 60.0
        if q in desc:
            return 40.0
        return 20.0
    score = 0.0
    if q in title:
        score += 10.0
    if q in tags:
        score += 5.0
    score += min(body.count(q), 3)
    score += 0.5 * min(desc.count(q), 2)
    return score
