import json
import csv
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
KB = [sys.executable, "-B", str(ROOT / "scripts" / "kb.py")]


def run(*args, check=True):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    r = subprocess.run(KB + list(args), cwd=ROOT, text=True, capture_output=True, env=env)
    if check and r.returncode != 0:
        raise AssertionError(f"kb.py {' '.join(args)} failed\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    return r


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text())


def test_validate_zero_errors():
    r = run("validate")
    assert "0 errors" in r.stdout


def test_commit_coverage_accounts_for_every_commit():
    cov = load_yaml(ROOT / "data" / "commit-coverage-metax.yaml")
    assert cov["total_commits"] == 1522
    assert sum(cov["primary_counts"].values()) == 1522
    lines = [ln for ln in (ROOT / "data" / "commit-ledger-metax.tsv").read_text().splitlines() if ln]
    rows = list(csv.DictReader(lines, delimiter="\t"))
    assert len(rows) == 1522
    assert len({r["hash"] for r in rows}) == 1522
    assert all(len(r["hash"]) == 40 and r["url"].endswith("/commit/" + r["hash"]) for r in rows)
    assert {r["pinned"] for r in rows} <= {"cr1", "0522", "both", "none"}
    counts = Counter(r["pinned"] for r in rows)
    assert {k: counts[k] for k in ("cr1", "0522", "none")} == {"cr1": 49, "0522": 75, "none": 1398}
    assert counts["both"] == 0


def test_capability_records_have_required_fields():
    caps = list((ROOT / "knowledge" / "metax" / "capabilities").glob("cap-*.yaml"))
    assert len(caps) >= 20
    statuses = set()
    for p in caps:
        d = load_yaml(p)
        for k in ("id", "title", "status", "public_api", "internal_implementation",
                  "model_support", "hardware_support", "constraints", "source_paths",
                  "performance", "verified_at", "sources"):
            assert d.get(k) not in (None, "", []), f"{p.name}: missing {k}"
        assert "tests" in d, f"{p.name}: missing tests (may be [])"
        statuses.add(d["status"])
    assert statuses <= {"supported", "partially_supported", "internal_only",
                        "not_exposed", "unsupported", "unknown"}


def _resolve(rel):
    repos = load_yaml(ROOT / "data" / "repos.yaml")
    checkout = Path(repos["metax-sglang"]["checkout"])
    for c in (checkout / rel, checkout / "python" / "sglang" / rel,
              checkout / "python" / rel, checkout / "sgl-kernel" / rel):
        if c.is_file():
            return c
    return None


def test_capability_source_paths_exist():
    repos = load_yaml(ROOT / "data" / "repos.yaml")
    if not Path(repos["metax-sglang"]["checkout"]).is_dir():
        return
    bad = []
    for p in (ROOT / "knowledge" / "metax" / "capabilities").glob("cap-*.yaml"):
        d = load_yaml(p)
        for item in d.get("source_paths") or []:
            m = re.match(r"(.+\.(?:py|cu|cuh|cc|h|rs|md|yaml)):(\d+)(?:-(\d+))?$", str(item))
            if not m:
                bad.append(f"{p.name}: unparsable source_path {item!r}")
                continue
            f = _resolve(m.group(1))
            if f is None:
                bad.append(f"{p.name}: missing {m.group(1)}")
                continue
            n = sum(1 for _ in open(f, errors="ignore"))
            if int(m.group(3) or m.group(2)) > n:
                bad.append(f"{p.name}: out of bounds {item!r} (file has {n})")
    assert not bad, "\n".join(bad[:20])


def test_pd_symptom_query_finds_pitfall():
    r = run("query", "PD", "swa", "item", "length", "mismatch", "--json")
    ids = [x["id"] for x in json.loads(r.stdout)["results"]]
    assert "pitfall-pd-swa-mismatch" in ids


def test_capability_get_with_sources():
    r = run("get", "cap-pd-peer-draft", "--json")
    d = json.loads(r.stdout)
    assert d["frontmatter"]["id"] == "cap-pd-peer-draft"


def test_index_is_fresh_and_matrix_lists_capabilities():
    r = run("matrix")
    assert "cap-" in r.stdout
    run("index")


def test_hypotheses_are_quarantined_by_status():
    for p in (ROOT / "knowledge" / "metax" / "hypotheses").glob("hyp-*.yaml"):
        d = load_yaml(p)
        assert d["type"] == "hypothesis"
        assert d["status"] in {"open", "testing", "rejected", "confirmed"}


def test_acceptance_case_pages_exist():
    import csv
    ids = set()
    for p in list((ROOT / "knowledge").rglob("*.yaml")) + list((ROOT / "knowledge").rglob("*.md")):
        m = re.search(r"^id:\s*(\S+)", p.read_text(encoding="utf-8", errors="ignore"), re.M)
        if m:
            ids.add(m.group(1).strip("'\""))
    for name in ("test-cases-round1.tsv", "test-cases-round2.tsv"):
        for row in csv.DictReader((ROOT / "tests" / "fixtures" / name).open(), delimiter="\t"):
            for pid in row["expected_pages"].split(","):
                pid = pid.strip()
                if pid and pid != "pitfall-*":
                    assert pid in ids, f"{name}: missing expected page {pid}"


def _top_ids(question, k=3):
    r = run("query", question, "--json", "--limit", str(k))
    return [x["id"] for x in json.loads(r.stdout)["results"]]


def test_acceptance_queries_hit_the_expected_page():
    """Fixed top-k regression for the questions the round-1 audit found failing or fragile."""
    top1 = {
        "前缀缓存命中率 0": {"topic-maca-kv-memory", "mechanism.kv-cache-state.prefix-cache"},
        "prefix cache hit": {"topic-maca-kv-memory", "mechanism.kv-cache-state.prefix-cache"},
        "APC": {"topic-maca-kv-memory", "mechanism.kv-cache-state.prefix-cache"},
        "cr1 vs 0522": {"topic-maca-differences"},
        "DCP": {"topic-maca-distributed", "mechanism.parallelism.dcp"},
        "EPLB fused remap": {"cap-eplb-remap"},
        "PD peer draft": {"cap-pd-peer-draft"},
        "PD swa item length mismatch": {"pitfall-pd-swa-mismatch"},
    }
    for question, expected in top1.items():
        ids = _top_ids(question, k=1)
        assert ids and ids[0] in expected, f"{question!r}: expected top-1 in {sorted(expected)}, got {ids}"
    top3 = {
        "首 token 延迟高": "topic-maca-serving",
        "DeepSeek-V4.1": "recipe-dsv4-w4a8-tp8-pd",
        "W4A8 normal 模式": "topic-maca-moe",
        "Mooncake SSD 目录共享": "cap-mooncake-ssd",
        "Kimi-K3.1-PRO": "cap-int8-kv",
    }
    for question, expected in top3.items():
        ids = _top_ids(question, k=3)
        assert expected in ids, f"{question!r}: expected {expected} in top-3, got {ids}"


def test_body_only_keeps_chinese_readable():
    r = run("get", "pitfall-int8-kv-not-smaller", "--body-only")
    assert "显存" in r.stdout and "\\u" not in r.stdout


def test_scope_filter_reads_knowledge_scope():
    r = run("query", "cr1 vs 0522", "--scope", "branch", "--json", "--limit", "3")
    ids = [x["id"] for x in json.loads(r.stdout)["results"]]
    assert ids and ids[0] == "topic-maca-differences"
    r = run("query", "DeepEP normal", "--scope", "mixed", "--json", "--limit", "5")
    ids = [x["id"] for x in json.loads(r.stdout)["results"]]
    assert "cap-deepep-normal" in ids
    r = run("query", "index cache 格式", "--scope", "metax", "--json", "--limit", "5", check=False)
    ids = [x["id"] for x in json.loads(r.stdout)["results"]] if r.returncode == 0 else []
    assert "cap-index-cache" not in ids  # mixed card, not metax-only


def test_branch_and_model_filters():
    r = run("query", "DSpark", "--branch", "cr1", "--json", "--limit", "20")
    ids = [x["id"] for x in json.loads(r.stdout)["results"]]
    assert "recipe-dspark-pd" in ids
    r = run("query", "W4A8", "--model", "DeepSeek-V4.1", "--type", "topic", "--json")
    assert json.loads(r.stdout)["results"]


def test_provenance_splits_pinned_from_corpus():
    sys.path.insert(0, str(ROOT / "scripts"))
    from _ledger import lookup_hash

    repos = load_yaml(ROOT / "data" / "repos.yaml")
    pin_urls = {f"{repos['metax-sglang']['url']}/commit/{repos['metax-sglang']['commit']}"}
    pin_urls.add(f"{repos['metax-sglang']['url']}/commit/{(repos['metax-sglang'].get('companion') or {}).get('commit')}")
    for p in list((ROOT / "knowledge").rglob("*.yaml")) + list((ROOT / "knowledge").rglob("*.md")):
        d = load_yaml(p) if p.suffix == ".yaml" else None
        if d is None:
            continue
        c_pin = d.get("commit_refs_pinned")
        c_corpus = d.get("commit_refs_corpus")
        if c_pin is None and c_corpus is None:
            continue
        assert isinstance(c_pin, list) and isinstance(c_corpus, list), p
        assert not set(c_pin) & set(c_corpus), f"{p}: pinned/corpus overlap"
        for u in c_pin:
            if u in pin_urls:
                continue
            row = lookup_hash(u)
            assert row is not None, f"{p}: pinned URL not in ledger: {u}"
            assert row["pinned"] in ("cr1", "0522", "both"), f"{p}: {u} is not pinned"
        for u in c_corpus:
            row = lookup_hash(u)
            assert row is not None, f"{p}: corpus URL not in ledger: {u}"
            assert row["pinned"] == "none", f"{p}: {u} is pinned but filed as corpus"
