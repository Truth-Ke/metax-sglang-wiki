# 页面 schema 与写作规则

本 wiki 的页面是 Markdown + YAML frontmatter 或纯 YAML 资产。校验器 `scripts/kb.py validate` 会检查字段、ID、标签、引用、链接、提交台账、源码路径与行号。

## 页面类型

| 类型 | 目录 | 必填字段 |
|---|---|---|
| `source-upstream` | `sources/metax/commit-*.md` | id, title, type, repo, commit_count, date_range, commits, tags, captured_at, confidence；脚本再补 repo_url/head_commit/commit_urls |
| `source-metax` | `sources/metax/source-map-*.md` | id, title, type, repo, commit, paths, tags, captured_at, confidence；脚本补 repo_url/head_commit/commit_url |
| `source-doc` | `sources/docs/` | id, title, type, url, source_category, tags, captured_at, confidence |
| `topic` | `knowledge/metax/topics/` | id, title, type, scope, tags, confidence, evidence_level, verified_at, related, sources |
| `hardware` | `knowledge/metax/hardware/` | id, title, type, vendor, architecture, tags, confidence, verified_at, sources |
| `capability` | `knowledge/metax/capabilities/` | id, title, type, status, public_api, internal_implementation, model_support, hardware_support, constraints, source_paths, tests, performance, verified_at, sources |
| `recipe` | `knowledge/metax/recipes/` | id, title, type, status, scope, workload, topology, config, baseline, result, limitations, verified_at, sources |
| `pitfall` | `knowledge/metax/pitfalls/` | id, title, type, symptom, environment, root_cause, diagnosis, fix, verification, affected_versions, verified_at, sources |
| `hypothesis` | `knowledge/metax/hypotheses/` | id, title, type, status, phenomenon, suspected_causes, cheapest_test, impact, related, sources, verified_at |
| `mechanism`（通用） | `knowledge/generic/mechanisms/<domain>/` | id, type, domain, family, title, description, aliases, frameworks, phases, bottlenecks, scope, model_patterns, priority, verified_at, source_pins, confidence, platforms, status, sources |

## ID 前缀

`upstream-*`、`src-*`、`doc-*`、`topic-*`、`hw-*`、`cap-*`、`recipe-*`、`pitfall-*`、`hyp-*`。

## 状态词

- capability：`supported`、`partially_supported`、`internal_only`、`not_exposed`、`unsupported`、`unknown`。
- recipe：`measured`、`reproduced`、`recommended`。只有 measured/reproduced 可以带性能结论。
- hypothesis：`open`、`testing`、`rejected`、`confirmed`。

## 证据等级

- `source_verified`：仓库源码/测试有 `file:line`。
- `commit_verified`：提交 diff 已核实。
- `doc_verified`：官方/内部文档。
- `synthesized`：跨来源综合，必须标假设。

confidence：`verified`、`source-reported`、`inferred`、`experimental`。

## 统一检索契约（cannbot 同构）

`knowledge_query.py` / MCP 的 `discover|search|read_card` 只读取索引，索引从 frontmatter 归一：

- `status` 是生命周期 `stable|draft|deprecated`；capability 的支持状态仍写在 `status:
  supported` 等值，索引归一为 lifecycle stable + `support_status`。
- `description`：一句话摘要，缺失时索引从 symptom/difference/正文首句回退；新增卡必须显式写。
- `platforms`：`c500|c550|c600u|agnostic`；MetaX 卡缺省按 `scope.hardware` /
  `environment.hardware` / `hardware_support` 推导，通用机制卡写 `agnostic`。
- `branch`：`cr1|v0522`；MetaX 卡由 `pinned` / `affected_versions` / `environment.branches`
  推导，历史卡为空。
- `sources`：`{resource, role}` 或 source id 字符串；索引把 id 解析为对应 source 页的
  commit/文档 URL。
- `verified`：真实复核事件；`stable` 不等于 `verified`。

## 写作硬规则

1. 每条结论带证据：`file:line` 或 commit hash；行号按所写分支的 tip 取得。
2. 分支必须标 cr1 / 0522；不能把一条分支的能力写成另一条可用。
3. 不写演进过程，只写当前最佳形态；被 revert/取代的实现只进源页的 triage 统计。
4. 没有实测的性能数字标“待验证”，并保留原始口径（提交说明/注释）。
5. 不写其它引擎或 NVIDIA H200 的实现细节；只做必要的开关/变量对照。
6. `sources` 只能引用 `sources/` 下存在的页面 id；`related` 只能引用存在的页面 id。
7. 不要手写 `commit_refs`、`commit_refs_pinned`、`commit_refs_corpus` 或 `## Commit provenance`；
   运行 `python3 scripts/add_commit_refs.py` 自动生成。生成器按台账把当前 pin 可达的证据放进
   `commit_refs_pinned`，只把正文明确引用、且不在 pin 上的历史提交放进 `commit_refs_corpus`。

## 质量门

```bash
python3 scripts/knowledge_index.py build
python3 scripts/knowledge_index.py verify --level full
python3 scripts/kb.py validate
python3 scripts/kb.py index
python3 -m pytest -q tests
```
