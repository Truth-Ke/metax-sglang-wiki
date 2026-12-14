# MetaX MACA sglang Wiki

面向 **MetaX（沐曦）MACA 版 SGLang** 的分支知识库：回答 cr1 与 0522 两条发布分支上
“有什么能力、默认值是什么、哪里会炸、怎么部署”，并把每条结论落到 fork 的 `file:line`
或 pinned commit。读者是沐曦部署、性能、模型适配工程师和 Agent。

**不是**：upstream SGLang 的镜像、benchmark 数据库、checkout 的替代品、跨引擎优化手册。
运行时行为以 pinned checkout 为准；本 wiki 是地图、经验与证据索引，不是最终裁判。

**范围**：以框架层行为为主——服务、调度、PD/HiCache 生命周期、并行拓扑、量化分派、
启动参数默认值与失效模式；算子 kernel 与通信库的内部实现不在范围内，只在它们改变
框架可见行为时记录接口、开关与约束。

## 1. 本 wiki 如何生成

```
pinned cr1/0522 checkout + 沐曦文档
        │
        ▼
sources/      10 个提交语料页 + 1 个文档地图 + 1 个文档来源
        │
        ▼
knowledge/    唯一知识 Bundle：generic/（通用）+ metax/（分支特化）
        │      topics / capabilities / recipes / pitfalls / hypotheses（YAML/MD 知识卡）
        ▼
queries/      自动生成的导航索引（不要手改）
        │
        ▼
scripts/knowledge_index.py build + knowledge_query.py discover/search
        + scripts/kb.py validate + tests
```

- **Basis, not vibes**：结论落 `file:line` 或 pinned commit；`verified_at` 标出核验日期。
- **全量入台账，不代表全部进页**：1,522 条沐曦作者提交全部进 `data/commit-ledger-metax.tsv`；
  源页引用代表提交，不复制 1,522 个页面。
- **分支是第一条轴**：cr1 与 0522 互不为祖先，任一结论必须说明属于哪条分支。
- **共性/沐曦特有分开**：每页标 `knowledge_scope`，不要把 upstream 机制写成沐曦结论。
- **一个结论一个证据等级**：`source_verified` > `commit_verified` > `doc_verified` > `synthesized`。
- **not-found 是 pin-scoped**：表示“在本 pin 的搜索范围内没找到”，不是“upstream 永远没有”。

## 2. 安装为 Claude Code skill

```bash
ln -s "$(pwd)" ~/.claude/skills/MetaXWiki
```

仓库根就是 skill 目录，`SKILL.md` 自动注册；查询脚本自己解析根路径。

## 3. 快速开始

```bash
cd <path-to-MetaXWiki>

# cannbot-knowledge 同构接口（推荐）
python3 scripts/knowledge_index.py build
python3 scripts/knowledge_query.py discover --json
python3 scripts/knowledge_query.py search "PD peer draft 怎么设" --platform c500 --branch cr1 -k 5 --text
python3 scripts/knowledge_query.py search "W4A8" --platform c500 --type capabilities --match text

# 兼容旧入口
python3 scripts/kb.py query "PD peer draft 怎么设"
python3 scripts/kb.py get topic-maca-differences --follow-sources
python3 scripts/kb.py grep "MX_ENABLE_FUSE" --only knowledge
python3 scripts/kb.py matrix
python3 scripts/kb.py validate
python3 scripts/kb.py index
python3 -m pytest -q tests
python3 scripts/freeze_snapshot.py
```

过滤与输出：

- `--type` / `--tag` / `--status` / `--hardware` / `--branch` / `--model` / `--scope common|metax|branch|mixed`
- `--json` 给 agent；`--compact` 一行一条；`get --body-only` 只看正文。
- `--repo` 对 capability/recipe/pitfall/hypothesis 隐式匹配 metax-sglang；topic 页没有 repo 字段。

## 4. 内容地图（What is inside）

| 目录 | 层 | 内容 | 数量 |
|---|---|---|---|
| `knowledge/generic/` | 通用知识 | 成本模型 + vLLM/SGLang 机制（来自 InferenceOptimizationWiki） | 103 机制页 + 6 概念页 |
| `knowledge/metax/topics/` | 综合答案 | 总览、共性/沐曦地图、平台、构建、内核、attention、KV、量化、MoE、投机、PD/HiCache、服务、分布式、差异、部署清单 | 15 |
| `knowledge/metax/capabilities/` | 机器可读 | 能力 YAML | 26 |
| `knowledge/metax/recipes/` | 机器可读 | 推荐部署配置 | 4 |
| `knowledge/metax/pitfalls/` | 机器可读 | 已确认根因的坑 | 11 |
| `knowledge/metax/hypotheses/` | 隔离区 | 明确未验证的假设 | 2 |
| `knowledge/metax/hardware/` | 硬件画像 | C500 / C550 / C600U | 3 |
| `sources/` | 原始证据 | 10 个提交语料页、1 个文档地图、1 个文档来源 | 12 |
| `governance/` | 契约 | frontmatter schema、路径 profile、platform/branch registry | — |
| `queries/` | 自动生成 | topic/capability/interface/recipe/symptom/upstream/hypothesis 索引 | 7 |
| `data/` | schema/词表/pin/台账 | schemas、tags、aliases、repos、commit ledger、coverage | 7 |
| `scripts/` | 工具 | `knowledge_query.py`、`knowledge_index.py`、`kb.py`、`add_commit_refs.py` | 12 |
| `mcp-server/` | 只读 MCP | discover/search/read_card | — |
| `references/` | Agent 文档 | schema、primer、示例、模板、conformance | 5 |
| `tests/` | 验证 | schema/CLI/验收查询 | 20 个测试 |
| `audit/` | 本地过程记录 | 已 gitignore，永不入库 | — |

知识卡总数以 `python3 scripts/knowledge_query.py discover --json` 为准。

## 5. 知识树

```
knowledge/                      # 唯一 OKF Bundle root
├── index.md                    # okf_version: "0.2"
├── generic/                    # 通用：concepts/ + mechanisms/<domain>/
└── metax/                      # 特化：topics/ capabilities/ pitfalls/
    ├── topics/                 #   recipes/ hypotheses/ hardware/ debug/
    ├── capabilities/cap-*.yaml
    ├── recipes/recipe-*.yaml
    ├── pitfalls/pitfall-*.yaml
    └── hypotheses/hyp-*.yaml

sources/
├── metax/commit-{quant,misc,dist,attn,moe,pd,build,dspark,server,memory}.md
├── metax/source-map-docs.md
└── docs/main-guide.md
```

阅读顺序：

1. 先看 `knowledge/metax/topics/overview.md`（两条分支的基线）和 `differences.md`（cr1/0522/上游差异）。
2. 按问题进入子系统页；每页用 frontmatter 的 `knowledge_scope` 标 common/metax/branch/mixed，mixed 页把共性机制与沐曦补丁分节写。
3. 需要机器过滤时用 capability/pitfall YAML；需要原始证据时看 `sources/metax/commit-*.md`。
4. 总入口：[`topic-common-vs-metax`](knowledge/metax/topics/common-vs-metax.md)（共性/沐曦/分支三张地图）。
5. 机器索引在 `queries/`：按 [topic](queries/by-topic.md)、[capability](queries/by-capability.md)、[symptom](queries/by-symptom.md)、[interface](queries/by-interface.md)、[recipe](queries/by-recipe.md)、[hypothesis](queries/by-hypothesis.md)、[upstream](queries/by-upstream.md) 浏览。
6. 通用机制先查 `knowledge/generic/`，或用 `knowledge_query.py search --platform c500`（`agnostic` 卡会自动匹配）。

## 6. 提交语料（Commit corpus）

### 6.1 Pinned snapshots

| 仓库 | 分支 | Commit | Date | Checkout |
|---|---|---|---|---|
| [MetaX-MACA/sglang](https://github.com/MetaX-MACA/sglang) | `release/v0.5.22-cr1` | [`5e6ce8f91`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e) | 2026-11-24 | `../..`（相对 wiki 根） |
| 同上 | `release/v0.5.22` | [`dab23465`](https://github.com/MetaX-MACA/sglang/commit/dab234654b0630d30c7041d0239154188b20c35c) | 2026-11-24 | `.vscode/metax-sglang-0522` |

机器可读 pin：`data/repos.yaml`。

### 6.2 1,522 条沐曦提交的 pinned 分布

| 可达分支 | 条数 |
|---|---:|
| `release/v0.5.22-cr1` | 49 |
| `release/v0.5.22` | 75 |
| 两条都可达 | 0 |
| 只在历史分支（v0.5.7–v0.5.21、main 等） | 1,398 |
| 有同 Change-Id 的 pinned twin | 113 |
| 主题/描述疑似 supersession | 96 candidate |

**规则**：当前能力、默认值、flag 的结论只引 pinned 可达提交或 pinned 源码行；
历史分支提交只作“曾引入/曾修复”的证据，不能当现状。每条提交都有完整 URL：
`https://github.com/MetaX-MACA/sglang/commit/<hash>`。

### 6.3 台账字段

`data/commit-ledger-metax.tsv`（1,522 行 + 表头）：

| 字段 | 含义 |
|---|---|
| `hash` / `date` / `subject` / `url` | 提交身份与可点击 URL |
| `primary_topic` | quant/misc/dist/attn/moe/pd/build/dspark/server/memory |
| `pinned` | cr1 / 0522 / both / none |
| `branches` | 包含该提交的远端分支 |
| `change_id` / `pinned_twin` | 跨分支同 Change-Id 副本 |
| `supersession` | revert/remove/deprecate 等候选标记 |

校验：行数与 `data/metax_commits.tsv` 一致；`data/commit-coverage-metax.yaml` 的
`primary_counts`、`pinned_counts`、`pinned_twins` 与台账求和一致。

## 7. 共性 vs 沐曦特有 vs 分支

| `knowledge_scope` | 含义 | 例子 |
|---|---|---|
| `common` | upstream SGLang 通用机制/flag；存放在 `knowledge/generic/` 的 mechanism.* 页 | `mechanism.scheduling.chunked-prefill` |
| `metax` | 依赖 `is_maca()` / `MX_*` / `mcoplib` / `mctlassEx` / MACA 驱动或硬件，或沐曦 patch | `cap-w4a8-ll`、`cap-prefill-delayer`、`pitfall-mcoplib-import` |
| `branch` | 只在 cr1 或 0522 之一成立，或页面主体就是分支差异 | `topic-maca-differences`、`pitfall-branch-capability-mismatch` |
| `mixed` | 同页同时有实质 common 与 metax/branch；页首必须有“共性/沐曦差异”对照表 | `attention.md`、`moe.md`、`quantization.md` |

两张入口地图：

- **共性知识**：`knowledge/generic/` 的 103 个机制页 + 6 个概念页；Metax 目录没有纯 common 页，
  `cap-grammar-cache`、`cap-qwen-workspace` 的 upstream 部分以 mixed 页存在。
- **沐曦特有**：`topic-maca-platform`、`topic-maca-build`、`topic-maca-kernels`、
  `cap-w4a8-ll`、`cap-w8a8-ll`、`cap-jit-deepgemm`、`cap-fused-quant`、`cap-eplb-remap`、
  `cap-hicache-maca`、`cap-prefill-delayer`、`cap-load-workers`、`cap-kv-geometry`、
  `pitfall-mcoplib-import`、`pitfall-mooncake-shared-dir`。

## 8. 状态词表（pin-scoped）

| 类型 | 取值 |
|---|---|
| capability | `supported` / `partially_supported` / `internal_only` / `not_exposed` / `unsupported` / `unknown` |
| recipe | `measured` / `reproduced` / `recommended`（只有前两者可带性能结论） |
| hypothesis | `open` / `testing` / `rejected` / `confirmed` |

- `partially_supported` 表示有实质模型/后端/模式缺口，不代表性能已验证。
- `not_exposed` ≠ `unsupported`；`supported` ≠ performance-verified。
- `not-found` 必须说明搜索范围（pin/分支/路径 glob），不等于 upstream 不支持；页面可写 `search_scope`，未写时正文要交代清楚。

## 9. 页面类型与 ID

`source-upstream` / `source-metax` / `source-doc` / `topic` / `hardware` /
`capability` / `recipe` / `pitfall` / `hypothesis`。

ID 前缀：`upstream-*`、`src-*`、`doc-*`、`topic-*`、`hw-*`、`cap-*`、`recipe-*`、
`pitfall-*`、`hyp-*`。字段与约束见 `references/schema.md`、`data/schemas.yaml`。

## 10. 质量门

```bash
python3 scripts/knowledge_index.py build
python3 scripts/knowledge_index.py verify --level full
python3 scripts/kb.py validate
python3 scripts/kb.py index
python3 -m pytest -q tests
python3 scripts/freeze_snapshot.py   # 本地 audit/，gitignore
```

`validate` 检查：

- schema/必填字段、唯一 ID、ID 前缀、标签在 `data/tags.yaml`、
  `sources`/`related`/`capability_ids` 可解析、相对链接可解析；
- source 页的 commit hash 存在、`commit_urls` 与 `commits` 一一对应；
- 台账行数/哈希与 corpus 一致，`pinned_counts`/`pinned_twins` 与台账一致；
- commit coverage 求和、source path `file:line` 在文件范围内、public flag/env 存在；
- 生成索引 freshness。

checkout 缺失时 `validate` 会 WARN 并跳过 commit/行号/flag 检查；此时 “0 errors” 不等于
所有检查都跑了。`freeze_snapshot.py` 在无缓存状态下重跑 gates 并写本地
`audit/snapshot-manifest.json`（文件 SHA-256 + gates 输出）。`audit/` 与 `artifacts/`
都在 `.gitignore` 中，**不进入任何 commit**；索引可用 `knowledge_index.py build` 重建。

## 11. 范围规则（Scope rules）

- 只写 MetaX MACA 版 SGLang；vLLM-MetaX 只做开关/变量对照，不写实现细节。
- 不跨分支推断：cr1 有 ≠ 0522 有。
- 不跨引擎推断：vLLM 有 ≠ SGLang 有；上游有 ≠ 本 fork 有。
- 历史分支提交只作“曾引入”证据；当前状态只引 pinned 可达提交或 pinned 源码。
- build/CI/docs 噪声提交进台账但不进页面；hypothesis 隔离，不引用为事实。
- 性能数字必须带 workload/topology/baseline/metric/concurrency；提交说明里的数字
  标“提交口径”，不当作实测。
- 不写 secret、内部凭据或敏感日志；外部链接注明来源。

## 12. 证据边界

| 项 | 值 |
|---|---|
| cr1 | [`5e6ce8f91`](https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e)，2026-11-24 |
| 0522 | [`dab23465`](https://github.com/MetaX-MACA/sglang/commit/dab234654b0630d30c7041d0239154188b20c35c)，2026-11-24 |
| 最近核验 | 2026-12-03（页面最新 verified_at） |
| 证据形式 | pinned `file:line`、commit URL、文档 URL |
| post-pin | 尚未建立 watch list；pin 之后的新提交不得混入“当前支持” |

## 13. 维护流程

1. 新提交先入 `data/metax_commits.tsv` 与 `data/commit-ledger-metax.tsv`，
   补 `pinned`/`branches`/`change_id`/`pinned_twin`/`supersession`/`url`。
2. 读 diff，判定主题与是否 pinned；只更新受影响页面。
3. 改 pin 后重跑 `scripts/add_commit_refs.py`，再 `scripts/kb.py index`。
4. `validate`、`pytest -q tests`、`freeze_snapshot.py`。
5. 过期页面标 `superseded` 并指向新页；不静默删除。
6. 在 `CHANGELOG.md` 记录本版新增/修正/删除的页面与结论。

## 14. 评审与测试

`audit/` 是本地审计目录，已被 `.gitignore` 排除，**审计产物不进入 commit**。需要复跑时使用：

- `scripts/knowledge_index.py verify --level full`：索引完整性；
- `scripts/kb.py validate`：schema/链接/证据；
- `python3 -m pytest -q tests`：20 个测试（含 acceptance cases）；
- `references/conformance-checklist.md`：结构/检索/质量门检查单；
- `scripts/run-gates.sh`：一次跑完上述门禁。

历史评审记录保留在本地 `audit/` 或外部备份中，不作为版本库内容。

## 15. 本版变更（CHANGELOG）

见 [`CHANGELOG.md`](CHANGELOG.md)。

## 16. 不做什么（Non-goals）

- 不是 upstream SGLang 的实时镜像，不跟踪未 pin 的 commit。
- 不是 benchmark 数据库，不提供可跨模型/跨 GPU 直接比较的分数。
- 不替代 checkout 核验；与源码冲突时以 pinned 源码为准。
- 不做跨引擎优化 taxonomy，不写 NVIDIA/H200 实现细节。
- 不覆盖 `python/sglang/multimodal_gen`（diffusion / MiniMax-H3 / ComfyUI / LTX2.3）子系统；本 wiki 只写 LLM/VLM 服务路径。
- 不把 hypothesis 当事实，不把提交说明里的性能数字当实测。
