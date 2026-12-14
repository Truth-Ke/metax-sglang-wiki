# CHANGELOG

## 2026-12-11 — 范围收敛：只保留框架层沐曦差异

### 变更

- 移除本地环境与当前代码缺陷类页面 21 个（pitfall 14、hypothesis 6、source-doc 1），
  不保留逐条缺陷叙述；被删主题不再以改写形式回流。
- `recipe-dsv4-w4a8-tp8-pd` 改为只保留 commit/code 可证的配置门控与失效约束，去掉事故场景与未复核数字。
- Metax 能力页中的算子/通信库内部细节压缩为框架可见的接口、开关与约束；kernel 内部实现不再作为结论。
- 修正 README/SKILL/index 的页面计数、失效引用与机器相关路径。

### 质量门

- `python3 scripts/kb.py validate` → `OK: 182 pages, 182 ids, 91 tags, 0 errors`
- `python3 -m pytest -q tests` → `20 passed`

## 2026-11-27 — 逐提交审查与结构整改

### 新增

- `topic-common-vs-metax`：共性 / 沐曦特有 / 分支知识地图，作为两张入口地图的总览。
- `audit/wiki-conformance-checklist.md`：按“好 wiki 十方面”与 LMDeployWiki README 整理的检查单。
- `audit/commit-review-shards/`：1,522 条沐曦提交的 10 个分片，含完整 URL、pinned 可达性、分支、
  Change-Id 与 pinned twin。
- `audit/commit-review-r1-*.md`：第 1 轮逐提交审查报告（每条提交带 commit URL）。
- `audit/wiki-conformance-r1.md`：README / 结构 / 检索 / 质量门审查。
- `CHANGELOG.md`：本文件。

### 变更

- `README.md` 按 LMDeployWiki README 骨架重写：生成方式、安装 skill、内容地图、知识树、
  commit corpus、共性/沐曦范围、状态词表、质量门、证据边界、维护流程、非目标。
- `data/commit-ledger-metax.tsv` 升级为 11 列（hash/date/subject/url/primary_topic/status/
  pinned/branches/change_id/pinned_twin/supersession）；旧版备份在
  `audit/commit-ledger-metax-v1.tsv`。
- `data/commit-coverage-metax.yaml` 增加 `pinned_counts` / `pinned_twins` /
  `supersession_candidates`；`validate` 校验其与台账一致。
- `data/aliases.yaml` 增加 OOM / TTFT / prefix-cache-hit / APC / DCP / DSV4 中英文别名；
  查询改为整组同义词扩展，`cr1 vs 0522` 定向到 `topic-maca-differences`。
- `scripts/kb.py`：新增 `query --scope common|metax|branch|mixed`；`get --body-only` 中文不再转义；
  新增 `knowledge_scope` 校验。
- `tests/test_kb.py`：新增 acceptance query top-3、中文可读性、scope 过滤、台账 11 列断言。

### 待完成

- 第 1 轮剩余分片（quant-1、misc-1、dist-1、build/dspark/server/memory）收齐后做第 2 轮交叉复核。
- 逐条应用 `audit/knowledge-scope-map.yaml` 的 `knowledge_scope`。
- 按 `audit/commit-review-fix-backlog.md` 修页面：缺失开关、分支归属、superseded、provenance。
- provenance footer 分 `pinned evidence` 与 `corpus history`；历史分支提交不放进“current”证据。

## 2026-11-27 — 第 2 轮交叉复核与修复

### 评审

- `audit/commit-review-r2-cross-01..05.md`：5 组交叉复核，覆盖 quant、misc、dist、attn/moe、pd/build 共 10 份
  第 1 轮报告；必查 findings 与 special verdict 行未发现 FALSE_POSITIVE，少量 NEEDS_QUALIFICATION 已按证据修正。
- `audit/wiki-conformance-r2.md`：README/结构/检索/质量门复核，总判 PARTIAL；P0 项已在本轮修复。

### 变更

- provenance 分流：`_provenance.py` / `_ledger.py` 按台账把 pin 可达证据写进 `commit_refs_pinned`，
  只把正文明确引用、且不在 pin 上的历史提交写进 `commit_refs_corpus`；Markdown 页脚分
  “Pinned evidence” 与 “Corpus history”。79 个知识页已重生成。代表提交仍保留在 `sources/metax/` 源页，
  页面级 footer 只列本页实际引用的 commit。
- `validate` 新增：pinned/corpus 精确集合校验、commit URL 必须在台账、`supersession_candidates`
  与台账一致、禁止 `file://`/绝对本地链接；`query --json`、`status`、`matrix` 增加 `knowledge_scope`。
- `knowledge_scope` 落地 79 个知识页（含新增页）；`audit/knowledge-scope-map.yaml` 同步。
  `cap-hisparse` 改为 `mixed`，`cap-numa` 改为 `branch`。
- 内容修复：按 cr1/0522 的代码与提交校正 attention、KV、MoE、PD/HiCache、量化与平台页的
  分支归属、默认值与 `knowledge_scope` 分类。
- 检索：APC 命中 `topic-maca-kv-memory`；`cr1 vs 0522 --scope branch`、`DeepEP normal --scope mixed` 回归通过。
- README/SKILL 更新为 93 页、24 pitfall、14 tests；`file://` 本地绝对链接改为相对路径，validator 拦截。
- `freeze_snapshot.py` 记录父仓库 HEAD、`git_toplevel` 与 `wiki_gitignored`，不再依赖 wiki 自身 `.git`。

### 质量门

- `python3 scripts/kb.py validate` → `OK: 93 pages, 93 ids, 91 tags, 0 errors`
- `python3 -m pytest -q tests` → `14 passed`
