# Wiki 设计：知识模型 × Agent 检索

> 本文把两份设计文档整合为一份可执行的共同规范：
>
> - **审计稿** = [`reference/inference-optimization-wiki-audit-v3.md`](reference/inference-optimization-wiki-audit-v3.md)：
>   vLLM + SGLang 推理优化 Wiki 的系统视角、domain/mechanism 分类、页面模型、
>   证据规范、目录架构与验收标准。
> - **检索稿** = [`reference/kernelwiki-query-design.md`](reference/kernelwiki-query-design.md)：
>   KernelWiki 面向 LLM agent 的查询设计——三层架构、frontmatter 即索引、
>   受控词表、可信度分级与生成式索引。
>
> 两份原文完整保留在 `reference/`。本文是二者的关系映射与执行摘要；细项以原文为准，
> 原文冲突时优先采用所服务实例自己的 schema。

## 1. 定位

- **读者是 agent，不是人类浏览器。** 检索稿的第一性原理：agent 用最少轮次、
  以可溯源的方式拿到可信答案。
- **知识页是产品。** 审计稿 §32.1：`mechanisms/`（或实例的 `topics/`）是主入口，
  其他目录只服务检索、证据和排障。
- **检索质量 = 结构化元数据 × 受控词表 × 证据链。** 不做向量库、不做外部索引
  服务；确定性优于相关性排序，可验证性优于覆盖率。

## 2. 共同原则

1. **证据与合成分离。** 检索稿的三层架构：Layer 1 `sources/`（原始 PR/blog/doc）
   → Layer 2 合成知识页 → Layer 3 `queries/` 生成索引。审计稿的目录架构同样把
   `sources/`、机制页、`queries/` 分开，并规定合成页用 `sources:`/行内证据引用
   Layer 1。
2. **每个结论可溯源。** 审计稿 §30.2/§42.2：原子知识点（bullet 或短段）行内挂
   引入/改变该行为的 commit URL，或 pin 的 `path:line`（同时记录文件与符号）。
   检索稿要求页面通过 `sources:` 回溯原始 PR/blog/doc，`--follow-sources` 一键展开。
3. **只写当前最佳形态。** 审计稿 §29：不写演进叙述；历史提交只作“曾引入/曾修复”
   证据。兼容路径仅当它是当前 fallback 时保留，并标 `fallback`/`legacy`；在另一
   regime（TP/PP/DP/EP、prefill/decode、dense/MoE、硬件代际、batch size）仍是
   SOTA 的替代方案保留并注明 regime。
4. **分级可信。** 检索稿：`confidence` = verified > source-reported > inferred >
   experimental；`reproducibility` 阶梯由 validator 强制。审计稿 §30.1 区分 paper /
   blog / docs / source / commit / test / benchmark / issue 各自能证明什么。

## 3. 知识模型（审计稿）

### 3.1 系统视角

- **三个系统平面**（§1.1）：Control Plane（Router/Scheduler/Admission）、
  Data Plane（KV Cache/State）、Execution Plane（Kernel/Backend）。
  优化目录仍按机制组织，但职责边界按三平面说清。
- **完整请求路径**（§1.2）：Request Ingress → Frontend/CPU → Prefill → Decode →
  Postprocess/Streaming，每一段都能落到机制页。
- **四种检索视图**（§1.3/§25）：Prefill、Decode、Cross-phase、
  Frontend/Postprocess。同一机制页可出现在多个视图，不复制正文。
- **“全面”的六个维度**（§0.3）：请求阶段、瓶颈类型、作用范围、模型结构、
  系统资源、证据类型。新机制落进任一维度即可归档，不需要重构目录。

### 3.2 Domain 地图

审计稿 §3–§24 定义 D00–D21，§32.2 给出落地目录：

| Domain | 主题 | Domain | 主题 |
|---|---|---|---|
| D00 | Fundamentals & Cost Model | D11 | Communication & Overlap |
| D01 | Request Frontend & CPU Path | D12 | Disaggregated & Multi-stage Serving |
| D02 | Parallelism & Sharding | D13 | Router & Control Plane |
| D03 | KV Cache & Runtime State | D14 | Multi-tenant & Adapter Serving |
| D04 | Scheduling & Batching | D15 | Multimodal Serving |
| D05 | Attention Architecture & Algorithms | D16 | Embedding / Pooling / Reranking |
| D06 | MoE Execution | D17 | Sampling & Structured Output |
| D07 | Speculative Decoding | D18 | Weight Loading & GPU Memory |
| D08 | Quantization | D19 | Input Reduction & Semantic Cache（adjacent） |
| D09 | Kernel & GPU Execution | D20 | Observability & Diagnosis |
| D10 | Graph & Compilation | D21 | Reliability, Capacity & Control |

跨域关系（uses/requires/implements/alternative_to/measured_by/failure_mode）
定义在 §27，页面用 `Related Mechanisms` 链接而不是复制正文。

### 3.3 页面粒度

- **一个机制一页，vLLM/SGLang 同页**（§29）。只有独立算法、独立数据结构、
  独立成本模型、明显实现差异或独立失败边界等，才拆子页。
- 判定规则（§28）：满足“独立算法/数据结构、独立 I/O 与状态变化、独立瓶颈或
  成本模型、两框架实现差异、被多机制复用、独立配置/兼容性/失败模式、独立
  benchmark”任意两项才独立成页。
- 五种页面类型：`mechanism`、`implementation`（默认并入 mechanism 章节）、
  `recipe`、`pitfall`、`experiment`。
- Mechanism 页固定 15 节（§29.1/§42.1）：Problem、First Principles、Mechanism、
  Algorithm/Dataflow、Data Structures/Tensor Layout、Cost Model、
  When It Helps / When It Does Not、vLLM Implementation、SGLang Implementation、
  Comparison、Configuration/Compatibility、Failure Modes/Diagnostics、
  Performance Evidence、Related Mechanisms、Sources。

### 3.4 原子知识点

- 以 bullet 或短段为一个知识单元，末尾挂证据（§42.2）：
  commit URL 或 pin 的 `path:line`；一个知识点可挂多个 commit。
- 不建 provenance 表、不建 per-commit 页面、不写每页审阅者字段。
- 性能数字必须带 `gpu/dtype/shape/metric/value/source` 六字段；未实测标
  “待验证”，提交说明/注释里的数字标“提交口径”，不得当作测量值。

## 4. 检索模型（检索稿）

### 4.1 五个互补入口

| 入口 | 命令/路径 | 解决的问题 |
|---|---|---|
| 统一搜索 | `query.py "<自然语言>"` | 不知道页面在哪 |
| 按 ID 取页 | `get_page.py <id\|path> [--follow-sources]` | 已知页面，展开证据链 |
| 正则全文 | `grep_wiki.py "<regex>"` | 精确符号/报错 |
| 生成索引 | `queries/by-*.md` | 浏览、过滤、枚举 |
| Primer/Schema | `references/primer.md`、`references/schema.md` | 主题地图、字段速查 |

### 4.2 frontmatter 即索引

- 不建外部索引服务。`query.py` 直接扫描全部页面，按
  **title 10 分 > tags 5 分 > body 最多 3 分** 打分；alias 展开后取最高分。
- 过滤维度：type / tag / domain / framework / phase / confidence / limit /
  compact / paths-only（实例可扩展，如 hardware、status）。
- 页面 tags 必须来自受控词表；新 tag 先注册词表再使用。

### 4.3 受控词表与别名

- `data/tags.yaml`：domain、mechanism family、phase、bottleneck、scope、
  model pattern、framework、hardware 等受控标签。
- `data/aliases.yaml`：中英文别名/缩写归一（如 `DCP`↔`Decode Context
  Parallelism`、`UMMA`→`tcgen05`、`B200`→`sm100`）；查询与过滤都做展开。
- 检索失败的最大原因是词汇不匹配，因此 alias 是检索层的一等公民，不是注释。

### 4.4 生成式索引

- `queries/` 全部由 `generate-indices.py` 从 frontmatter 重建，禁止手改。
- 典型索引：by-domain、by-mechanism、by-problem、by-framework、by-tag、
  by-phase；实例可增加 by-symptom、by-capability、by-hypothesis 等。
- 入口必须与内容同源，否则“全面”会腐烂成过期清单。

### 4.5 输出契约

1. 引用页面 ID 与路径。
2. 每个原子结论带 commit URL 或 pin 的 `path:line`。
3. 标注 confidence；`inferred`/`experimental` 必须显式说明。
4. 性能声明带六字段；无实测返回 unknown 或“待验证”。
5. 找不到时返回 unknown，不推测；`not-found-at-pin` ≠ `unsupported`。

## 5. 证据与版本纪律

- **Pin**：每次正式研究记录真实 commit（vLLM/SGLang 的主 pin，MetaX 的
  cr1/0522 两个分支 pin）；不编造 SHA。
- **证据类型与实现状态分离**（审计稿 §30.3/§30.4）：`implemented` / `partial` /
  `experimental` / `deprecated` / `not-found-at-pin` / `unknown` 是状态；
  paper/docs/source/commit/test/measured/hypothesis 是证据类型。二者不合并成一个字段。
- **commit 证明“谁改的”，`path:line` 证明“现在是什么”**；只读 commit message
  不足以断言当前行为。
- **MetaX 隔离**：MetaX commit、`MX_*` 默认值与专属路径只出现在 `metax/`
  （或 MetaXWiki 自己的子树）；主树零 MetaX 内容。
- **分支是第一条轴**：cr1 与 0522 互不为祖先，任一结论必须说明属于哪条分支；
  历史分支提交只作“曾引入/曾修复”证据。

## 6. 质量门

| 门 | 工具 | 通过标准 |
|---|---|---|
| Schema/链接/词表 | `validate.py` / `kb.py validate` | 0 error；tag 已注册；必填字段齐全 |
| 生成索引 | `generate-indices.py` / `kb.py index` | 与 frontmatter 同源 |
| Commit 证据 | `check_commit_urls.py` / 台账 | 全部 URL 可解析，0 missing |
| 源码证据 | `check_path_lines.py` | 全部 `path:line` 在 pin 内可解析 |
| 检索验收 | `run_eval.py` / `eval/queries.yaml` | 20 正向 + 5 负向全部通过；负向返回 unknown |
| 物理隔离 | `status.py` / 审计 | 主树 0 MetaX 泄漏 |
| 交叉复核 | 独立 reviewer 重读 diff | 每条 claim 回源码/pin 核验 |

审计稿 §35 还规定分类覆盖、单页内容质量与 agent 使用三类验收；§48 规定 commit
台账行数、优化相关 commit 全文精读、每个原子知识点有证据、Review 1/2 通过、
MetaX 隔离、git 工作树干净。

## 7. 单 wiki 实例

### 7.1 合并后的 MetaXWiki

- 规范：同一条“证据 → 合成 → 索引”流水线，一个仓库同时承载通用与 MetaX 特化。
- 目录：`knowledge/generic/`（concepts + mechanisms）+ `knowledge/metax/`
  （topics/capabilities/pitfalls/debug/recipes/hypotheses/hardware/unique-changes）
  + `sources/` + `governance/` + `queries/` + `scripts/`。
- 页面类型：通用 15 节 mechanism；MetaX 用 `topic`、`capability`、`recipe`、
  `pitfall`、`debug`、`hypothesis`、`hardware`、`unique-change`。
- 第一条轴是分支：cr1 / 0522；每条结论标 `knowledge_scope`，共性机制与沐曦特有
  分开，不把 upstream 机制写成沐曦结论。
- 证据等级：`source_verified` > `commit_verified` > `doc_verified` >
  `synthesized`；性能结论只允许来自 measured/reproduced。
- 查询：cannbot 同构的 `knowledge_query.py discover|search` + MCP
  `discover|search|read_card`；索引 `queries/by-*.md` 由 `kb.py index` 生成；
  全量提交台账 `data/commit-ledger-metax.tsv`。
- 本文所在 `docs/` 是设计依据；`docs/reference/` 保留两份原文快照。

## 8. 源映射

| 本文主题 | 审计稿 | 检索稿 |
|---|---|---|
| 定位与第一性原理 | §0、§32.1 | 第一性原理、一句话总结 |
| 系统视角与 domain 地图 | §1、§3–§27、§32.2 | — |
| 页面粒度与模板 | §28、§29、§42 | 页面类型与必填字段 |
| 原子知识点与证据 | §30、§42.2 | provenance、输出契约 |
| 检索入口与打分 | §31、§43 | Path 1–5、query.py |
| 受控词表/别名 | §43.3 | 受控词表与别名消解 |
| 生成索引 | §43.4、§32.7 | 索引是生成的 |
| 可信度/可复现性 | §30.3/§30.4 | confidence、reproducibility |
| 质量门与验收 | §35、§44、§48 | validator/输出契约 |
| MetaX/分支隔离 | §29、§32.8、§42.4、§46 | —（实例扩展） |

## 9. 维护

- `reference/` 中的两份原文是 2026-12-08 的快照；原文更新后应同步替换并在此
  记录日期。
- 本文只写两份原文已有的原则，不新增规范；实例特有规则以各自 `AGENTS.md` /
  `CLAUDE.md` / `references/schema.md` 为准。
