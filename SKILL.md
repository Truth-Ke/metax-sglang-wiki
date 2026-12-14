---
name: MetaXWiki
description: Use when working with SGLang/vLLM inference optimization or the MetaX (沐曦) MACA fork — generic mechanisms (TP/PP/DP/EP, KV cache, scheduling, attention, MoE, quantization, communication, PD) plus MetaX branch differences between release/v0.5.22-cr1 and release/v0.5.22, W4A8/W8A8/FP8/INT8, DeepEP, EPLB/SBO, DSV4/DSA, DSpark, PD/HiCache/Mooncake, build/kernel constraints, and known pitfalls. Do NOT use for other engines or NVIDIA H200 specifics beyond necessary comparison.
argument-hint: "[natural-language-question] | [--type mechanism|topic|capability|pitfall] | [page-id]"
allowed-tools: "Bash Read Grep Glob"
---

# MetaX MACA sglang Wiki

查询一个带代码证据的 MetaX sglang 知识库：分支差异、能力开关、已确认的坑、推荐部署配置和未验证假设。仓库根目录就是技能目录，脚本会自己解析根路径。

## 何时使用

- “cr1 和 0522 有哪些能力不同？” → `topic-maca-differences`。
- “W4A8 为什么必须 low_latency？” → `cap-w4a8-ll`、`topic-maca-moe`。
- “PD 报 swa item length mismatch” → `pitfall-pd-swa-mismatch`。
- “C550 能不能跑 FP4/FP8？” → `hw-c550`、`hyp-c550-fp4`。
- “HiCache/Mooncake 怎么配？” → `cap-hicache-maca`、`cap-mooncake-ssd`、`recipe-hicache-mooncake`。
- “vLLM 的 prefix cache / chunked prefill / TP 通信怎么工作？” → `knowledge/generic/mechanisms/` 下对应机制页。

**不要**用于其它引擎或 NVIDIA H200 的问题；也不要把一条分支的能力推断到另一条分支。
范围以框架层为主（服务、调度、PD/HiCache、并行拓扑、量化分派、启动参数与失效模式）；
算子 kernel 与通信库的内部实现不在主范围，只在它们改变框架可见行为时查接口与约束。

## 查询方式（cannbot-knowledge 同构）

先确认目标平台（c500 / c550 / c600u；通用知识用 `agnostic`），再检索；缺平台且无缺省配置时
`search` 会 fail-closed 报错，不会混合平台结果。

```bash
python3 scripts/knowledge_index.py build
python3 scripts/knowledge_query.py discover --json
python3 scripts/knowledge_query.py search "PD peer draft 怎么设" --platform c500 --branch cr1 -k 5
python3 scripts/knowledge_query.py search "DataCopy" --platform c500 --match literal
python3 scripts/knowledge_query.py search "显存不足" --platform c550 --type pitfalls --text
```

- `search` 只返回候选卡定位符（path/title/description/score），不是答案；必须读卡全文。
- CLI 无 `read_card`；MCP 提供 `discover/search/read_card`，或本地读取 `local_path`。
- 缺省平台可写 `.metaxwiki/knowledge.env` 的 `METAXWIKI_KNOWLEDGE_PLATFORM`。

兼容旧入口：

```bash
python3 scripts/kb.py query "<问题>" --limit 8
python3 scripts/kb.py get <id> --follow-sources
python3 scripts/kb.py grep "<regex>" --only knowledge
python3 scripts/kb.py matrix
python3 scripts/kb.py validate
```

## 输出约定

1. 引用页面 ID 与路径，例如 `cap-pd-peer-draft`、`knowledge/metax/capabilities/cap-pd-peer-draft.yaml`。
2. 先给分支（cr1 / 0522）和开关默认值，再给机制。
3. 每条结论跟 `file:line` 或 commit；没有实测的性能数字标“待验证”。
4. 坑必须给症状、根因、诊断、修复、受影响分支。
5. 不把 hypothesis 当事实；给最便宜的验证方法。
6. 不写其它引擎或 H200 细节，只做必要对照。

## 内容

- 15 个主题页：总览、平台、构建、内核、attention、KV/显存、量化、MoE、投机、PD/HiCache、服务、分布式、差异、部署清单、共性/沐曦地图。
- `knowledge/metax/`：26 个能力 YAML、11 个坑、4 个推荐配置、2 个未验证假设、15 个主题页、3 个硬件页。
- `knowledge/generic/`：通用 vLLM/SGLang 机制（103 个机制页 + 6 个概念页）。
- 12 个源页：10 个提交语料页 + 1 个文档地图 + 1 个文档来源。
- 全量台账：`data/metax_commits.tsv`、`data/commit-ledger-metax.tsv`（1,522 条沐曦提交）。
- 知识卡总数以 `knowledge_query.py discover --json` 为准。

## 质量门

```bash
python3 scripts/knowledge_index.py build
python3 scripts/knowledge_index.py verify --level full
python3 scripts/kb.py validate
python3 -m pytest -q tests
```
