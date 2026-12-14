# Wiki 设计文档

本目录存放 MetaXWiki 的**设计依据**，由两份原始设计文档整合而来：

| 文件 | 内容 | 角色 |
|---|---|---|
| [`wiki-design.md`](wiki-design.md) | 整合稿：知识模型（系统视角、domain 地图、页面粒度、15 节模板、原子知识点）+ Agent 检索模型（五入口、frontmatter 即索引、受控词表、生成索引、输出契约）+ 证据/版本纪律 + 质量门 + 两个实例的映射 | 先读这一份 |
| [`reference/inference-optimization-wiki-audit-v3.md`](reference/inference-optimization-wiki-audit-v3.md) | 《vLLM + SGLang Inference Optimization Wiki — Completeness Audit & Taxonomy v3》原文（2026-12-02） | 知识模型与验收的完整规范 |
| [`reference/kernelwiki-query-design.md`](reference/kernelwiki-query-design.md) | 《KernelWiki 查询设计》原文（2026-12-03） | Agent 检索与服务链路的第一性原理 |

## 怎么读

- **想知道“页面应该长什么样、证据怎么挂”**：读整合稿 §3–§5，需要细节时查审计稿
  §28–§30、§42。
- **想知道“agent 怎么找到页面、索引怎么生成”**：读整合稿 §4，需要细节时查检索稿
  与审计稿 §31、§43。
- **想验收一个 Wiki 实例**：读整合稿 §6，对应审计稿 §35、§44、§48。
- **想知道合并后的单 wiki 怎么落地**：读整合稿 §7（MetaXWiki：通用 + MetaX 特化）。

## 与仓库其他文档的关系

- MetaXWiki 自己的页面 schema、分支轴与证据等级以
  [`../references/schema.md`](../references/schema.md) 和
  [`../CLAUDE.md`](../CLAUDE.md) 为准；本目录解释这些规则的设计来源。
- 通用机制页的写作规则沿用整合稿 §3–§5；MetaX 页以 `references/schema.md` 为准。
- `reference/` 是原文快照（2026-12-08 复制）；原文更新后应同步替换并更新本页日期。
