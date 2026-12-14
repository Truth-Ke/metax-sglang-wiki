# 主题页模板

`topic-maca-*` 页面按下面的顺序写。先讲机制，再讲开关和代码，最后讲限制、坑和分支差异。

```markdown
---
id: topic-maca-example
title: 一句话标题
type: topic
scope:
  engine: sglang-maca
  backends: [maca]
  hardware: [c500, c550, c600u]
tags: [architecture, maca]
confidence: verified
evidence_level: source_verified
verified_at: 'YYYY-MM-DD'
related: [topic-maca-overview]
sources: [upstream-metax-example, src-metax-docs]
capability_ids: []
---

# 标题

开头一段说清这页解决什么问题、覆盖哪条分支。

## 机制

- 结论一句。
- `file:line` 证据；必要时给调用链。

## 开关与默认值

| 开关 | 默认 | 作用 | 分支 |
|---|---|---|---|

## 限制与坑

- 指向 `pitfall-*`；写清症状与规避。

## 分支差异

- cr1：……
- 0522：……
```

要求：

1. 每个结论都要有 `file:line` 或 commit；行号必须在所写分支存在。
2. 不写“以前是 X，后来改成 Y”；只写当前形态，历史进源页 triage。
3. 性能数字没有实测就写“待验证”，并给原始口径。
4. `related` 指向具体页面，不写空泛的“相关文档”。
5. 不手写 provenance 尾注。
