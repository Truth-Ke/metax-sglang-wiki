# Frontmatter 契约

必填：`id`、`type`、`title`、`description`、`status`、`sources`、`platforms`。

- `status`：生命周期 `stable | draft | deprecated`。能力页的“支持状态”写在
  `support_status`（或原有 `status: supported`，由索引归一为 stable + support_status），
  两者不能混用。
- `sources`：`{resource, role}` 列表；MetaX 卡可继续用 source id 字符串，索引会解析成
  对应 source 页的 commit/文档 URL。
- `platforms`：`c500 | c550 | c600u | agnostic`；通用机制卡用 `agnostic`。
- `branch`：MetaX 卡专用，`cr1 | v0522`。
- `versions`：`{vllm: <pin>, sglang: <pin>}`。
- `verified`：真实发生的复核事件 `{by, at, how}`；`stable` 不等于 `verified`。
- 原子知识点的证据可以留在正文（commit URL / `path:line`），索引不解析正文证据。
