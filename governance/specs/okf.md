# OKF Bundle 契约

- `knowledge/` 是唯一知识正文根，也是唯一 OKF Bundle root；`knowledge/index.md` 声明
  `okf_version: "0.2"`，其他 `index.md` 不带 frontmatter。
- `knowledge/` 下除 `index.md` 外的 Markdown 都是 Concept document；frontmatter `type`
  是 OKF 类型，目录名是路径 Profile，两者不能混用。
- 每个目录都有 `index.md`，完整列出直接子目录与直接知识卡，只做导航，不参与检索。
- Concept 间链接必须解析到 Bundle 内的现有文件；前导 `/` 以 Bundle 根解析。
- 图谱是从卡片链接派生的产物，写到 gitignored 的 `artifacts/graphs/`，不回写卡片。
- `sources/`、`scripts/`、`tests/`、`governance/`、`docs/` 不属于 Bundle。
