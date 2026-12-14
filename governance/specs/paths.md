# 路径 Profile

```
knowledge/
├── generic/
│   ├── concepts/            # 通用成本模型
│   └── mechanisms/<domain>/ # 通用机制，按 domain 分目录
└── metax/
    ├── topics/              # 分支/子系统综合页（md）
    ├── capabilities/        # 能力矩阵（yaml）
    ├── pitfalls/            # 坑（yaml）
    ├── debug/               # 排障流程（yaml/md）
    ├── recipes/             # 部署配方（yaml）
    ├── hypotheses/          # 未验证假设（yaml）
    ├── hardware/            # 硬件画像（md）
    └── unique-changes/      # 历史/独特改法（md）
```

- 目录名 kebab-case；卡片文件名小写 snake/kebab，保持既有命名。
- 一个事实只维护一张卡；跨域复用用链接，不复制正文。
- MetaX 内容只允许出现在 `knowledge/metax/` 与 `sources/metax|docs/`。
