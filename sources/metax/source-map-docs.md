---
id: src-metax-docs
title: MetaX sglang 素材文档与证据索引
type: source-metax
repo: metax-sglang
commit: 5e6ce8f91a491df888b9fe07d4339f534c1bfd5e
paths:
  - MetaX-GPU-vLLM-硬件与实战避坑指南.md
  - metax-sglang-capabilities.md
  - metax-sglang-dev-differences.md
  - metax-sglang-commits/00-INDEX.md
  - metax-sglang-commits/coverage.tsv
  - metax-sglang-commits/all-metax-enriched.tsv
  - metax-sglang-commits/review-log.md
  - metax-sglang-commits/clusters/attn.md
  - metax-sglang-commits/clusters/build.md
  - metax-sglang-commits/clusters/dist.md
  - metax-sglang-commits/clusters/dspark.md
  - metax-sglang-commits/clusters/memory.md
  - metax-sglang-commits/clusters/misc.md
  - metax-sglang-commits/clusters/moe.md
  - metax-sglang-commits/clusters/pd.md
  - metax-sglang-commits/clusters/quant.md
  - metax-sglang-commits/clusters/server.md
  - metax-sglang-commits/clusters/attn.tsv
  - metax-sglang-commits/clusters/build.tsv
  - metax-sglang-commits/clusters/dist.tsv
  - metax-sglang-commits/clusters/dspark.tsv
  - metax-sglang-commits/clusters/memory.tsv
  - metax-sglang-commits/clusters/misc.tsv
  - metax-sglang-commits/clusters/moe.tsv
  - metax-sglang-commits/clusters/pd.tsv
  - metax-sglang-commits/clusters/quant.tsv
  - metax-sglang-commits/clusters/server.tsv
  - metax-sglang-commits/part-1-dsv41-kernels.md
  - metax-sglang-commits/part-2-sbo-w4a8-pdl.md
  - metax-sglang-commits/part-3-deepep-moe-eplb.md
  - metax-sglang-commits/part-4-quant-moe.md
  - metax-sglang-commits/part-5-dsv4-attn-kv.md
  - metax-sglang-commits/part-6-dspark.md
  - metax-sglang-commits/part-7-pd-hicache.md
  - metax-sglang-commits/part-8-server-runtime.md
  - metax-sglang-commits/part-9-build-kernels.md
  - metax-sglang-commits/part-10-dsv4-opt.md
tags: [source, commit-corpus, architecture, build, serving, quantization, moe, attention, pd-disaggregation, speculative, hardware, capability]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_url: https://github.com/MetaX-MACA/sglang/commit/5e6ce8f91a491df888b9fe07d4339f534c1bfd5e
---
# MetaX sglang 素材文档与证据索引

这批文档是 MetaX Wiki 的素材来源，基线为 `release/v0.5.22-cr1`（5e6ce8f9）与 `release/v0.5.22`（dab23465）两线对照；所有行号与开关都按所标分支的 tip 取得。

## 各文档提供什么证据

- **主指南**：硬件、驱动/容器、显存分配、互联、算子与编译器、性能行为、运维与风险；为 wiki 的 `hw-*` 与平台坑提供硬件侧事实。
- **能力索引**：按 attention/indexer、MoE/DeepEP、量化、KV/显存、DSpark、PD/HiCache、服务、构建、分布式、misc 列出每项能力的最新最佳版本、开关、代码位置与限制；是 `cap-*` 与 `topic-maca-*` 的主证据。
- **开发差异**：分支流程、`is_cuda()` 在 MACA 为真、两套平台 API、warp=64、无 PTX、PDL（JIT 恒关；MACA AOT 恒关，NVIDIA SM90+ AOT 默认开）、AOT/JIT、量化与通信差异；是 `topic-maca-differences` 与平台坑的直接依据。
- **00-INDEX 与 coverage.tsv**：1,522 个沐曦 commit 的覆盖台账、10 个主题簇计数与分支分布；是 `upstream-metax-*` 源页的 commit_count 与分簇口径。
- **clusters/*.md 与 *.tsv**：10 个主题簇的逐行 triage、保留/丢弃原因与代表 commit；`*.tsv` 保留原始 hash/date/branches/subject，`*.md` 是「最新最佳」结论。
- **part-1 ~ part-10**：对 cr1 领先 commit 的逐条解读，覆盖 DSV4.1 kernel、SBO/W4A8/PDL、DeepEP/MoE/EPLB、量化、attention/KV、DSpark、PD/HiCache、server/runtime、build/kernel、DSV4 优化。
- **review-log.md**：两轮互审记录与主审结论，说明各簇条目的复核状态；不构成 GPU 实测证据。

## 使用边界

- 素材只描述 cr1 与 0522 的当前最佳形态，不写演进过程；分支不互为祖先，引用前先确认目标分支。
- 未跑 GPU 的结论保留“待验证”标记；性能数字若只来自提交说明或注释，保留原始口径，不当作实测。
- 素材中的行号会随分支 tip 漂移；wiki 页面应重新对 `5e6ce8f9`/`dab23465` 核对后再引用。

## 相关页面

- 总览与分支基线：`topic-maca-overview`、`topic-maca-differences`。
- 提交语料：`upstream-metax-attn`、`upstream-metax-build`、`upstream-metax-dist`、`upstream-metax-dspark`、`upstream-metax-memory`、`upstream-metax-misc`、`upstream-metax-moe`、`upstream-metax-pd`、`upstream-metax-quant`、`upstream-metax-server`。
