---
id: upstream-metax-server
title: MetaX 服务与 runtime 提交（69 条）
type: source-upstream
repo: metax-sglang
commit_count: 69
date_range: 2026-01-06..2026-11-03
commits:
  - b2ae6b91d
  - 2da3679ca
  - c5ea4d4e7
  - e9b7edbca
  - 608509ae0
  - 1c299bc4a
  - d9847dd2f
  - 8f21c2a61
tags: [source, commit-corpus, serving, observability, health, benchmark, reliability, cr1, v0522, maca]
captured_at: '2026-11-26'
confidence: source-reported
repo_url: https://github.com/MetaX-MACA/sglang
head_commit: '5e6ce8f91a491df888b9fe07d4339f534c1bfd5e'
commit_urls:
  - https://github.com/MetaX-MACA/sglang/commit/b2ae6b91d
  - https://github.com/MetaX-MACA/sglang/commit/2da3679ca
  - https://github.com/MetaX-MACA/sglang/commit/c5ea4d4e7
  - https://github.com/MetaX-MACA/sglang/commit/e9b7edbca
  - https://github.com/MetaX-MACA/sglang/commit/608509ae0
  - https://github.com/MetaX-MACA/sglang/commit/1c299bc4a
  - https://github.com/MetaX-MACA/sglang/commit/d9847dd2f
  - https://github.com/MetaX-MACA/sglang/commit/8f21c2a61
---
# MetaX 服务与 runtime 提交语料

`data/commit-ledger-metax.tsv`（`primary_topic=server`） 共 69 条提交，归并 17 族后保留 4 条、丢弃 65 条；逐条 triage 见 `data/commit-ledger-metax.tsv`（`primary_topic=server`）。

## 保留主线

- **Warmup 输出 / fake-PD handoff**：PD warmup 按 DP rank 打印 `/generate` 响应，单机打印 `res.text`，fake-transfer warmup 提交真实采样 `output_id[0]`；`MX_ENABLE_WARMUP_OUTPUT` 在两线现行默认 True（`python/sglang/srt/environ.py:753`），由 CCPM-10525 显式改写。
- **Healthcheck 超时**：uvicorn 多进程 supervisor ping worker 的超时默认 10s 提到 60s，避免多 tokenizer worker 并发冷启动被误杀；`SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT=60`（`python/sglang/srt/environ.py:341`）。
- **P50 TTFT**：serving benchmark 增加 `p50_ttft_ms` 字段/控制台/JSON，数值与 Median 相同；构造点均为关键字传参（`python/sglang/benchmark/serving.py:1051`）。
- **权重加载线程数**：DeepSeek V2/V3 公共 loader 与 V4 loader 的 `ThreadPoolExecutor` 限并发默认 4；`SGLANG_LOAD_MODEL_WORKERS=4`（`python/sglang/srt/environ.py:328`），`<=0` 回退 Python 默认 `min(32, cpu+4)`。
- **PP logprob metadata 留 CPU**：PP 输出 logprob 的嵌套 tensor 在进入 pickle metadata 通道前同步拷到 CPU，避免接收 rank 反序列化时打开发送端 CUDA 设备导致首个 rich logprob 请求挂死（`python/sglang/srt/managers/utils.py:287-296`）。

## 分支边界

- 4 条保留在 cr1 与 0522 的提交树逐字节相同，差异只在行号与 `MX_ENABLE_WARMUP_OUTPUT` 的重写提交（cr1 b1872104 / v22 233931f52）。
- `MX_ENABLE_WARMUP_OUTPUT` 提交时默认 False，两线现行默认都是 True；想回旧行为必须显式 `=0`，且默认开会把 warmup 文本写进日志。
- healthcheck 只在 `--tokenizer-worker-num>1` 的 uvicorn supervisor 生效；http2 多 worker 走 Granian，等价超时未验证。
- `SGLANG_LOAD_MODEL_WORKERS` 的 0 不是“串行”，只回退默认并发；每个 TP/PP rank 各建一个池。

## 相关页面

- 能力：`topic-maca-serving`、`topic-maca-build`、`topic-maca-deploy-checklist`。
- 坑：`pitfall-warmup-output-change`；健康检查超时与 PP logprob 挂起的机制见 `topic-maca-serving`。
