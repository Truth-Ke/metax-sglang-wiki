# metax/pitfalls

- [按另一条分支的文档/开关配置：cr1 不是 0522 的超集](pitfall-branch-capability-mismatch.yaml)：按另一条分支的文档配服务：参数被静默忽略、启动报未知参数，或行为与文档不符；典型如按 0522 开 `SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT`、按 cr1 用 torch 2.10 构建 0522，
- [deepep_v2 不能作 draft 后端；显式 draft 后端必须等于 target](pitfall-dspark-deepep-v2.yaml)：DSpark + deepep_v2 配置启动即 `ValueError: DeepEP v2 MoE is not validated as a speculative draft backend`；或显式 `--speculative-
- [cr1 Engram shared 布局每 rank 分配整表 pinned 内存](pitfall-engram-shared-host-mem.yaml)：cr1 + MACA 开 `SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE=1` 且布局保持默认 shared 时，每个 rank 都分配一份整表大小的 pinned host 内存，主机内存随 TP 线性放大，
- [HiCache page-first：group_bytes 不按 16 对齐直接 RuntimeError](pitfall-hicache-group-bytes.yaml)：MACA + 非默认 HostTensorAllocator + page-first 时，若 `group_bytes`（页级 `item_bytes`）不是 16 的倍数，启动抛 `RuntimeError: MACA V4 page-
- [HiSparse 启动约束：page-size 256、static verify、584/1024 行宽](pitfall-hisparse-constraints.yaml)：按 HiSparse 文档随手配参数时启动被拒：page-size 不是 256、DSPARK 用了 dynamic verify、或 C4 行宽不是 584/1024，分别抛不同的 ValueError/断言；不看校验代码很难猜到是哪一条
- [INT8 主 KV 608 B/token 比 FP8 584 B 更大](pitfall-int8-kv-not-smaller.yaml)：把主 KV 从 fp8 改成 int8 以为能省显存，实际每 token 从 584 B 涨到 608 B；小页按 576 B 对齐后折算可达 864 B/token，KV 池容量或可容纳 token 数反而不如预期。
- [导入即失败：mcoplib 硬依赖](pitfall-mcoplib-import.yaml)：在未安装 mcoplib 的环境里 import sglang 或首次 forward 时直接 ImportError；NVIDIA 上移植本 fork 也会触发。
- [Mooncake SSD offload 共享目录：O_CREAT|O_TRUNC 静默截断别的 rank bucket](pitfall-mooncake-shared-dir.yaml)：多个 rank（或跨节点）共用一个 SSD offload 目录时服务能跑但缓存内容错乱、重启后命中旧数据、输出异常，全程没有报错；单 rank 或每 rank 独立目录时正常。
- [PD peer draft 数不等于 gamma+1：swa item length mismatch](pitfall-pd-swa-mismatch.yaml)：PD 分离下 prefill 与 decode 建链后会话被拒，报 `swa item length mismatch for paired/positional entries`；decode 侧或 prefill 侧状态传输的 stri
- [SBO 设备名白名单：首次 forward 才抛 ValueError](pitfall-sbo-device-whitelist.yaml)：开启 SBO combine-down-GEMM 两流重叠后服务能正常启动，但第一个 forward 才抛 `ValueError: Current sbo only support C550/C500`；C600U、OAM、vGPU 或任
- [MX_ENABLE_WARMUP_OUTPUT 默认 True：改变 fake-PD warmup 首 token 并写日志](pitfall-warmup-output-change.yaml)：fake-PD warmup 的首 token 是真实采样值，不是确定性合成值；日志里会打印每个 DP rank 的 warmup 返回文本。依赖 warmup 首 token 复现性的对比/回归脚本会漂移。
