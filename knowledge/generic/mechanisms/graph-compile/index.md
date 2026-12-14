# 通用知识 / Mechanisms / graph-compile

- [CUDA Graph](cuda-graph.md)：A decode step launches hundreds to thousands of small kernels.
- [Runtime Graph Management](runtime-graph-management.md)：Capturing CUDA graphs costs startup time and HBM, and a captured graph is valid only for the exact execution skeleton it recorded.
- [torch.compile](torch-compile.md)：Eager PyTorch issues one kernel per operator and pays Python/dispatcher cost per op.
