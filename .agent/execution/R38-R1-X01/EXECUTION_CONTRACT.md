# X01 exact execution
Base cb0431cc3bc5f06e5bf29b62c21d94e4b57d0b16; A01 #69/7524180373; active scope #30/7523601987.

- 继承EXP264/287量化桥及原始权重身份；选择一个等/减总字节的静态Q4/Q6/Q8布局候选，优先原生tensor/bank粒度；同bank专家不同精度仅在实际kernel/布局支持且计入分组/索引开销后可用；保留router/adapter/gate精度；禁止从低精度反量化冒充高精原权重。
- 真实权重来源、净存储计数、数值与kernel支持；无真实布局NO_GO；不运行时动态切换量化。
- Aggregate task cap: {"cpu_min":30,"gpu_min":0,"new_free_generation_requests":0}; includes all actual attempts and controls.

Writes: docs/research/r38-r1/x01/, scripts/r38_r1/x01/, tests/r38_r1/x01/, mtpruning/r38_r1/quant/
CPU/GPU caps include attempts; #27 separate actual lease; no protected data, no Omni training/table/parameter fitting. Eval roles only under exact original contract. No product qualification.
