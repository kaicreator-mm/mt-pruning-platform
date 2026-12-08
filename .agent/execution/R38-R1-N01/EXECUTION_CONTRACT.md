# N01 exact execution
Base cb0431cc3bc5f06e5bf29b62c21d94e4b57d0b16; A01 #69/7524180373; active scope #30/7523601987.

- 确定性token 2/3-gram多头哈希，保留缅语/中文token及数字等价规范，不修改基础tokenizer；统计频次、冲突、低频和语言方向；独立外部双语/事实提示库只作对照，不冒充Engram。选唯一表尺寸、层、维度和键空间。；统计每方向支持、碰撞、覆盖和活跃行，固定单表方案（2/3-gram，多头、FP16首选），不改变基础tokenizer；参数数目按全部表行而非活跃行记账。
- 真实fit统计、规范化与因果key测试、显存上界；无证据不扩大表。
- Aggregate task cap: {"cpu_min":30,"gpu_min":0,"new_free_generation_requests":0}; includes all actual attempts and controls.

Writes: docs/research/r38-r1/n01/, scripts/r38_r1/n01/, tests/r38_r1/n01/
CPU/GPU caps include attempts; #27 separate actual lease; no protected data, no Omni training/table/parameter fitting. Eval roles only under exact original contract. No product qualification.
