# D01 exact execution
Base cb0431cc3bc5f06e5bf29b62c21d94e4b57d0b16; A01 #69/7524180373; active scope #30/7523601987.

- 复用EXP004、R29历史路由，分析Top8质量损失/互补及调用；提出一个训练/校准条件化K∈{4,6,8}、最多一次额外循环的规则，考虑上下文/记忆支持、输出幅度，真实稀疏kernel而非掩码。CPU完成调度API及fallback设计；此时不改E01。
- 明确区别旧router累计阈值；Top8/单次原路径fallback，完整per-token/层计数；无新证据NO_GO。
- Aggregate task cap: {"cpu_min":30,"gpu_min":0,"new_free_generation_requests":0}; includes all actual attempts and controls.

Writes: docs/research/r38-r1/d01/, scripts/r38_r1/d01/, tests/r38_r1/d01/, mtpruning/r38_r1/routing/
CPU/GPU caps include attempts; #27 separate actual lease; no protected data, no Omni training/table/parameter fitting. Eval roles only under exact original contract. No product qualification.
