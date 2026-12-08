# L01 exact execution
Base cb0431cc3bc5f06e5bf29b62c21d94e4b57d0b16; A01 #69/7524180373; active scope #30/7523601987.

- 复用EXP279/281/282固定block基础；首轮默认L15–18两遍候选，A01冻结唯一配置；u=B(h), v=B(T(u,h,m)), output=u+g*(v-u)；g初始严格0，off绕过额外执行；适配器避免双零梯度；逻辑KV分离、位置/causal mask、cache reset、prefill/decode parity。；默认固定两遍L15–18，仅A01证据支持时更换一个窗口；动态退出暂关闭；预填/逐token、cache rewind/reset/序列边界、同位置逻辑KV隔离。；精确JIT区分disabled off推理（无lookup/第二visit且bit-exact）和train-enabled初始零输出（实际计算非零候选残差，不以g==0短路，避免双零初始化）。初始等价、首个有效gate非零梯度、随后table/state参数实际非零更新逐项fixture与真实模型见证。
- 原始/off bit-exact greedy/logits见证及真实非零梯度，预冻结数值容差，真实最大序列<=16GiB；off不执行第二遍。 disabled/off与train-enabled zero-output独立验收，真实首步梯度与后续更新必需。
- Aggregate task cap: {"cpu_min":45,"gpu_min":15,"new_free_generation_requests":0}; includes all actual attempts and controls.

Writes: docs/research/r38-r1/l01/, scripts/r38_r1/l01/, tests/r38_r1/l01/, mtpruning/r38_r1/loop/
CPU/GPU caps include attempts; #27 separate actual lease; no protected data, no Omni training/table/parameter fitting. Eval roles only under exact original contract. No product qualification.
