# L01 exact execution
Base cb0431cc3bc5f06e5bf29b62c21d94e4b57d0b16; A01 #69/7524180373; active scope #30/7523601987.

- 复用EXP279/281/282固定block基础；首轮默认L15–18两遍候选，A01冻结唯一配置；u=B(h), v=B(T(u,h,m)), output=u+g*(v-u)；g初始严格0，off绕过额外执行；适配器避免双零梯度；逻辑KV分离、位置/causal mask、cache reset、prefill/decode parity。；默认固定两遍L15–18，仅A01证据支持时更换一个窗口；动态退出暂关闭；预填/逐token、cache rewind/reset/序列边界、同位置逻辑KV隔离。；精确JIT区分disabled off推理（无lookup/第二visit且bit-exact）和train-enabled初始零输出（实际计算非零候选残差，不以g==0短路，避免双零初始化）。初始等价、首个有效gate非零梯度、随后table/state参数实际非零更新逐项fixture与真实模型见证。
- 原始/off bit-exact greedy/logits见证及真实非零梯度，预冻结数值容差，真实最大序列<=16GiB；off不执行第二遍。 disabled/off与train-enabled zero-output独立验收，真实首步梯度与后续更新必需。
- Aggregate task cap: {"cpu_min":45,"gpu_min":15,"new_free_generation_requests":0}; includes all actual attempts and controls.

Writes: docs/research/r38-r1/l01/, scripts/r38_r1/l01/, tests/r38_r1/l01/, mtpruning/r38_r1/loop/
CPU/GPU caps include attempts; #27 separate actual lease; no protected data, no Omni training/table/parameter fitting. Eval roles only under exact original contract. No product qualification.

## Exact currentness refresh
Base 9166a15ffd72a2627bb73e42e8a080dab730cf7b; #30/7525755862. All prior actual packed/native/cache and CUDA diagnostic results unchanged. The absolute .02 cross-shape cache gate remains failed. Continue only bounded same-token layer divergence analysis, observer effect control, no threshold waiver, no repeated full sweep. Cumulative GPU usage188.263s of900s; no reset of cap. Prior Claim superseded #70/7526593261.

## Active prospective runtime delta
Base d80a0e63d1b96aec1282281e683bff9ca55b3b3f; #30/7527855094, independent #30/7527715976, owner time #30/7527785521. Prior claim superseded #70/7527896801. Previous GPU usage 322.651s preserved. No aggregate V100 wall-clock ceiling under owner resource-only authority; #27 per-batch exclusivity, all study/update/request/repair limits unchanged. Earlier technical failures preserved; new prospective four fit-only technical rows and exact positions, full per-position matched schedule gate, exact local/off/cache/causal controls and actual trained adapter serialization/reload/local bridge. No held data or new free generation. Old numerical criterion replaced only as explicitly stated in the active overlay, not retroactively. No further CUDA precision repair.
