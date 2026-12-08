# N02 exact execution
Base 9166a15ffd72a2627bb73e42e8a080dab730cf7b; A01 #69/7524180373; active scope #30/7523601987.

- 实现独立模块：哈希表可训练embedding→K/V投影→hidden query门控→零输出残差；如使用因果卷积须显式测试；可拒绝门控、无支持键/冲突诊断；训练/原生runtime共同哈希测试向量。；共享哈希金样本、可访问但低支持key的reject policy；固定零输出与非零首步梯度契约、因果prefix和无记忆控制。；精确JIT区分disabled off推理（无lookup/第二visit且bit-exact）和train-enabled初始零输出（实际计算非零候选残差，不以g==0短路，避免双零初始化）。初始等价、首个有效gate非零梯度、随后table/state参数实际非零更新逐项fixture与真实模型见证。
- 真实梯度及内存预检；CPU实现/测试可先做，任何GPU租约另行准入；不以命中代替可用知识。 disabled/off与train-enabled zero-output独立验收，真实首步梯度与后续更新必需。
- Aggregate task cap: {"cpu_min":45,"gpu_min":10,"new_free_generation_requests":0}; includes all actual attempts and controls.

Writes: docs/research/r38-r1/n02/, scripts/r38_r1/n02/, tests/r38_r1/n02/, mtpruning/r38_r1/engram/
CPU/GPU caps include attempts; #27 separate actual lease; no protected data, no Omni training/table/parameter fitting. Eval roles only under exact original contract. No product qualification.

## Active prospective runtime delta
Base d80a0e63d1b96aec1282281e683bff9ca55b3b3f; #30/7527855094, independent #30/7527715976, owner time #30/7527785521. Prior claim superseded #67/7527883226. Previous GPU usage 131.607s preserved. No aggregate V100 wall-clock ceiling under owner resource-only authority; #27 per-batch exclusivity, all study/update/request/repair limits unchanged. Earlier technical failures preserved; new prospective four fit-only technical rows and exact positions, full per-position matched schedule gate, exact local/off/cache/causal controls and actual trained adapter serialization/reload/local bridge. No held data or new free generation. Old numerical criterion replaced only as explicitly stated in the active overlay, not retroactively. No further CUDA precision repair.
