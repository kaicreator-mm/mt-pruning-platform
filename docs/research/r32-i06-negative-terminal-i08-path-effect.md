# R32 I05/I06 配对恢复训练终态及有界机制后继（2026-12-05）

## 决策

I05 两臂实际训练、检查点重载、同一 Fusion 锚点 GGUF 导出成功；I06 的 native200、dev16 真实评价及原始证据核验完成，但**本轮恢复性训练配置无晋级资格**。保持原 Fusion（a196d5a4aa26d31c1831d4eea1cc06f26c7fb3623b3e76b535e8b71f1273a170）；不扩大步数、rank、训练样本或启动 K48。I07 既有独立资格合同及门槛不变。

## 1. 实际证据

- I05 train controller job_01M9349JDT00Q8162MZM7EWEME exit0；两臂 11 步，672 adapter 张量更新，checkpoint reload，峰值 allocated 11065.886 MiB。
- I05/I06 export/eval controller job_01M934Q7BV00PCNEGT674CW15Q exit0；两臂各 11294002976 B，336 个映射目标，430 个未修改张量。CE 修改数值 719529815；contrast 修改数值 720239935。这是数值元素计数，不是新增参数数量。NF4/HF 与 MP/GGUF 训练/部署表示仍不等价。
- CE export receipt 21f4a2b5f14417223aa96f0bc99ba8f6e89a36f0878d8f76974363cba0bef6b5，模型 a778e8f97a1d5d79fcf1aaad47d05953fd09e8e34509bca7198476bffe7a6028。
- Contrast export receipt 200f3736fec8a47e7bce576a2aba301ed40def18b0de32ffbcdc9debda4407bc，模型 a18a390e8dcb5397e3aaf72e0f4fcb7fb51dad13436c5554c53803f3bdf8f501。
- native200 result a7c09635d9a1d2b27aa1edc7463592cce38982685d5d3393877587b9a9d54b48（404 新请求）；dev16 result 148bed351176a04e62f5f8d71030fa9c9c8a2b792175adb75ec13a76f8d90d19（54 新请求）；paired controller job_01M934VPMZ007ZJB3BKVXC3MNY exit0，paired-result SHA 127c7655359309cf8e870359ee687ff1c2d42717e68ca995133f90e9461ca828，实际核验 1980 个 request/response/log 原始文件（含复用历史 Fusion）。native200 是 exposed development；dev16 源与训练隔离，但参考不是独立人工 gold。

| Panel | Direction | Fusion | CE | Contrast | Existing gate |
| --- | --- | ---: | ---: | ---: | ---: |
| native200 | zh-my | 37.110449 | 36.812182 | 36.893757 | 39.069 |
| native200 | my-zh | 19.432519 | 19.315331 | 19.237243 | 21.135 |
| dev16 | zh-my | 40.124077 | 39.918957 | 39.382775 | n/a |
| dev16 | my-zh | 41.511501 | 42.004110 | 39.996517 | n/a |

Native contrast vs CE 逐句平均差 zh-my +0.008990，paired bootstrap CI95 [-0.367522,+0.407871]；my-zh -0.040700，CI95 [-0.353730,+0.309371]。未证明辅助损失改善真实任务。dev16 my-zh 的 contrast vs CE 逐句差 -2.544377，8 条中 4 下降/4 不变，CI95 [-5.289815,-0.445416]，小样本且参考敏感，不应泛化。Native 两方向 contrast vs Fusion 的区间均跨0；拒绝晋级依据实际未过既有门槛和完整性回退，不宣称显著总体退化。

Native 同协议峰值 VRAM 均 11297 MiB；Fusion/CE/contrast decode tok/s 112.340/112.248/109.403；prefill ms/token .496714/.500765/.543804；单次观测有运行波动，不归因为模型结构。该轮无新增 RAM 峰值的统一对照，既有资源资格不升级。

## 2. 源级证据：不要把自动指标下降全部当作事实错误

从真实结果中有限核对有代表性的严重回退及参考敏感例：

| ID | 源文事实/现象 | 实际判读 |
| --- | --- | --- |
| direct-dev:zh-my:298 | 立法修改、众议院删第二句、参议院周一照做并获准通过 | Fusion 306 tokens EOS；CE、contrast 均重复各自固定缅语短语直至 640 token length，未完成获准通过。新出现的真实完整性回退；两组共有，不能唯一归因对比损失。 |
| gemini-scale01-my-zh-000736 | 订购数量超过五百件 | 三组均输出200件，真实数量错误未恢复；CE 增加“我们公司”但未修数字。 |
| gemini-scale01-my-zh-000872 | 阅读时从上下文猜不认识的词 | “提高”与“提升”措辞变化，不构成实质语义回退，contrast chrF++ 较低不能单独裁定错误。 |
| direct-dev:my-zh:703 | 旅行团四至六人、按人均费率组团 | 两新组“您”替代“你”等；数量保留，三组都有相近表达，较低 chrF++ 不足以证明新事实错误。 |
| direct-dev:zh-my:331 | 1995 年，游击队史上最佳球员 | 三组均输出缅文数字 9955；真实旧年份错误未恢复，措辞变化不另算新事实错误。 |

这些是执行者源级诊断，并非独立 Oracle 或全部样本人工验收。由于门槛已失败，不扩展低价值全量审核。

## 3. 当前环境离线计算：区分训练目标与部署路径

从已冻结 I03 的实际 logp 总和与 token 数，重算 I04/I05 使用的 mean suffix logp 差（correct - wrong），并与 I05 首次更新前的两条实际训练路径对照。没有新模型推理；仅 CPU 计算。

| Pair | K128 MP前缀对照（Q4）均值差 | Fusion MP 累计差 | Fusion MP 均值差 | NF4 training step1 均值差 | NF4 - MP |
| --- | ---: | ---: | ---: | ---: | ---: |
| time | +0.557340 | +1.075830 | +0.012657 | n/a | n/a |
| fraction | +0.119628 | +0.269472 | +0.020176 | +0.034391 | +0.014215 |
| action | +1.442153 | -11.989551 | -0.930134 | -0.558133 | +0.372001 |
| role | +0.652006 | -4.361445 | -0.609142 | n/a | n/a |

NF4 仅引用 step1 optimizer 之前的两对；step2 已经过更新，不冒充同一 anchor。两对符号相同，但动作对的差值幅度明显不同。不能唯一归因量化；执行路径、精度、运行时和模型实现均可能有差异。累计与均值分数都不是整类语义概率；4 条训练源不能证明泛化。

## 4. I08 有界后继（不回边、不扩大训练）

新增 I08 仅依赖 I06 的实际终态负结果；既有 I07 仍未满足条件。使用冻结 I03 的 8 canonical paths（4 对），对两个新 GGUF 仅采集 16 条；复用 I03 的 teacher/Fusion，计算 correct-wrong 的累计/均值/first/suffix/EOS 差，并比较 contrast 与 CE、Fusion，保留首步 NF4/MP 对照。先回答辅助目标是否改变了实际部署模型中的目标路径；若无效，不盲目扩大。即使训练路径改善也不能抵消自由生成负结果。未观测的 post-update NF4 路径不能假称已验证；必要时才安排另一个有限、可证伪的桥接检查。

- 代码 7f287c9bf6b6dab35baf9ae6ef9a288d8156064b，SHA 23ee90433c4fefcc9685e56c99dc182248477c3e507c5bc0d75e153aabcc587d。
- controller ed499d039258255cba106270d65e349c8c6412e3，job_01M935V0ZK0048FHGEHKWP9J2J；冻结计划 a2ba8dd484dee2db676687b46dffc44b8dac5bc36bf69602b8f885fd42f990b0。
- 实际观察 1/16 raw capture，GPU 5801 MiB，尚无终态。按 #27 共享租约串行，不抢占其他 GPU 任务。
