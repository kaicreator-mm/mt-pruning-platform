# 01 模型解剖、有效子网络与物理剪枝

适用：MoE 优先；模型结构检查、物理重载与真实任务评价适用于 Dense。来源为 D01–R27 实际项目记录及后继经验，不是所有模型已验证的通用算法。索引：[历史记录](../hy-mt3-d01-r30-history.jsonl)，[持续记录](../hy-mt3-r27-r32.jsonl)。

## 1. 从目标任务到最小可部署子网络

先固定输入域、任务/语言方向、不能损失的能力、允许损失、部署资源及最重要的实际评价指标。保留未压缩模型及同协议基线。把优化表示为在质量与严重错误约束下最小化模型大小、实际延迟、内存或综合成本，而非无条件减少参数数。当前 Hy-MT3 后继目标仅中缅双向分别达标，K64 优先，不能把历史六方向或 K96 阶段目标误作当前要求。

**可复用次序：** 读取原始模型 → 建立真实模型基线 → 校准选择 → 构造少量候选 → no-op/等价/重载 → 实际质量与资源 → 必要的恢复训练。低成本合成模型只用来证伪结构假设；D01 R8 作者130项测试、独立累计106项，未运行真实模型，不能授予实际质量资格（HIST-001，[R8](https://github.com/kaicreator-mm/mt-pruning-platform/issues/3#issuecomment-7171423395)）。

## 2. 模型解剖清单与真实维度错误

逐项读取配置、权重索引、实际 shape、分片及 runtime 模型实现，不能只相信宣传参数或模型名称。

| 组件 | 最小检查内容 | 应保存的证据 |
|---|---|---|
| Tokenizer/embedding/head | 词表大小、special/EOS、输入模板、是否权重共享 | tokenizer/config digest，实际 prompt IDs |
| Attention | Q/K/V/O 维度、Q heads/KV heads、head dim、位置编码、mask、cache | 每层 shape；prefill 与 cached decode |
| FFN | Dense/Shared/Routed 关系、激活、gate/up/down、残差顺序 | 权重路径及布局；同输入局部输出 |
| Router | 评分、bias是否只用于选择、归一化、scale、top-k、tie | 真实选择ID/权重、原始与紧凑ID对应 |
| MoE tensor | packed/独立 tensor、expert轴、共享专家 | 每层原始专家 ID、slice 轴及 shape |
| 实际执行 | backend、量化格式、offload/dispatch、KV位置和内存 | runtime fingerprint、实际kernel/设备证据 |

Hy-MT3 R19 实测：hidden=2048、attention=4096、KV=512。原执行器把 hidden width 当作 Attention 输出宽度，真实权重才暴露错误。修复独立 attention_width 和 kv_width，检查48层192个Q/K/V/O tensor，针对性30/30和全回归124项通过，真实首样本完成。启示不是硬编码2048/4096，而是每个模型必须以实际 shape 推导。证据：[R19](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4#issuecomment-7197308998)；HIST-004。

## 3. 专家选择与功能组合

设一层的输入为 h、原始专家输出 E_i(h)、路由权重 w_i(h)，则原稀疏分支为：

    y(h) = sum_{i in S(h)} w_i(h) * E_i(h)

共享 FFN、attention、norm 与残差另行记录。对候选保留集合 K，实际运行时重新选择 S_K(h)，并按原语义计算权重，得到 y_K(h)。注意删除一个专家会同时改变选择和归一化，不仅仅从 y 中减去一项。Sigmoid 与 bias 语义需核对，不能将选择分数直接当聚合权重。

基础代理：按 layer、task、phase 归一化统计调用频率、选择权重、保留质量、输出贡献。建议比较有限候选：
- 方向平衡的频率/权重质量；随机同预算作基本参照（若有必要）。
- 保护最弱组、贡献感知与组合互补性。贡献范数可作为提案信号，专家输出方向相消/协同会使单专家范数误导。
- 在同总预算下非均匀逐层分配、动态激活或专家替代，仅在真实瓶颈支持时研究。不是当前所有模型必须跑完的矩阵。

对每个专家的“功能”用实际证据区分：调用/权重是观测，任务富集是相关，删除/替换同输入试验是局部干预，真实任务成功才是功能保持证据。原始专家 ID 必须与模型 fingerprint 和层绑定，不能认为不同层或不同模型相同 ID 表达同一知识。知识地图采用增量可读记录（按需 SQLite），不是先构建完整知识图谱。

R19 保留权重质量：K96 六方向 .931132–.947656，K64 .768510–.837986，但 K96 masked/physical 仍失败；高质量保留并不证明真实功能。R21 同协议原96中→缅/缅→中 delta −.878/−2.023，guarded96 −.248/−1.677，方向保护有改善却均未达到当时全方向门槛。[R21](https://github.com/kaicreator-mm/mt-pruning-platform/issues/5#issuecomment-7228333993)，[guarded](https://github.com/kaicreator-mm/mt-pruning-platform/issues/5#issuecomment-7228802164)；HIST-005/007。

## 4. 物理剪枝三层验证

A. 字节及结构：原始专家轴、紧凑映射、router/bias对应删除、非目标张量保持、metadata专家数、分片/量化及加载；单独保存 mask 和权重 digest。
B. 行为：原模型→identity/no-op，原模型屏蔽删除专家→compact，同 backend、同 precision、同 input/prefix/position。对比原始 ID 集合、排序、对应权重、MoE输出、最终 logits、argmax，勿直接比较紧凑 ID。
C. 真实任务：原始与 compact 在相同部署协议中自由生成；质量、严重错误、体积、峰值显存、PP/TG 实测。若 A/B 不成立，明确差异和研究资格，不把直接质量研究等同机制等价。

实际 R19：K128 identity 48/48 text、argmax、route/logit 一致，10147位置零差异；K96物理重载14161 tensor零 mismatch，却只有32/48文本一致、0/48全argmax/route一致、1509位置max logit10.6875、9203 route mismatch。后来 R27 CPU48同后端通过，41595路由记录与766张量字节校验；CUDA36却失败，4134 set/8875 order差异、max logit约11.72、55 argmax差异；CUDA4更换CPU router weight placement 仍失败。不能从CPU成功推广GPU，也不能从权重buffer所在设备证明kernel实际在哪执行。[R19](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4#issuecomment-7197308998)、[#22](https://github.com/kaicreator-mm/mt-pruning-platform/issues/22)、[#23](https://github.com/kaicreator-mm/mt-pruning-platform/issues/23)、[#24](https://github.com/kaicreator-mm/mt-pruning-platform/issues/24)。

Tie和顺序研究：R27 synthetic同保留分数，随机251/256 slot order变化但set零差异，exact ties 256/256 set变化、quantized ties 213/256。稳定 original-ID排序是可检验假设，不是实际CUDA根因已证实。新模型先核对tie及浮点误差，然后以同hidden局部干预区分传播。[#9](https://github.com/kaicreator-mm/mt-pruning-platform/issues/9)。

## 5. 代理搜索失败的实际代价

| 历史实验 | 实际结果 | 决策 |
|---|---|---|
| R23 GPU whole-trajectory代理 | 350轨迹；13个已知候选Spearman −.2087912，方向改善一致46/104 | 不用GPU rank硬拒绝；保留19 novel masks |
| R23H 逐层/单专家swap | KL/NMSE与两方向互相冲突，多组候选无晋级 | 组合提案必须验证，不盲推单层贡献 |
| R25 固定Fit搜索 | 91新mask、910轨迹、0通过；最近候选NMSE .04446158对.04440272 | 停止该预算，不能继续搜索至偶然通过 |
| R26 影响分析 | 76/91违反zh-my decode NMSE，76个最大正差来自样本747 | 不能事后删除样本；另立前瞻代表性研究 |
| R26 task反馈 | 340请求，R26E1 worst delta −2.221284，原96 −1.379047 | routing mass改善不是质量改善，停止剩余候选 |

[R23](https://github.com/kaicreator-mm/mt-pruning-platform/issues/5#issuecomment-7241648021)、[R25](https://github.com/kaicreator-mm/mt-pruning-platform/issues/6#issuecomment-7247860826)、[R26](https://github.com/kaicreator-mm/mt-pruning-platform/issues/7#issuecomment-7250638339)、[#8](https://github.com/kaicreator-mm/mt-pruning-platform/issues/8)。这些记录的旧门槛仍保留；代理失败不等于物理模型质量失败。将代理作为生成候选的工具，直接物理研究独立验证，避免无意义依赖死锁；正式资格不追溯放宽。

动态激活另一个实例：历史K96 .70/.50累计权重阈值六方向均值下降1.953/6.523，weight masking没有已测加速（EXP-004）。实际速度要看dispatch、并行kernel、加载与串行开销；top4×2 loop不能当作top8或自动更快。循环FFN、跨层共享、MoE-to-dense等是待验证研究候选，非项目已完成成果。

## 6. 新模型最小执行模板

先确认最有价值的目标和原模型真实运行；一个真实小probe、一个no-op、一个候选masked/compact、一个有限代表性开发集。只有真实代理可靠，才扩大搜索；只有实际生成质量与资源有益，才扩大部署或减小模型。对于Dense跳过专家选择、保留component removal/low-rank/层级诊断和实际对照。任何未知tensor结构或运行行为先标明未知，不从Hy-MT3常数外推。
