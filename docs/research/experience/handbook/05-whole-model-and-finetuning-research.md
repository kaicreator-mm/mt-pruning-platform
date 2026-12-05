# 05 全模型计算功能与微调机制研究

状态：Owner 2026-12-05 确认的研究方向；下述研究任务为待执行/待补充的机制研究，不是已验证结论。此前已完成的证据直接引用，不重复实验。原始事实源为 [R32 #30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30) 与 [主 Issue #1](https://github.com/kaicreator-mm/mt-pruning-platform/issues/1)。

## 1. 研究与模型交付的双重目标

研究过程允许质量下降，前提是实验能产生有意义、可验证、可迁移的认识。最终目标既是理解整个模型及对应微调的计算作用，也是交付更好的目标模型。机制研究用假设是否被区分、因果证据是否增加、适用边界是否清楚作为进展依据；交付候选以真实双向任务、严重语义错误、完整性、性能和资源为依据。保留历史强候选与冻结原始教师，但允许从原始学生、历史 checkpoint 或其他受控起点进行探索，不强制所有实验继承一个模型。研究失败不等同停止；只有无法增加认识、已被充分证伪且无新假设、重复证据、成本不相称或安全/资源边界不满足，才暂停或调整。维持原 K64 质量及正式独立测试门槛，不因研究允许退化而降低交付要求。

## 2. 模型全局功能图谱：按组件与交互覆盖

| 组件/机制 | 核心问题 | 可优先使用的实际证据与干预 | 当前边界 |
|---|---|---|---|
| Tokenizer / Embedding | 中缅输入表示、字节级分词、同一数字多路径，哪些差异影响模型决策 | exact token/字节解码，输入等价表达、embedding 同位对照 | 数字多路径已初测；embedding 机制未系统研究 |
| Attention Q/K/V/O 与 KV cache | 源文对齐、长依赖、前缀传播、注意力与事实信息选择 | 同前缀逐层 Q/K/V/O 输出、源文跨度、受控组件替换；prefill/decode 分开 | 已核定真实 shape、Q/K/V/O LoRA；未证明具体头/层功能 |
| Norm、残差、Dense FFN | 信息如何在层间保存、混合和放大，压缩误差从哪里传播 | 相同学生 hidden 的局部计算与跨 hidden 差异；匹配精度、有限 patching | 已有少量层传播与局部损失诊断，非完整功能定位 |
| Router | 原始专家选择、权重、bias、替代组合与动态激活的作用 | 原始 ID 路由证据，same-hidden 聚合，保留集合重权/替换，真实 dispatch | 早期 router LoRA 和有限 oracle 结果不能否定所有 router 机制 |
| Routed experts | 专家各自的输入依赖、输出贡献、功能相似/互补、组合与跨层调用轨迹 | 层内原始 ID、任务和阶段分层，贡献方向与范数、删除/替换/恢复干预，跨层路径关联 | 不按频率给专家命名；不能假定单专家单知识 |
| Shared FFN | 通用能力和专家缺失补偿、与 Routed FFN 的相互作用 | same-hidden 输出、选择性低秩补偿、学生状态 holdout、相同 runtime 的介入 | L9 首输出局部重建有效、后续可能变差；尚非整体改善 |
| LM head / 输出分布 | 正确语义候选的竞争、EOS、数字与多 Token 路径 | 固定前缀 logits/rank/margin、整段候选概率、实际自由生成与语义核对 | 已有 4 数字路径对照；head 参数作用未系统研究 |
| 跨层跨组件 | 哪些组合真正实现目标任务，局部损失如何引起全局退化 | 先按全层轻量统计定位，再对少数高价值组件做单项与组合干预；检验替代假设 | 不要求全量张量或全因子笛卡尔积 |

先使用原始 K128、未微调 K64、s214、s250 与融合候选建立差异视图；按需要加入失败的 KD/weighted CE。原始模型与学生量化不同的结果只能作为混合观察，需匹配精度或用同输入重算隔离因素。全模型覆盖指逐步建立组件角色、交互、已知与未知证据图谱，不要求解释每个参数的自然语言意义或穷举所有专家组合。相关性与功能干预分层，记录原始模型/层/专家 ID、输入及阶段。

## 3. 微调机制：从权重到计算再到结果

沿同一因果链记录：训练数据/目标 → 梯度 → 优化器与参数更新 → 组件输出 → 路由和层间状态 → 预测路径 → 真实任务。

- **历史训练重建**：固定 s214/s250/CE/KD/weighted 的数据来源、Token 分布、起点、优化器、LR、clip、训练精度和导出。旧 s214 缺逐步 zero_grad 是已知缺陷，不复刻；通过正常优化器的匹配预算与实际更新量研究其影响，不能把 20 倍幅度直接解释为因果。
- **权重变化图谱**：按层和 Attention/Dense/Shared/Routed/Router/Embedding/Head 等实际可调整模块记录 base-relative ΔW 的相对范数、方向相似性、有效秩/谱或输出敏感性；对冻结模块标为未直接更新，仍可经上游状态产生输出变化。LoRA 用实际 BA×scale 或已舍入部署差量，不平均 A/B。已融合模型非可直接 resume 的 optimizer checkpoint。
- **相同输入的微调前后行为**：在同源、同前缀、同位置和精度上对比组件输出与最终分布，区分直接参数变动、上游传播、路由选择变化、训练/部署精度桥。
- **受控模块干预**：基于实际差异选择高价值层组/模块组，先离线比较单项恢复/移除与少数组合（含必要 no-op）；只有真实干预有解释价值时扩到实际部署或训练。局部负结果可指向功能依赖，不要求每次提高翻译分数。允许从强候选回退部分更新做反事实研究，保留原件不覆盖。
- **训练动力学**：用广覆盖原始教师数据的正常 CE 作为重要对照；分方向记录有效 Token 权重、梯度、clip、更新量、梯度和权重方向、阶段 checkpoint 与真实任务；再按证据研究 KD、hidden/aggregate、Router/保留专家、Shared、其他模块的选择性调整，以及多目标权衡。参数范围、训练规模、rank、LR 均不预设跨模型默认值，不盲目完整网格。
- **知识/能力恢复与纠错**：比较源文、原教师行为、学生生成、外部参考，区分原始能力保留、纠错和新能力。研究正确与错误候选路径之间的相对竞争，而非只看 target CE。用真实任务验证能力迁移和副作用。

## 4. 实施顺序与产出

A. 复用全部已有证据，先建立全模型组件×研究问题×证据等级索引，明确未测与已测负结果；同时对现存模型的实际部署目标权重做分层/分模块增量比较（CPU 优先）。  
B. 选择常用任务和真实失败类别的代表性输入，建立跨模型同前缀与模块输出差异；针对最有解释力的问题做有界局部或组合干预。  
C. 依据 A/B 选择训练模块、数据和目标，做正常优化器的学习曲线与 actual deploy 评价；若结果变差但能进一步区分机制，保留并继续有价值的后继实验。  
D. 交付候选独立维护：保留 s214/s250 和新 fusion，逐方向质量、严重错误、完整性与资源一起评价，最终达到 K128 原门槛及独立正式资格再推广/更深剪枝。  
E. 每次有意义结果同步经验分支：可复用操作、证据、错误假设、影响条件、局限与下一验证问题。形成知识资产，不提前建设复杂知识地图平台。

以上为研究路线，不要求每个实验都同时覆盖所有模块，不因单次失败暂停整个方向，不重复已经完整验证的旧实验。优先核心架构、普遍能力和高频任务，兼顾 V100 资源、真实可行性与持续成果。

## 5. 第一波实际全模型对照的准备与融合语义复核（EXP-027）

复用原始native200的s214与fusion输出，在每方向逐句最高/最低四条差异、数字flag变化、finish变化的并集选21条真实源文核查。结果：2明确改善、4改善但仍有残余、10核心语义保持、3混合或未解决、2退化。此为风险选择的builder检查，不是独立金标、完整严重语义验收或代表性误差率。

| 实际案例 | 发现 |
|---|---|
| my-zh363 | 子弹纠正为灯泡，保留小心更换约束 |
| my-zh378 | 1910纠正为1610，月食改为月相表达，仍非完美对应 |
| my-zh102 | 104000→104500，但桶误为立方米水；数字修复与单位错误必须同时记录 |
| my-zh703 | 四至六数量正确，数字flag新增是中文数字表面形式误报 |
| zh-my298 | 原循环截断修复，核心立法顺序恢复，但多出昨天 |
| zh-my378 | 1600→1610，仍错误保留水星而非金星，望远镜表达退化 |
| zh-my675 | 四轮驱动误变SUV |
| zh-my856 | 行李不得离开视线的明确约束弱化 |

保存实际source/output hashes与逐条判断（anchor-fusion-v1/builder-changed-case-review.json，SHA35c25286231d4c62861de4cb026b9169f1da73dd56c240fc1d4809604927d01d）。这些开发集案例用于诊断错误类别，不用作训练标签。Fusion保留研究候选但未达到最终质量/完整语义门槛。

全模型对照已实际准备12个历史校准来源，每方向6个按prompt长度分层。复用K128/base的48份已有on/off轨迹，新增s214/s250/fusion共72份；固定prompt及前8个历史教师Token、同capture-wave及runtime。无hook logits比较teacher KL、base KL及argmax；有hook采全48层ffn_norm、l_out和47层MoE聚合与原始专家ID映射后的选择重合。按方向及prefill/decode分组、每样本等权；观察器开关分别计差。现有trace还不能直接说明Q/K/V/O内部各自贡献或shared分支的局部损失；后继需按实际差异选择必要hook与same-hidden干预，不能把全层观测误作全机制已研究透。

计划SHA13f8eb0cc4e0f3522fe4c783c65dbff616979546e3270ee219998147b3fb4fcc，原有trace和runtime identities已绑定。第一次controller在模型加载前因Python argv切片错误退出，零新增GPU轨迹；已仅修复参数解析并重新提交，未重复旧评价。实际轨迹结果尚待终态；不要把启动当完成。

## 6. 全层轨迹实际终态：冻结专家不等于冻结功能（EXP-028）

2026-12-05，实际72份新增trace及48份历史trace共120文件已逐一读取与哈希验证。原始校准12样本、两方向各6，prefill只观测每32-token chunk末位（zh-my13/my-zh43位置），decode各48位置（每样本8个固定历史teacher token），不是完整全token或自由生成轨迹。相同capture-wave与partial-offload runtime；无hook分布与有hook内部张量分别分析。

| 方向/阶段 | base teacher KL | s214 | s250 | fusion |
|---|---:|---:|---:|---:|
| zh-my prefill | .179617 | .084825 | .101433 | .085638 |
| zh-my decode | .328259 | .231163 | .169493 | .162021 |
| my-zh prefill | .898452 | 1.440700 | 3.624596 | 2.020175 |
| my-zh decode | .383744 | .349513 | .562032 | .294619 |

KL定义为 KL(p_teacher || p_candidate)，按样本内观测位置平均、再按方向等样本权重。不能把prefill中间块与末个prompt位置混为同一个语义决策；当前先作为分组观测。

| 方向/阶段 | s214与base top8平均重合 | s250 | fusion | K128与base重合 |
|---|---:|---:|---:|---:|
| zh-my prefill |7.374704|7.395390|7.244681|6.101655|
| zh-my decode |7.148050|7.080674|6.935727|5.579344|
| my-zh prefill |6.855741|6.526089|6.635427|5.522160|
| my-zh decode |7.337766|7.116135|7.172872|6.071809|

平均重合在47个MoE层上计算，按原始专家ID映射，非紧凑ID比较。四个方向阶段，三种微调模型与教师的平均路由重合都低于base。末层l_out相对教师误差也都高于base。例：zh-my decode末层relative L2 base .566192、s214 .640227、s250 .894292、fusion .778229；同期fusion teacher KL却从base .328259降至.162021。my-zh prefill s250在L45与base平均重合5.3487，L42 MoE聚合相对base差1.024；zh-my decode fusion在L22重合6.5208，L18/19 MoE聚合差.5627/.5509。

观察支持：Attention、Dense FFN、Shared FFN的更新可以改变Router输入及专家计算，即使430非目标权重不变。内部状态/路由与教师的距离下降不是能力恢复的必要实测条件；替代路径可能有价值，但现有证据并未证明特定路径的功能等价或因果贡献。直接把route matching、hidden MSE当目标可能约束可用替代路径；应通过任务、输出语义和实际干预分别评价。尤其区分同hidden下的局部组件差与跨状态累积传播误差。K128 Q4/学生MP精度混杂仍保留。观察器对logits有小幅影响：例如my-zh prefill base与fusion平均hook KL .008945/.009961；其余结论不把hook logits当无hook分布。

证据：whole-model-wave-v1/result.json SHA7f9f6ef551e0a4577421f4717960bd342b65d00eef4009fcac9e97cee6fca515；positions 5e79c0495a999766f5e661c7104091c036680b020ae20675edf1d6a94902c7d8；layers a88b3f2093396e3ada03857f29f52e26fd62cf9ae05defe05a4a48829803e50d。控制器终态rc0，完整120原始文件复核通过。

## 7. 组件干预：Attention 与 FFN 的条件作用及交互（实际构建完成，评价中）

为避免仅从权重能量或跨状态相关性推断模块贡献，复用实际s214与fusion端点，建立互补权重干预。定义A=全部s214部署权重，F=既有完整fusion部署权重，两个新模型仅从F中复制选定目标张量至A，其余字节保留。Attention组192个Q/K/V/O目标；FFN组144个Dense/Shared gate/up/down目标。四条件：

| 条件 | Attention增量 | FFN增量 |
|---|---|---|
| s214 | 关 | 关 |
| attention | 开 | 关 |
| ffn | 关 | 开 |
| fusion | 开 | 开 |

精确复制已舍入F16权重，不再执行浮点增量计算、不重新量化、不修改Router/Routed Experts等430个非目标张量、不重训或恢复optimizer。两组互补，验证766张量布局及全部实际payload来源。固定s214起点下，该设计可以度量组件组改变造成的实际条件效应，而不是把权重范数占比解释成知识占比。对同一指标Y，Attention在FFN关闭时的边际效应Y_A−Y_0，在FFN开启时Y_AF−Y_F；FFN类似；交互对比I=Y_AF−Y_A−Y_F+Y_0。对逐句指标可配对bootstrap；corpus指标的交互与逐句均值交互分开，非线性指标不能解释成线性神经计算分解。分方向、阶段、关键真实语义现象及路由状态报告。

只新运行两个候选native200（404请求）及原12校准源48份on/off轨迹，复用s214/fusion端点和已采集全层数据。任务已实际提交CPU构建及条件式GPU评价。此为特定模型、特定anchor与既有融合增量的机制干预；不证明普遍模块重要性或训练时独立性。研究允许退化，只要能区分假设；候选晋级仍需实际质量与独立门槛。代码[component-intervention.py](https://github.com/kaicreator-mm/mt-pruning-platform/blob/79faf1e7ad37b34f0883b1d48fd5ef39d199d5b2/scripts/r32-recovery/component-intervention.py)，[runner](https://github.com/kaicreator-mm/mt-pruning-platform/blob/48c0781236c1556d38ab09343734f21da45ae1c5/scripts/r32-recovery/run-component-intervention.sh)；实际构建已完成06:15:58Z，rc0。两模型均11294002976 bytes；Attention模型192个目标全部改变、574其他张量与s214逐字节相同，FFN模型144目标全部改变、622其他张量与s214相同；全部766张量payload、布局及文件SHA验证通过。receipt SHA54e7f45a2b900bad07139fc8f17642fdf6a8ac356394026ff0ef19fdef475dd4，Attention SHA a7c03fb9217629581c59f01ae492fd1f9d40d035720011a181aa514dc37698c2，FFN SHA a25e442403b4bef8aba3c8605d74969384b625c4ddd40c0ae72ee0e13b2d9b5b。实际native200已开始，06:16:32Z attention 8/202，GPU96%/11295MiB；尚无任务质量或新轨迹终态。

## 8. 组件干预真实任务终态（EXP-029）

实际新增404请求完成，四臂202请求对象完全相等；每臂200唯一、2重复raw token相等；全部request/response/server log SHA核验，复用两个历史端点，无重复基线推理。以下为固定开发面板（非正式独立质量）：

| 方向 | s214（0） | Attention（A） | FFN（F） | Fusion（AF） | corpus交互 |
|---|---:|---:|---:|---:|---:|
| zh-my |36.787106|36.955118|36.974223|37.110449|-.031786|
| my-zh |18.507605|18.697982|18.468096|19.432519|+.774046|

逐句等权交互均值分别+.032108、+.313134，10000次配对bootstrap seed127的95%区间[-.798384,.781003]、[-.610639,1.311015]。单项条件边际的区间均含0。my-zh全融合相对锚点的逐句均值+1.198978，区间[.156617,2.428357]。不能据此断言普遍正协同；也不能因FFN单项corpus变化-.039509就排除其条件贡献。zh-my四臂length finish分别1/1/1/0，只有完整组合消除原截断，语义仍须检查。20个风险样本由交互极端、finish变化、数字flag变化并集选取，不是代表性样本。

复用原则：已有完整增量和锚点时，先按真实部署张量边界做两个互补条件，保持其余payload与运行协议，不重训、不重新量化。非线性任务指标的corpus差中差与逐句不确定性分开，报告条件边际、语义和完成性。固定前缀轨迹可帮助定位候选机制，但其相关差异不等于局部因果。后继按实际48新轨迹和风险语义决定少量高价值局部干预，不直接展开任意权重网格。

实际分析代码commit 5fdfa8d5e9d0bda842ee038cd86a283090a678eb，SHA dd50774439bd277d270b1057650bbde6d8a33f991df403e06a0c49f40942f433；V100主机CPU job_01M92E077M00HG4M2X39ESF61W exit0；factorial-native-result.json SHA c47861421d8685a05742b4514afe9fd7db04da46c16243197fab6ea0e94e6007；factorial-risk-cases.json SHA af1494b81a90b65ffc8ed08c81506505002f6503185b83af2565ef6393fd893c。此记录时48新轨迹尚未终态验证，无新训练及正式资格提升。

## 9. 同前缀组件轨迹与任务指标排序反转（EXP-030）

控制器实际成功退出，48新增轨迹与96历史轨迹共144份解析、计算SHA及历史SHA核对完成。teacher KL（无hook）如下：

| 方向/阶段 | s214 | Attention | FFN | Fusion |
|---|---:|---:|---:|---:|
| zh-my prefill |.084825|.086852|.086545|.085638|
| zh-my decode |.231163|.180830|.213867|.162021|
| my-zh prefill |1.440700|1.931372|1.470194|2.020175|
| my-zh decode |.349513|.271189|.273486|.294619|

my-zh decode两个单项teacher KL都低于Fusion，真实native200任务反而Fusion最优。my-zh decode四臂末层teacher相对误差.466614/.558102/.516930/.659595，与s214路由平均重合8/7.604167/7.778369/7.502660。zh-my decode完整组合teacher KL最低、末层误差最高；Attention比FFN引起更大的固定前缀路由变化（与anchor重合7.532801/7.756649，组合7.435284）。四个方向阶段KL描述性交互-.002935/-.001512/+.059309/+.099457。

方法论：实际自由生成任务与固定teacher前缀输出分布及内部状态分别评价。代理指标即使是完整词表KL也可能产生不同候选排序，不宜单独作为目标函数或候选晋级准则。上述轨迹与开发任务来自不同样本集合，不能证明在同一输入上降低KL造成任务恶化；12历史校准输入、chunk末位、8强制token、教师Q4/学生MP及观察器限制仍在。后续以真实语义变化和层级热点定位新假设，必要时同hidden或生成路径干预，而非追求统一内部轨迹。无新增训练。

代码commit fcae46fb1e147d25dc1ec9430d19d010eba4a98c，SHA bf737a38bca691e8454f68d5675b647c783517509429b30a98e7523c9582b69a；GPU controller job_01M92DCZWT00AY6YPHN6MVZSHK exit0（13m4.833s），CPU分析 job_01M92E5DYQ0050R6AM0ZMDW3MS exit0，factorial-trace-result.json SHA fb03a5f80fef5313ea4700ed42546a4cbc9e1284b93b073b0b2571b5b4344942。

## 10. 源文语义交互与最小事实对照（EXP-031）

实际复核20个由四臂句级分数、数字flag、finish变化选出的风险case。每条绑定源文和四臂输出SHA，非代表性或独立母语评审。AF相对anchor的builder分类：4改善、4改善但残余、3混合、1退化、其余8核心保持或仍有共同错误。不要把计数解释为总体错误率。

- my-zh363：A/AF把子弹恢复为灯泡，F与anchor仍错误；my-zh378三种干预均恢复1610和月相，不能归为某一组件专属能力。
- my-zh102：A/AF恢复104500，却将桶误为立方米，AF又增加水；数值正确与事实正确分开。
- my-zh35四臂均把探照灯误译篝火；my-zh527四臂均将6月28日误为22日。共同残余表明仅复用这一融合增量不足。
- zh-my298只有AF恢复完整结束，但新增昨天；zh-my706 AF遗漏陡峭；zh-my816 AF恢复数十（中文源），参考12与源冲突；my-zh703四至六正确但数字flag误报。
- zh-my363所有臂核心语义正确，AF口语化导致明显负句级交互。高低交互不一定代表功能变化。

以6个实际语义现象准备12条最小对照：灯泡/子弹、1610/1910、104500/104000桶、桶/立方米水、探照灯/篝火、6月28/22日。同源原始prompt，原tokenizer精确编码，最长共同token前缀，剩余文本最小差异及EOS。四臂各12条，使用既有no-hook probe。比较显式路径logP差和条件交互；这是部分人工构造响应，不是完整语义概率或独立任务，不能用开发题训练。不同token长度、后续词、EOS和partial-offload都可能影响分数，后续分析须保留边界。不要把单个token偏好直接等同事实正确。此阶段仅实际准备和提交，结果尚待终态。

实际代码 67badc10255ab2bd10cabacc7fcec8858da9f319，SHA 7bd6f13669637ec7a5307419a12b611eef21617ebda3111e134013d76ca27f35；准备job_01M92EVBJ500EN40HJ6T58D6ZC exit0；review SHA be9d388faa9b0f161f31b18dfd381c1ef12cc9476ba0138c25872f6bc9185cfd，plan SHA 31214079abc6f7b5a3e695bf149c7736cde37f2f37482fab4ace8d2ec65ecd46，inputs SHA 01d5ddea93ecb221520a816ab3085a326de9b279275de46cf11417c8e4d7493d。

## 11. 最小路径分数的分项解释与层带干预（EXP-032）

实际48条路径完成并全部哈希读回核验。六组正确/错误显式路径的logP差（含EOS）：

| 对照 | s214 | A | F | AF |
|---|---:|---:|---:|---:|
| 灯泡/子弹 | -1.059785 | .569110 | -.593567 | 1.870137 |
| 1610/1910 | .428301 | .056779 | -.458487 | .814881 |
| 104500/104000 | -.596777 | .151695 | -.039344 | .781295 |
| 桶/立方米水 | 4.551913 | 3.076140 | 4.387254 | 1.218563 |
| 探照灯/篝火 | -.351302 | 1.553011 | .550368 | 1.449375 |
| 28/22日 | -2.241518 | -2.351329 | -1.936526 | -1.853932 |

分项复核：灯泡F首分歧+.437245、EOS-1.030845；A/AF首分歧+1.477785/+2.546568。单位首分歧四臂均负，AF -1.802149 vs anchor -.646229，正确路径无EOS仍正但不同token长度；数值恢复与单位退化可以并存。探照灯anchor首分歧+2.691957，后续-3.043259，四臂自由生成均错，不能由首分歧或人工路径正margin判断能力已恢复。日期AF首分歧-2.146168，仍不占优。年份F无EOS+.122819，EOS-.581305抵消。人工短答案的结束概率受未完整翻译影响，不能解释为真实生成完整性的直接证据。区分首分歧、后续语义表达、结束概率，并用完整真实任务核实；单token、单路径和整体词表KL皆非独立充分的质量或训练目标。

下一项已提交的可证伪假设：s214→A的Attention增量是否集中于先前路由和MoE轨迹热点。将192个真实部署Attention目标划分为热点L17–25及L40–47（68张量）与其余31层（124张量），精确复制对应已舍入payload至s214，其他权重保持；复用已有s214与A端点，仅新增24条相同显式路径。组级干预不能证明单层因果或普遍重要性，也不因组的正负结果直接改变剪枝掩码。新层带实际构建和GPU评价尚待终态。

实际路径result SHA 9894cdd2f6aafef73fd6d88710a38ea149ccdf2b2a7b006d34ac00057a59b48a；控制器job_01M92EWQY100GKYGD5JGPM2BY8 exit0；独立文件读回 job_01M92F7APE00WSY0266ZXRJB63 exit0；分项代码 a3dcf3afdc0a5fbae68fe98536085b4520bd74a8、SHA781e4506ef73961bd81543ad462e08a7eb57f4779829a06086d6618628d5f1a8，job_01M92F9VGZ002VHYDA5VA0AJX2 exit0，decomposition SHA c1177457ab0be5bd40e17a8a4670b2f7073dcea1dd92299f33d786582eb811a1。层带代码 e3519879f7f25b4e78aeb1fac343044ce8371dd2、runner 96f46ef23e4ee432cadcf6265de52acf33445ebf；job_01M92FDEEC009EWWCY47VEQEYJ running。无新优化器更新或正式资格。

## 12. 层带干预反例：轨迹热点不等于功能贡献（EXP-033）

两组真实部署权重已构建并核验766张量。hot(L17–25/L40–47)68 Attention张量，other124；文件均11294002976 bytes，SHA分别9fb885c8c94a7a705a192821d1db18cc1a0aaad09a938323e8b4bc570713bfc5、bf27eafb020f46ea3dce0ad2719325aa04854c867587b74909ed211dbc7315ef。实际新增24条相同显式路径，复用0/A，全部SHA读回确认。

| 对照 | s214 | hot | other | full A |
|---|---:|---:|---:|---:|
| bulb | -1.059785 | -1.062687 | .443474 | .569110 |
| year | .428301 | -1.018043 | .040266 | .056779 |
| quantity | -.596777 | .519985 | .414643 | .151695 |
| unit | 4.551913 | 4.634419 | 2.991104 | 3.076140 |
| entity | -.351302 | -.236352 | .443537 | 1.553011 |
| date | -2.241518 | -1.730257 | -2.186760 | -2.351329 |

灯泡首分歧hot-.092915/other+1.354115/full+1.477785，非热点贡献明显。数字总交互-1.379710，两个单组均好于完整组合。年份总交互+1.462857主要来自EOS+1.377341，去除EOS仅+.085516。实体组合总交互+.994524；单位非热点组削弱正确首分歧。不能把内部变化较大的层视作功能集中区，亦不能认为热点组无用。层带大小不同，固定一个anchor及既有Attention增量，六个开发语义对照并非总体能力或单层/单头归因。保留路径分解与反例。

后继已提交同一native200双向任务的hot/other真实生成（各202请求），复用s214/full A，配对检验及风险语义诊断，避免继续任意细分搜索。实验结果尚未取得，不改掩码、不重训、不晋级。

构建及路径controller job_01M92FDEEC009EWWCY47VEQEYJ exit0 (4m2.254s)，24文件读回job_01M92FNE2800AG7Q8MJBXF1V5F exit0；receipt SHA f210d54df8e9f260c85401fdadb048e838b840e78cf9889540ff214de92a6e87，result SHA c40aac1546356db44e165f069e4f17f9f220f9afd77fa30631122418bdac43ae。native分析代码 df5af3906d8d428c7f6b1fe233d4d023ffd59e63、SHA f62ae819bb0704ba59809ad053a83dd7bd7a09a00400d2501d77ddc3eac3cfa2；runner 0ddde583422ea6eefe258c04e25b917ba17e5a3f，controller job_01M92FS1YV00TQTX43XZ29ZCF1 已提交。

## 13. Attention层带实际翻译终态（EXP-034）

hot/other新增404请求终态exit0，复用s214/full Attention历史404，四臂202请求对象逐项相同、每臂200唯一+2一致重复、request/response/server log SHA验证。chrF++ 0/hot/other/full：zh-my 36.787106/37.068381/36.799392/36.955118；my-zh 18.507605/18.469028/18.359646/18.697982。配对句级交互均值-.229600/-.010061，CI95[-.811527,.317389]/[-.896041,.854351]，全单项条件边际CI跨0。四臂中→缅各1条length、缅→中各0。现有Fusion 37.110449/19.432519保持综合候选。层带任务不支持继续盲目细分；20风险case仅筛选未做新语义复核。任务非独立资格。controller job_01M92FS1YV00TQTX43XZ29ZCF1 exit0 (8m29.132s)，native result2949db4337e70e18a497a33af531d7b57cb3d225650610409716a5dc8c791bf3，factorial result9c4f4dfa56ec97db1b618d03118cee7aa4efebc9f270ee90f96b14de43581a55。

## 14. 条件记忆与低活跃专家功能迁移（EXP-035）

区别推测解码、外部源文条件双语查表、Engram式内部学习记忆。低活跃≠静态可迁移；冗余可删，稳定词组功能可研究查表，长程/动态组合功能保留神经计算。真正迁移目标应为相同h的MoE128(h)-MoE64(h)（包含重新选专家、重新归一化），而非跨模型hidden直接相减或把权重当词典。分离源文组，比较zero/mean/shuffle/低秩/查表与oracle，衡量局部预测误差及真实任务；因果可用键，未见/歧义/低支持回退。先外部概率补偿，再决定两层以内内部残差与门控。CPU mmap/低比特表需计算全包大小及传输延迟。

实际冻结train2000/dev400，ID/article/source SHA互斥，非EOS位置zh-my32607/my-zh4128。全局target历史1–3 token门控命中18821/259，top1 13621/110；源文2–4 gram近邻条件门控命中656/91，top1 347/51。source条件支持较低；缅语byte-fallback可能夸大短token覆盖，不能当词义覆盖率。固定support>=3、max>=.5，不调开发集门控。32条分层dev（16/direction）804 target positions，固定概率mix .15，K128与Fusion no-hook实际logit试验已提交，结果待终态。无需训练或改掩码。现有语料为risk-selected实验标签，不是独立gold。详见[独立方案](https://github.com/kaicreator-mm/mt-pruning-platform/blob/research/r32-capability-recovery/docs/research/r32-ngram-conditional-memory.md)及Engram [arXiv:2601.07372](https://arxiv.org/abs/2601.07372)、kNN-MT [arXiv:2010.00710](https://arxiv.org/abs/2010.00710)。

M0 result f1a9203defa50bdecb17314c2829ebdafb24e9fce368dd69aff3ceeb925f7499；M1 plan d143d052eb6f191d4eff05b2a290b127d12975ae5763a13687d312750a53bddc，input9e9116cc37962d1b1949a3c3e9215ebe47feb314d44cf48699dcc316cee72edb；CPU prep job_01M92GPCPG00CZNX1S81AF7WPZ exit0，GPU controller job_01M92GQV7900HTC72S7359QZ1M submitted. K64优先，K48暂停，正式质量门槛不变。

## 15. 外部N-gram概率补偿终态（EXP-036）

实际64条无hook轨迹全部读回SHA验证，804位置，32个既有冻结dev源。固定.15混合：

| 方向 | baseline/global/source NLL | baseline/global/source teacher KL | global/source门控位置 |
|---|---|---|---|
| zh-my | .484018/.507757/.483967 | .254162/.283201/.254285 | 304/5 of512 |
| my-zh | 1.574883/1.577742/1.573421 | .686537/.688470/.684735 | 19/8 of292 |

全局混合双向NLL、KL变差；source仅13/804介入，不支持稳定质量结论。短Token覆盖高不说明模型本身缺失的词义或事实已补偿。源文约束更符合MT，但近邻支持不足。不要盲目增加表规模或调.15系数追开发指标。controller job_01M92GQV7900HTC72S7359QZ1M exit0(5m5.965s)，64文件读回 job_01M92J3D5700WJP742N8MTJCMD exit0，result SHA b6e7df3f3500961686abd41ab0056a8ad8d41fd1c381f8700d36cf64a741c3dc。固定正确前缀及Q4/MP差异，非自由生成或专家转换。

后继外部M3a：源文Unicode字符2–4 gram加权Jaccard（非byte token），仅从冻结train2000检索，源文选择，不读取参考答案作选择。选出17个native200有可用近邻和匹配无共同gram控制例的样本（11/6），相同原始源文与Fusion，相关示例、同方向近长度不相关示例、历史无示例三臂。筛选只针对暴露开发集，样本少，检索阈值未放宽；这属于上下文记忆，不是内部概率混合。准备代码 c195e9c161633bc36a024a827bc8354407980253 SHA78c9f3865d24fcafe0571c328b95fdcaeaaae9fd2db4748897bd18a643fd3ca1，CPU job_01M92JD12A00PCWEX0PM8TNWTC exit0，selection88cc8715b1c035e4865783df9040af2565a3cd94ef6deaf725ce102547352864，retrieved panel66e75c6a1394e2d2d7aa5b8c27fa6a1a409ecab7fc3e2aa4323a984e05e2e479，control panel427ea20efaa93d8133dc28e17695014358500652f3514c5c494b9f6e81f94545。分析cb39ec83a4f198310fc0d692f01ed2e6915438e1、runner2120eaa8a9b42295ae121529c3249a467402fc62已提交GitHub；部署时22022 SSH banner超时（job_01M92JFKDP009CV9CSXK9H9YC8、retry job_01M92JGG4900W6BD8GBMRGD76K均exit255），新GPU任务尚未启动。

## 16. 被剪专家同隐藏状态残差记忆化终态（EXP-037）

实际复用46历史teacher trace，逐源索引分组，同索引反向归同组；22 fit组198位置、22 holdout组216位置（中→缅81、缅→中135）。L18、L22各414位置，原HF FP32 router/expert对相同h重算MoE128与MoE64，含重路由和权重归一化，不跨模型hidden直接相减。46输入trace SHA、712源张量内容SHA。训练组建立静态历史键、源检索、joint；比较zero、方向均值、rank8 hidden、shuffle。holdout结果：

| 层/方向 | zero | ngram | shuffle | rank8 |
|---|---:|---:|---:|---:|
| 18/zh-my | .247637 | .290136 | .296644 | .269237 |
| 18/my-zh | .319272 | .323909 | .334454 | .336754 |
| 22/zh-my | .305179 | .332651 | .357334 | .315902 |
| 22/my-zh | .301665 | .312030 | .318514 | .318760 |

全部简单预测的分方向组均值未优于zero。历史键虽优于shuffle但不足以补偿，source在zh-my无覆盖、my-zh全覆盖仍明显恶化，joint也未获益。HF局部与GGUF观察聚合相对误差约.105–.108，不宣称部署精确结果。当前不支持静态向量表替代专家。下一步分析残差与当前h、路由选择、被删质量的条件依赖与可预测上限；只有实际证据支持才尝试学习式门控/投影。样本少、方向不均衡、teacher侧h，不否定一般Engram方式。CPU job_01M92J7JTY00K66ECN9SRN03QZ exit0(7.444s)，代码57b02eb8521493130978c4262a9b622b73557678 SHAad1bc591c9a8ce13e5acb8d813bc973732ce1b73eef7c470e41944ba05920ce6，result a4c2456c2a44a5380c60ec90345a96834c2f0521e4b2ce7f7d42c3dc488dc47d。K64先行，K48暂停，未改模型掩码、未新增模型训练。

## 17. 源文检索上下文真实翻译终态（EXP-038）

SSH恢复后，实际提交相关示例和不相关示例各19次请求（17唯一+2重复），历史无示例Fusion复用，原始source/reference保持不变，request/response/server log SHA校验、重复token一致。controller job_01M92K34S8001HCX1WD7WQA9GJ exit0 (1m28.587s)，result SHA c53acd5cb2f1d692dc69e13077c99d30507b9f4474ec7de81c25bed675853464。original/retrieved/control句均chrF++ zh-my33.882800/31.272972/31.018702；my-zh25.718485/19.585372/19.632464。retrieved-original paired mean -2.609828/-6.133113，CI95[-6.840150,1.551525]/[-10.452903,-1.891233]；retrieved-control +.254270/-.047092，CI95[-1.908104,2.546421]/[-5.900488,6.708537]。此选样17条的上下文注入未获益，相关示例未显著优于无关示例。保留不相关上下文对照；不要将额外提示词或token的作用误归因于检索知识。外部后续优先源文对齐词组、局部候选概率补偿，保持原提示结构，不扩简单示例拼接。非独立质量验收，近长度控制并非完全等长，不否定所有外部记忆。

并行内部M2b实际运行：代码 a4eb4b2473e6cb5a478742f86a7dc813182d84c4，SHA3688f75e62a3465e4f0da19d8339587c23fd8181d0bede49336580f0d7b7914e；CPU job_01M92K5CQY001S1HYJ0SVH2TM5 exit0(6.400s)，result SHA65704e6332294057bf416f49246041c5c76adffe2746535cb047cbba63e46873。固定同一原HF FP32局部残差/teacher h/分组，retained route、hidden、joint、conditional history核对照，固定rank8、ridge，组外fit四折标定每方向[0,1]缩放门控；以保留MoE输出范数作预测尺度。另有仅用于表示上限的holdout目标投影oracle。详细指标读取job_01M92K71CZ007X6DWEWZV1R8NV exit255 SSH banner timeout，journal读取job_01M92K84Q300E8Z0CFJ7HMST3Z timed_out，尚无M2b分项判断。无需重跑已经完成的M2b，恢复连接后读回实际result并同步。最近成功观测07:55:06Z GPU0%0MiB，两路线均终态。K64 incumbent不变，K48暂停。

## 18. 条件记忆门控终态与表示上限（EXP-039）

M2b结果读回SHA65704e6332294057bf416f49246041c5c76adffe2746535cb047cbba63e46873，job_01M92KHTCD0048CGDKADDHEN7G exit0；不重复计算。L18中→缅/缅→中zero .247637/.319272，conditional .270629/.342701，gated .249384/.327058，rank8 oracle .245100/.315072；L22 zero .305179/.301665，conditional .322132/.314649，gated .305326/.301945，oracle .302665/.300479。全部简单条件预测和gate组均值未优于zero。gate降低损害，不等于恢复能力；训练rank8能量 .280814/.452871，holdout目标知情投影改善小。必须区分表示上限和可预测性。

## 19. 学生侧同h残差结构（EXP-040）

复用46实际base K64 trace，414位置/层，原22 fit/22 holdout组，原HF FP32同学生h重算。将R=MoE128(h)-MoE64(h)精确分解为遗漏专家加权输出D与保留专家混合变化M。比较fit rank64、gate和目标知情oracle：

| 层/方向 | zero | rank64 gated | rank64 oracle | deleted-only oracle | reroute-only oracle |
|---|---:|---:|---:|---:|---:|
| 18/zh-my | .209584 | .212206 | .201252 | .123042 | .168456 |
| 18/my-zh | .329774 | .335309 | .317290 | .186845 | .272957 |
| 22/zh-my | .286276 | .285070 | .268004 | .174742 | .230943 |
| 22/my-zh | .301964 | .305156 | .291917 | .184332 | .241037 |

fit rank64能量.868878/.867188，但holdout oracle空间仍小，只有22/zh-my门控微改善，不支持普遍恢复。精确D oracle空间明显，D/M近正交（平均cos-.008至-.027），不是可部署预测。HF retained vs GGUF差.104–.107。代码5d00c162bb435178e56820efa48daaf455ea7d2e SHA110a34b10bf136a8ec009dc783d1f02bcacf295f4fc11e47447d0d65e957cbee，job_01M92KN2E400FC9P22NGJ9SMGA exit0，result da4969d8065171c259b1b857748b4d219b49e753f19fe8a2b7a3e8ee8ad2f53d。非Fusion状态、非实际翻译。

后继扩大源文多样性而非盲目扩大rank：实际Fusion on-hook capture 128冻结train源、32隔离dev源，前至多8 reference tokens，1439位置，原K64/128 HF局部结构对照，固定rank64及fit-only gate。prepare fea273ed9fdfa41d0c292c611b9926dd85437438 SHA f054959106cdb45910c7c641fcb19a37f82f0a79162bed0b1b1433a58fee2091，job_01M92KVNDD00ZPRTSZGW77XCXD exit0，plan f6e71f9a6a82244389dae870df279f4b3e22b011f4b150bceaf40a018b6bcf87，input6a537e64db5afe42cf183199118e37c27814c680567e89bfbfd9ea21d0f4a8ad。analyzer0ad1456c1125dda6c32b08051cc78bd9136eb50c SHA3bb84cfc4aadddc761391976936f34559231c6611296cfd9663a97e160d21884，py_compile exit0。runner77d4c9ccfe0643e00132c542ead7fe23a93fb479；job_01M92KZ4BC0089MC6ZDAPDC18E exit1，原探针明确拒绝 sample count>64，无捕获。保留原失败记录；修复调度为64/64/32，原160源计划和探针不变，各批独立lease，硬链接统一全局索引。v2 runner4caf577b8a9b57cf3de5a00723217f01ed2bb02c，controller job_01M92M6GE800TB0S4384ZGWQR1 已提交，尚无终态。没有更新Fusion权重。

## 20. 外部完整Unicode词组局部补偿（EXP-041）

冻结train2000建立source Unicode gram与完整Unicode目标历史的句级关联，support>=3、P>=.75、lift>=2，固定top8候选且p>=.01、模型top1<=.65且候选不同，boost ln1.5；复用64真实logit traces SHA，804位置，原提示不变。matched association zh-my17/512、my-zh7/292；gate0/1；unrelated association13/2、gate0/0。两方向argmax均未变化。zh-my NLL/KL不变，my-zh NLL1.574883→1.573933、KL .686537→.685587。单个门控不能支持实际质量。句级共现非真正词对齐，不扩大阈值或无约束表，下一步优先双语对齐的词/短语级记忆。代码bca42cdfa772583e7445f5e17489cd34416dff7f SHA11375ab5026ab4927da7f9ed9aed7f7049a32d4d526de0c00706afb0cd7c0f9b，job_01M92KQY3100FZH9BXV788JYAR exit0(14.365s)，result d41219c747fbcc1289ebf56616eba8de75c849017b86bd53cc47f970c3eb9331。固定前缀，不宣称真实翻译提升、专家转换或正式资格。

## 21. 源文双向对齐与外部短语记忆（EXP-042/045）

冻结train2000/dev400，源文组隔离。以Unicode grapheme非词单位，双向IBM1+固定对角先验6轮，mutual anchor grow-diag抽取一致短语，长度<=6，support>=3/dominance>=.6/source coverage>=.25。实际合格key538/318（zh-my/my-zh），源文选出的候选参考出现1087/1556 (69.86%)/492/849(57.95%)，同方向不相关源文346/1556(22.24%)/46/849(5.42%)；目标unit覆盖1613/15555、607/6611。参考出现非词义对齐gold，不代表实际翻译收益。代码1ab88112174312daf4fdec005e17452868e1c517，job_01M92MN4ZK006BT6VF2H2BJB17 exit0，result0cde56ddd38cc845e9d8d14380270b458a5c0e5965622d169cfcbd2fffe39c61，lexicon ad294bd878069388ca637e3a8448cf6598f1bf6a59cbe131232e48a37b10dd99。

实际完整grapheme续接回放（同804位置/64已验logit trace）首次漏struct import失败，修复edbc1b947e12a7233da42fe0c2cd66ca37d896d8/job_01M92MTCA300TZE4FEXGBYNBPY exit0，result a01a30e1f38ffd34c4fb1d96e61ab2dc7ffb477afd86c6c2428d317f28039ac3。matched prefix/candidate/gate zh-my10/0/0，my-zh7/5/1。进一步利用训练对齐真实target span和tokenizer offset边界，2000/2000目标encode/decode完全一致；raw序列至少3训练句支持，已出现prefix须含完整字母，允许后继partial byte。中→缅4664对齐出现/1196精确token边界，132/538 key可实现154变体；缅→中2408/1148、162/318 key、162变体。raw matched prefix/candidate/gate20/18/0、5/5/1，控制5/5/0、0/0/0。均无argmax改变；my-zh NLL1.574883→1.573933，zh-my不变。代码b12177c3a1bd72082ad718c459fb85033aad0fb8，job_01M92N3GEY00S0WKSKXW3Q84ND exit0，result1aeabe682c1ca28bb9022e5ace41c5b1e7e2e62a5eaa1521515ba616bb54de45，token-lexicon07b974b0b7e93a93667402d3bf20e0483800a2d7d105c89de815a4e2fd56f710。词组相关性→模型需介入位置→实际自由生成应分别验证。保留词表，后继研究短语起始/完整序列，不重复相同续接回放或放宽gate。原模型不变。

## 22. 实际Fusion学生侧扩大源文（EXP-043）

三批64/64/32完成；controller job_01M92M6GE800TB0S4384ZGWQR1 exit0(10m18.621s)，160轨迹、754 HF张量内容哈希，1439位置/层，1151 fit/288 holdout，128 train/32 dev隔离源。capture ea20bd1502fe6ebbd9e0e4b0592f189eb4b3afd6ef2d56055e7cef34acf5b6b2，result24ba1756d828c3b9b4fdd1da4d6269829c3c26894394bb5e4ff5f4836524cd17。L18 zh-my/my-zh zero .332589/.489995、rank64 gated .337229/.484271、basis64 oracle .309774/.445799、deleted-only oracle .195592/.243227；L22 zero .301419/.433222、gated .302232/.430888、basis64 oracle .282307/.403799、deleted-only .185577/.251012。fit rank64能量.485803/.452693，较小样本下降，heldout仅my-zh微改善。HF/实际GGUF retained差约.104–.108。应按被删专家输出与保留路由项分离学习，而非公共低秩扩展；局部oracle非可部署预测或质量验收。

## 23. 原始Router命名空间与专家专属记忆（EXP-044）

原128 router的top8保留专家在同HF h下为K64 top8子集。精确M为保留专家重加权，D按被删专家ID+方向建均值、N-gram(不足回退mean)及rank16 hidden预测，原路由加权、retained norm尺度、fit-only四折门控。实际16隔离源组/方向，配对组bootstrap10k。

| 层/方向 | zero | reroute gated | mean+M gated | ngram+M gated | rank16+M gated |
|---|---:|---:|---:|---:|---:|
|18/zh-my|.332589|.269059|.253457|.248955|.228143|
|18/my-zh|.489995|.433143|.414309|.414164|.395838|
|22/zh-my|.301419|.239819|.224076|.217424|.199295|
|22/my-zh|.433222|.362933|.348278|.348829|.332381|

ngram+M相对M配对均值-.020105/-.018979/-.022395/-.014104，CI均<0；相比mean仅zh-my额外收益-.004502/-.006653 CI<0，my-zh CI跨0。rank16+M相对M四组-.040916/-.037305/-.040524/-.030553，CI均<0。Ngram支持调用90/14/92/13，非纯ngram的联合收益。按专家命名空间分离预测有效；保留仅reroute和mean对照以区分贡献。代码bc8ee6af40fce193b3e63dca9b2e49a4e0b19bc7，job_01M92N05EQ003CP81P7EPK6X64 exit0，result1c579a1913cf60afa53a4beee3455626aa3945df176e3d2056ed55ea370a106b，increment23fbc648d485fcd22817bf49a13872af32f23028cb9a125117006984fe5d55ce。原HF局部参考、非自由生成、不能据此进一步剪枝。

## 24. 从局部预测导出实际运行侧车（EXP-046）

fit-only primal W,V、原router/bias/keep map和fit gate实际导出。L18 69 records 16008808B，L22 71 records 16320128B，共32328936B；与既有dual heldout预测相对误差最大差5.751e-10/5.183e-10。manifest dbd4d332e159688cb734508dcceba94ec4643eb182692d4a1c8bfeaf2828d0e6；export baf924d21e8da470a5741cf3b432be41f4e03460，job_01M92N9PWW000RDT4GN3KH1ZVB exit0。C++隔离hook真实读取ffn_norm/topk/weights/weighted/out，校验聚合；精度导致原router保留expert不在实际top8则skip；M真实重权、D rank16、F32后端写入读回，off/observe/reroute/joint同4源固定前缀。代码4da8a052c18f9d428da0cc8d7d22955e35f07e8f，初次链接flag失败job_01M92NDKG7001XF1R44520ME75，明确libllama.so路径重编译job_01M92NEMZR00PM6KQP62ECZCYA exit0，binary73df71ebe612aabfea9e6ef41fd8c6ec3ce4f3c1c5502d18fcb2f51e72fed8b2；runner c792d206325c6c407e08ff92a453f6ff56afb4d1，controller job_01M92NGGT6007TSNGMXZWJTW8M submitted。未取得runtime终态，先证实实际logit传播，后自由翻译/性能。不改GGUF或专家mask，K48暂停。

## 25. 实际GGUF运行时侧车注入成功（EXP-047）

V100 controller job_01M92NGGT6007TSNGMXZWJTW8M exit0(54.026s)，4隔离dev源、32固定预测位置、16实际logit文件。off/observe/reroute/joint NLL1.444556/1.443744/1.442188/1.420876；相对observe argmax变化1/0/2/1，最大logit差1.631878/0/1.829320/2.023947。联合四源852层-token位置全部eligible/patch，route_miss0，missing calls1697 supported1342，实际weighted sum最大相对误差7.57808e-8、max correction relative1.07643；F32写回读回均通过。result5efbaeeef296d6c238ed1bbb05ce437d6da346480a7e5c085442fd189f83da5c，plan884c2ccc91a63783f6cad122f6be633495fe7231d8b9201ead5b90674238aa12。验证实际后端传播，observe也改变logits，因此同hook对照必要。小样本NLL非真实质量。

后继实际自由生成：16长度分层native200源(8/direction)、四模式共64请求，保持原prompt，无参考prefix，max640、同C++ partial offload，比较chrF++、配对句分、finish、实际tokens和运行成本，非历史server等价。代码8aaa518375a709e17162d85e7c4e3d384b63568b SHA3cbdbfbed66345ad504f79aa9ae375b90fc9aa9d61adc23dec8b8fb02964a360，compile job_01M92NSVHT00G7P6YHN1988P5Q exit0 binary0d98ae64c4f6ed0c23be16fe384959542a499b8e4fa186c87eb7c07c3d43d343，runner a646bb5a62563c2313fa33f12fa6cb7bd02cb102 SHA c048300a99f20bfc4dfa0b1e0071736f7ba1267b7635c0de9de8cc24f7a2678c。plan d7f068f94a2e5a2014187e5a4a79b00e33b66952f433bbaa466881cd8754bdb2、input c19c3772be03c4610f2a1e2b57dd352fcc3a2fb53e74afbc9892ffa790104196，controller job_01M92NW66Y004KR25CF6CPDPYR active。08:42:28Z 5813MiB，0/64完整请求（启动阶段）。未取得自由翻译结果，无正式模型晋级。外部词组记忆作为独立资产，后继研究词组起始和序列级消费，不强行合入。

## 26. 两层侧车实际自由翻译（EXP-048）

16个长度分层native200源（8/方向），64次实际四臂greedy请求，无参考prefix；controller job_01M92NW66Y004KR25CF6CPDPYR exit0 (11m32.347s)，全部64文件SHA读回，result620be69711e2c89f80c06be3e5f3d7e3d9ca10b9aec8c76add03fe768a25dfc2。off/observe/reroute/joint corpus chrF++ zh-my43.262718/43.290734/43.890831/44.537096，my-zh15.546423/15.506311/15.668495/16.581830。joint-observe配对句均+1.489976/+1.776063，CI95[-.712562,3.911274]/[.219514,3.905057]；joint-reroute +.722698/+1.534957，两CI跨0。所有64请求无length，route_miss0。实际解码开销joint/observe zh-my1553/1544 tokens、114585.97/113808.05ms；my-zh193/192、13906.28/13817.735ms；非生产速度基准。10个文本改变样本builder定向检查：zh-my706陡峭恢复；zh-my527日期仍错；my-zh35仍误译篝火；my-zh685 joint引入不适当的运转状况，参考与源意可能反转。真实质量不能仅用chrF，非独立母语审核。

保持侧车/门控固定，另一批16源（8/方向）与前16 ID互斥。runner0fffb52c646228f7dff56cc764b95a8509886a76，初次job_01M92PQ05100RN6CHKT9EYZZ37 exit75，租约MT_PROCS_ACTIVE n=1，未执行raw，保留plan778522ac438f608b7b4ff61ee1778fd87d0e7835579a82557479c5159914f006、inputb5fb4e2133b14db56708939d720a5d81cc109280db4851c6ff567e1f32736b97。resume94f33ddde66da3169485035f9071babd0c98337c，固定计划和输入，最多6次仅rc75且无raw时重试，不绕过共享锁。job_01M92PTY8400QCM4NARVP9T893 active，09:00:22Z实测8/64，GPU5711MiB。无模型修改，未晋级。

## 27. 外部短语起始和序列级消费边界（EXP-049）

固定外部训练表和既有64条logit轨迹，804实际预测位置，匹配source/unrelated control。词组第一token在神经top8、非top1、p>=.01且top1<=.65、因果历史未完整出现，固定1.5 boost；参考未来仅事后标签。matched zh-my gate2/full_match0/argmax changed0，NLL .484018→.484352；my-zh gate7/full_match2/argmax changed2，NLL1.574883→1.573898而KL .686537→.687145；两向top1正确率不变。unrelated gate4/0，中→缅1次错误argmax改变。代码107e6a001da3bba1fbabd3c6a2071e9ae153c264，job_01M92PRQCN00JV01NZTQNVYW6S exit0，result ff688807a0584b2d61b7b53b0d65a6777f50809d6396f629416809a1cda72ea5。

再使用16真实生成源的同hook observe/reroute/joint候选，源文不重叠对齐短语加权覆盖评分，匹配/无关source对照，平分回退joint，参考只事后评价。16/16有词组，两种source均0次改变joint，收益0；target-informed oracle句均43.874360/16.093899 vs joint43.504646/16.000514，候选池改善上限本身很小。代码862cbc615b720d17a3b8d5159b82f1504c8b23ed，job_01M92PWWWP006V3DWQATKSW0P8 exit0，result b3d51ad42782ae2489e38771b4faef38d2ee9c7b76aa478501bbaf427b08b038。外部后继应针对实际错误、高信息术语/事实、可区分候选的更可靠对齐，不扩大普通词组阈值或重复当前回放。两条路径独立，K64 incumbent不变，K48暂停。

## 28. 两批互斥源文的真实翻译累计结果（EXP-050）

第二批controller job_01M92PTY8400QCM4NARVP9T893 exit0(13m28.452s)，result f0d97b36daa6a1a060e7b5c50b147e9e1922c524613885226164723a8e0cb05d。累计分析代码0c11f4251f73aea60912f2911948bf13ac3f6d50 SHA82af51a4086a4c43ab44b7c19b4ca4174d5f823022247e7fe33e4fc710e0e762，job_01M92QMFHZ00E9KKJ06DKK98TJ exit0，128原始文件逐项SHA、32源ID互斥、计划和原source/reference绑定；result a78dff30fa010307c81a8dfbc555fa42c75fa247351f405ffebeaecbe96ae55e。off/observe/reroute/joint corpus chrF++ zh-my38.880704/37.621356/37.384573/37.467590、my-zh15.725298/15.722281/15.655708/16.038414。joint-observe句均-.136819/+.611982，分层源句bootstrap CI95[-2.311512,1.729369]/[-.272735,1.721965]，两批分别+1.489976/+1.776063和-1.763615/-.552098。joint-off -.737823/+.624429，joint-reroute+.281188/+.708392，CI均跨0。zh-my off 0截断、observe/reroute/joint各1；route_miss0。首批正结果未稳定复现，不晋级，不盲目扩大原配置。区分Hook扰动、路由、小型神经预测的收益；局部残差结果不可直接外推任务。

后继仅解码阶段observer/joint两臂，复用第二批16源及64历史请求，仅32新请求。callback保持注册但prefill无读取/修改、每个decode位置核验inventory/coverage，不假设no-hook等价，比较首token与实际翻译。代码cafb556f7ea4433148b750f7278ba555e3a3023f SHA72a22d55770da7bd9432ceef5b912d727e60686114eb22bcf139e6291b7e3c16，compile job_01M92QR07E00QV39NGH9KFMFG3 exit0 binary8fd43adfb7e1a488ab059e9a02182b9e5150e472ba5b56ff06fabd4451b95b30，runner eca39923858405f13efd5ee0c0a869dc283199d3，controller job_01M92QTB8B00V24GJ8TG4BK9HQ已提交，待终态。原侧车及GGUF不变。

## 29. 外部源文条件事实记忆与显式年份修复（EXP-051）

完整native200与Fusion历史202 journal，200唯一，40源含十进制数字。Unicode decimal规范化，raw digit multiset差异仅告警（文字化/换算并非错误）：zh-my19数字源/10差异/5显式年，my-zh21/11/5。源唯一显式1000–2099年份、目标唯一3/4位年份slot且不等、目标数字script一致时，确定性原文年份修复，未用参考选择。三条实际修复zh-my331 995→1995，my-zh33 2008→2009，my-zh45 1955→1759，其余37数字源原样。三条源文年份均正确恢复，编辑句chrF++变化+2.689760、+7.220103、+6.537012，my-zh均值+6.878557。my-zh45仍有9000年租约错为600年，非整体翻译恢复。诊断代码f06e5037e98aa90907cded4fa188adab7166e06d，job_01M92QFHGB008A0PJT5WDKE623 exit0，result21f8237f3e19b53cffa2df25d0d7a04a0e0387ac6092acc035b877842998a832；修复代码d5847d017f29769c86f988c57a35d3af2c5785e7 SHA5fb481516b5158dfb33cee95ff555b591986dd83945e9e424cc0558f75bbe2f5，job_01M92QKKQ3005D17M4AFGARVCB exit0，result03aa922aa913033df7422c4eae579a0f43136240b99fe5c0fbc3b6166d0011fa。区别静态词组记忆、源文携带的确定性事实和动态语义推理。限定年份规则在暴露开发集上构造并回放，下一步新源文误改/精度验证；不扩大所有数字替换，不宣称在线质量资格，不删专家。Gateway并发额度曾短暂拒绝查询，后续实际任务完成。两条路径继续独立推进，K64 incumbent和质量门槛不变，K48暂停。

## 30. 同观察模式的阶段补偿诊断（EXP-052）

两批实际128 raw SHA核对通过；独立CPU重算累计文件 ngram-shadow-free-cumulative-v1.json SHA b884bbf8156032f694351bd4f52b51a2233974e2963545230b56a4ad50129b1c。普通源句bootstrap joint-observe CI95[-2.430715,1.897438]/[-.385971,1.884041]，与EXP-050按cohort分层bootstrap结论一致，不能将两个累计分析当独立模型实验。第二批off/observe/reroute/joint corpus zh-my34.539656/32.348170/31.243710/30.850492、my-zh15.908345/15.943668/15.642993/15.482759。

与EXP-050后继decode-only observer试验互补：本轮保留全程observer，仅控制联合补偿发生在prefill（含首次生成决策）或decode（首token之后）。从两批每方向选首尾变化诊断源、优先纳入observer-only loop，共8源，16新阶段请求+2源各2模式见证=20；复用历史off/observe/joint端点，见证不一致则限制历史比较。不调sidecar/gates，选择是后验诊断不是独立质量。代码00a06fc9b6a14643ae4f8a3c3de2fcb31e7ca77a，binary e73b714f194ae7def2fd6bdb830b59ddc587c55bb08b2c7564726d5d1879507f，runner f9a8014255c6395571b88f6680e26f07b48cca8e，controller job_01M92QS9AD00YVGEZ9W36TEYFA 已提交，终态待取得。阶段归因不等于生产部署。

## 31. 从通用词组转向训练数字锚点事实保持（EXP-053）

普通高特异度词组筛选：固定856对齐短语，低频、双向dominance、source coverage及>=2正字单位条件，native200匹配仅1/5候选，reference存在而output缺失0。结果8e8b545214a098fcd22f4ea8af1e97d048dd95f664698e6372b8167e7e966e4d。停止扩大相同词组。

训练数字锚点：冻结train2000中唯一相同Unicode十进制数，邻近1–3正字单位，同article只计一次，支持>=3、forward>=.8/reverse>=.6。实际82/137 train anchors，8/18 context keys；native候选10/8，reference上下文6/7、output上下文4/4，reference有而output无2/3。lexicon689675361ed8b0d1ce43ca9a5fd1f2134e164797e6c0189e709f8a4d9fe33be5，diagnostic5fe49fcff3cc7894c4277f4695f3d5739f69d7afc94c619b8d10d3c9e51cd4f9；job_01M92QKG2Y00Y2F3BEKNSS0BSV exit0。保留源文正确已有数字、唯一目标槽、原文字script、显式整数，歧义回退。实际修复995→1995、33日→28日、22日→28日、2008→2009、1955→1759，5处均直接与源文一致；无关source控制0修改。corpus37.110449→37.146414、19.432519→19.592398；zh-my歧义回退3。修复脚本93a0eca9780df9248c5259b0668ebd7a8121d7cf，job_01M92QV2B500YRWMJY42KSEHNH exit0，result4493d76d46df5c990c579f9c1b566881cf1c119988e747ed520bcd9331b8d8d9。与EXP-051重叠3个年份、额外2个日期，不是8独立编辑。显式数字槽位规则不支持数词、换算或复杂语义；例如9000年租约仍可能错误。非新生成或独立质量，下一步新源文误改验证，不合入模型或放宽gate。

## 32. R31 历史回溯补漏（EXP-054–057）

- EXP-054：[#29/7372708675](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7372708675)、[#29/7372942058](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7372942058)、[#29/7374603867](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7374603867)。8源1128局部观察，Fit early改善4.68%而Holdout overall仅0.26%，中→缅early decode误差恶化11.01%；真实物理early-hybrid native33.94957/18.37202不达标。冻结Fit选择，worst方向优先，不能用均值代理资格。
- EXP-055：[#29/7377043138](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7377043138)、[#29/7405761447](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7405761447)、[#29/7414246765](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7414246765)、[#29/7415671931](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7415671931)、[#29/7415799375](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7415799375)。四外部教师16000目标加原K128 4000实际输出，区分结构、源文语义、权利与研究准入。行级不确定保留、非整批重跑；risk-selected冻结2000/400，train四tier1558/201/172/69，独立重组5文件byte-exact；不是gold。
- EXP-056：旧trainer静态发现每步不清梯度，不能把历史质量归因单因；真实合成mechanism batch4×320 13074MiB、pair2+2×512 16144.125MiB，672 adapters/10076160 params。checkpoint roundtrip≠精确resume；受控真实训练先step250 native，不自动1000。证据#29/7372942058、7414246765、7414846364。
- EXP-057：[#29/7420883262](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7420883262)，808真实匹配请求。s100 greedy30.473307/19.260595、RP32.425946/18.840645；s250 half greedy31.424964/18.720488、RP32.612736/18.618267；全s250 RP中→缅32.769770、greedy缅→中19.519417。独立权重/scale/decode对照，保留s214历史强候选；解码修复length不等于事实正确。历史回溯未重跑，原收据保持原资格范围。

## 33. 同observer阶段补偿终态（EXP-058）

实际controller job_01M92QS9AD00YVGEZ9W36TEYFA exit0(4m57.451s)，readback job_01M92R9SZG009MRZKZC6DMX5T1 exit0，20/20原始文件SHA通过，4/4历史模式见证exact token。plan bc40fe1b7c7cd2dd792b5e5d079b69284c12d156593c65bc995f4b4895acbefc，result bb0479376c498449ddf543876dfa1f1c833c7c05eaeae1efeeda2b8c73183def。8诊断源4/方向，off/observe/joint/prefill-only/decode-only句均zh-my40.297718/37.463330/39.339198/38.101535/37.904859，my-zh14.660790/14.660790/15.819210/15.989122/16.759638。zh-my off无截断，其余各1，my-zh均0。方向阶段响应不同但后验选择样本不能用于总体质量。保留全部证据，不晋级，另一个去掉prefill观察的实验与本实验互补，不重复运行、不抢占共享GPU。K64 incumbent及正式门槛不变。

## 34. 去除Prefill观察后的真实控制终态（EXP-059）

controller job_01M92QTB8B00V24GJ8TG4BK9HQ exit0 (10m56.184s)，result116e6021c3790216acec5716cc9fe1c7b925f43d952bf91959322c1b883817fa；32/32新增raw SHA核验，16/16 decode-only observe与历史off逐token一致。off/full-observe/full-joint/decode-observe/decode-joint corpus zh-my34.539656/32.348170/30.850492/34.539656/33.156291、my-zh15.908345/15.943668/15.482759/15.908345/15.943668。decode-joint相对decode-observe配对句均-1.667850/+.055203，CI[-4.734647,.250894]/[0,.165608]。去除prefill读写后长度截断消失，不等于联合补偿有效；route_miss0。仅在这16源及同runtime验证observer等价。复用旧固定参考前缀holdout按phase分析：L18首输出zero0/.012728，decode .374163/.549653、joint .256661/.444345；L22首输出zero .147255/.192395、joint .047296/.104132，decode zero .320689/.463325、joint .218294/.360912。首输出与decode有不同局部损失，不从参考前缀局部指标直接推断实际质量。后继采集真实学生自生成状态。

## 35. 冻结数字锚点的跨来源验证（EXP-060）

沿用训练词表689675361ed8b0d1ce43ca9a5fd1f2134e164797e6c0189e709f8a4d9fe33be5及规则，无重新拟合。复用两批36个ALT实际base K64译文，精确规范化源及article与记忆train和native200互斥；排除1条length。首次job_01M92RQFCT00QHMPWHBP0JWT2H exit1，实际journal标签eos而非stop；修正a9a763ff62007bbb3e6692ed598226e2e490751a，job_01M92RW6BF008A737KHGWGXKSZ exit0。35条(17/18)，新增1处1日→6日 (t:SNT.82106.8945，源10月6日星期六)，月份与星期仍错。chrF++31.136722→31.178135/14.561608不变；无关source控制0编辑；result b43ed0ef21dc5c3083bf6b9af59a1d96618a8ffee7d8e27f4b9ccf74b9d81fbe。与原5处不同，共6处不同事实修复，非全句恢复或通用精度。ALT历史来源非新独立正式测试，后继真实新dev源验证。日期是复合事实，不孤立把数字正确视为整组正确。

## 36. 真实学生自生成状态采集（EXP-061）

不再默认参考前缀足以表达实际生成状态。C++2a971c9bcd888c9d38cc68390ae82b913e98e510，binary9ccad72832d489d2ced2933840ff1d907c426b0e04fd8cfe726ef9efcf51e4e5，runner bf93e17df438ab1ea947be531b893a985d4f7547。冻结24新fit源（12/方向、33 token采集预算）、16新dev留出（8/方向、12显式数字源、完整生成）、2历史token见证，共42请求。真实greedy无参考prefix、仅decode观察，记录前32个已生成token状态L18/L22 h、实际MoE输出/紧凑ID/权重/加权专家向量，排除原160源组和native200规范化源。plan152cec1c86e84ff89eaac68d92ab8b1363508dd9acf1d782775877cb674888f9，input db31fbb28e483c26424e981bb2f3c23c8bbf33622d3c357bc35a9081ec6587f6，controller job_01M92RZ3HD00RXJ8QXJ8AZW5TT active，09:39:23Z 29/42、5871MiB。终态待取得。后继analyze-ngram-student-rollout.py commit4f04030ad76389684a00df314b41920f78d9dfbd，冻结旧sidecar、真实GGUF retained outputs、HF同hidden目标，分开M/D并仅fit两项正则标量，留出评价，不将局部HF参考当量化teacher。开发样本数字富集非总体；同一批完整留出译文供外部记忆验证。无新权重或mask，K48暂停。

## 37. 实际自生成状态局部恢复终态（EXP-062）

controller job_01M92RZ3HD00RXJ8QXJ8AZW5TT exit0，84/84原始文件SHA读回，2/2历史见证exact，result ae34947ee8c677dffc864c017225ab81047c7d69502e30855b63265d9a44fe09。1018真实decode位置（604 fit/414 holdout），16新holdout全stop。分析首次job_01M92SBBDC00H1072SHP4CCFT0解析方向字段错误exit1，按实际二进制方向码映射并绑定结果SHA，代码8fb45a3301069c6e1d63c0f5ef9cedf153ad406d，job_01M92SE43900231HTAJWBG73D4 exit0，不重跑GPU。局部result03075acb86b9935aaf7d737f6386471a2afa7f34d196af6dbe3886446e97e17b。真实GGUF retained outputs，原HF同hidden full参考。actual zero/prior joint/calibrated: L18 zh-my .521041/.415516/.414845、my-zh .405444/.332065/.331021；L22 zh-my .447890/.352396/.351857、my-zh .450685/.372038/.371778。HF/GGUF retained gap .100606–.107558。旧侧车局部恢复在真实学生状态仍成立，但fit-only两标量校准额外收益极小，不能推断真实生成质量。不要盲目扩大rank或继续调门控，转向层传播/交互诊断。

## 38. 冻结数字记忆的新Fusion来源验证（EXP-063）

16新真实完整生成、8/方向、12显式数字富集；隔离memory fit/native200规范化源及训练组。初次脚本缺result hash参数且需方向码映射，修复4bbcad43403bbe9b725ba0336b980b5ca9a6b954，job_01M92SEEJN00QS3F5JVSDHW3NM exit0，不重跑GPU、不拟合规则。result132d7ab9f4483a5da79261b2c0b3b7cfafc757f0a63ea4cb76b8da998411274c。正确源文修改3处：门牌2000→1200（房号仍错）、54→45、仓库17→27（金额与月份仍错）。chrF++49.961224→50.757254、34.219030→34.757657。无关source控制my-zh发生错误5日→12日，chrF33.281877；必须严格源文绑定和语义角色约束，不将单数字正确视为完整事实。累计原5+ALT1+新3=9处不同事实修改，非总体精度、非独立质量或部署。保留负对照。

## 39. 同observer层选择干预（EXP-064）

固定原侧车、门控、decode-only observer及16新留出源，比较仅L18、仅L22、联合，48新请求+2历史观察见证，共50。不因局部增益盲目增加参数；先查层贡献及交互。C++ cb3ba4a9aeb6c3e7e29e8a3733b28c081ca50550，binary58518d5cba1003666e0c5c79e37cbe5627432d979ec794fc1f50550ab31a1bc8，runner9809c2cb6f0892bbae0345dc91706eda84d6e73b，controller job_01M92SM8S8007JMFNFJ90K1HVR running；尚无终态。历史见证不一致则限制复用；无晋级或K48。

## 40. 单层Decode补偿真实终态（EXP-065）

controller job_01M92SM8S8007JMFNFJ90K1HVR exit0(9m1.170s)，50/50 raw SHA，2/2历史见证exact，result770cf3516e5126e98b17f0d1fdffb5bf58db3de44af60a0f3e7f7aa336b5119d。observe/L18/L22/both corpus zh-my49.961224/51.336288/50.004313/49.477857，my-zh34.219030/34.544506/34.766657/34.766657。中→缅L18-observe句均+1.141799 CI[.169423,2.554267]，L22-.101758、both-.323754，CI均跨0；缅→中L22/both +.714314 CI[0,1.765751]。全部无截断。联合可抵消单层，局部恢复不能代替任务级贡献。选择方向专属L18/L22后必须用固定新来源复现；非独立正式质量，不晋级。

## 41. 外部事实角色规则与学习记忆（EXP-066）

代码52777f392e4bb154ab277090d0cf389468d0d5e8，job_01M92TWMTK00XR816C043VGMGE exit0，result4bbb8e33a819195b6aadc7716a286925fcb1e2797d746c88b899be0205b87980。手工双语日期（完整相同组成、唯一、源日期有效）、同币种MMK整数、房间号角色，7机制fixtures。冻结数字锚点，复用251已有实际输出，role-only、anchor、combined及unrelated对照。role-only8 edits含重叠；combined在anchor后新增5处源文正确事实：native zh-my17759→1759，rollout zh-my房间993→1903、155→1506，my-zh金额31000→315000 MMK、月份2→12。累计14个不同事实修改，不是独立质量准确率。combined native37.162154/19.592398，ALT31.178135/14.561608，rollout51.171557/37.188390；unrelated rollout my-zh一条错日期两角色编辑，chrF33.470262。手工规则不是纯Ngram或内部神经恢复，历史暴露数据只用于诊断；日期缺失角色、歧义、币种不符不修改；不推断星期、单位换算、完整事件语义。保留反事实负证据。

## 42. 实际源文绑定消费入口（EXP-067）

代码0e33fd086350a56dfe58679ba906ec35bb44b839，job_01M92V29NA00F1VVSHH2Z536ZC exit0，result0694636b618c141cc8cd8d801abd03eac7be0cdd5fd68a1e5eddedbba1203a60。可信immutable plan/result及逐raw SHA、request id、source exact+SHA、raw tokens、方向、完整stop、解码文本一致性绑定。16历史rollout真实输出复用，anchor及combined16/16逐字等同既有结果；wrong_source16/16、wrong_tokens16/16、wrong_id16/16全部拒绝。保留原文、原始/修订输出和修改lineage。无新增事实编辑，不算重复质量实验。绑定正确≠语义正确，可信收据前提≠认证/生产部署。新方向复现终态后消费两模式结果。

## 43. 方向专属层固定复现（EXP-068）

中→缅仅L18、缅→中仅L22，冻结原sidecar及gates，另16个普通长度分层dev源（8/方向，无显式数字），排除原160+40源组、train/native200规范化源。每源新同observer基线+选定层，32实际请求。C++ b4e41a1b5e7a1a6997e82f17ebb2a99bfd95b325，binary e4ea4cd793b678ad5f700a854eae337b643b6ea2c0d47194b6779713648ad92b，runner26b6e43b117e73716fe9aeec4127f5d350e665a0，plan80a1804ccaa18959044a94a98914b89923663c45b04a98c661dba35359f61df7，input91588c3013666a34527cda9d8896bd4f6d9debe7eee044724c06f6dc08719ace。controller job_01M92TQYV200EJQJ4ZT1TAFFP5 active；前4次MT_PROCS_ACTIVE租约拒绝、第五次进入实际运行，至少12/32 raw；不绕过锁，终态待取得。新源复现用于判断选择后稳定性和外部非数字场景误改；不重新拟合或晋级。

## 44. 方向专属复现终态与分方向决策（EXP-069/070）

controller job_01M92TQYV200EJQJ4ZT1TAFFP5 exit0，32/32 raw SHA，result6ec845a23787d5c08cc4997f6eee71d82b2e30bb47158e3017079b68b9c4cc01。16普通新来源，zh-my observe/L18 chrF++44.540077/46.773979，句均+1.957132 CI[.111386,4.326355]；my-zh observe/L22 33.249888/30.452923，句均-3.691364 CI[-10.068630,.079904]。均无截断及route miss。六条改变译文的builder检查发现最大chrF下降主要是回信/追问表达差异，不等于语义事实严重退化；门把手/水龙头、手机/通话设置错误仍在。中→缅衣物压缩袋、客厅部分改善，专名/术语仍需验证。仅保留zh-my L18研究候选，暂停my-zh L22实际补偿。外部绑定consumer实际两臂32译文0修改，错源/错token/未知ID各32次拒绝，result74d9bcede7d9c4cb64a3077206d3045c3ecb9cfaf32ea1b59b353cbea2b9e281。普通非显式数字样本的非介入证据，不是总体语义精度。
下一轮只扩中→缅，native200中排除前两批16条已跑zh-my，从84条剩余中选32长度分层来源，64配对请求，冻结L18/gates/observer。runner29472f2bf521425eaac3644c015a8b991b3aa04e，controller job_01M92VBHTE00WBZYX979GY34HN 已提交。既有native开发面板非独立正式测试；K64 Fusion不变，K48暂停。

## 45. 两批方向专属候选累计及源文语义边界（EXP-071）

实际CPU reaggregation job_01M92VZ6VW00C8CNDSV91FAM5H exit0，代码5ed1b02b50024a68be9cadcae930c43c554ed997，result7317a4eda8090bc5bf98c5168b2e5a46d7e1c9c12b25cfc4a02058357bdf0483。EXP-065/069 82个raw文件SHA验证；32源ID与source SHA互斥，16/方向。zh-my observe/L18 corpus47.355142/49.146241，paired mean+1.549465，cohort-stratified CI[.389502,2.920750]，6改善/0退化/10不变；my-zh observe/L22 33.699506/32.456210，mean-1.488525 CI[-4.804299,.601546]，3改善/2退化/11不变。无截断。首批L18房间993→1993仍错（1903）、面积993.2→99.2仍错（94.2），地址错误仍在，冷链温度/周期表达部分改善。累计非独立确认，因为首批用于选层；不是新生成或正式质量。保留L18 zh-my，停止L22当前配置，事实约束单独评价。

## 46. 新数字留出与同原生输出外部消费（EXP-072）

冻结原anchor/role及可信绑定consumer SHA21d18ccc2d086e4a005c4282e7253e76a14d00375aef44e962537309cc29681b。wrapper ffd99bdf6df1fd88a29e042334c57480fdb6cb20 SHA58148b48d52e4f2c1f31e116e12e02d9902c32f45992636ead741b12ccf552f2，语法通过。原native32 paired plan缺source_sha字段，仅在pinned native200逐项ID/source/reference/prompt_ids/direction核对后派生，不改原始计划。CPU consumer job_01M92W2D8900P37Z1BH0AWK7J3已提交，等待原生GPU完整终态；对两种实际输出分别使用同冻结规则及错配负对照，不重复GPU。原生面板曾参与外部设计，不能计新独立来源。

另从冻结dev400排除原216组和train/native200规范化源后，全部21条显式数字来源（6/15，source-only筛选，无按实际错误挑选）。C++39f92b8e299387b0b6407368095df2baf8c88524，observe-only binary9d13fa856335d626b26080dae131828a5b2d277b4c21add0f15017ba7b03b612，runner027efa7cef7d5f3880060312dfec87cf4662d0ff SHA63514c63399f8d676ea06834486ac5e8d34a88b0bb23759a32aa856b63f4f894。plan83556fe9508f4b8fa52ca75b69f4d5954eb1756f35d2aab8dce577875c368672、input6130d02aab7801d1b241dd23deddb6c1437db8c90af13f026a3ba3a9be4f4f89已实际冻结。controller job_01M92VX19S00GDFFYASQ2SXDT5 active，有界等待当前native释放GPU，再按共享lease执行；完成后原consumer实际绑定消费。无新训练、内部补偿或规则调整，数字富集非总体质量。10:29:50Z native50/64，尚无新终态；不提前登记新增事实修复。原14处记录保持不变，K64 Fusion、质量门槛、K48暂停不变。

## 47. 原生跨域L18实际终态及内外共同消费（EXP-073）

job_01M92VBHTE00WBZYX979GY34HN exit0（17m3.830s），64/64 raw SHA；result4093063d59d7c2010dee61e12426fbadbbaea2b338218279ec7b9fb5a2169875。32 native zh-my，observe/L18 chrF++35.085664/35.325839，paired mean+.289540 CI[.016081,.631825]，13 token改变，无截断或route miss。跨域改善明显小于前两批；指标变化部分来自分词/措辞，id418数量级严重错误仍在，id193七次冠军错误仍在。外部CPU job_01M92W2D8900P37Z1BH0AWK7J3 exit0，64实际译文0修改，错源/token/ID各64拒绝，result e470259f26a82c3a5ec155289c4860fd497612789d0900b8a6faf67e8ec53856。同一面板内外贡献分离，不把64次输出当独立64源或零修改当准确率。仍不晋级。

## 48. 新21数字留出冻结外部记忆终态（EXP-074）

job_01M92VX19S00GDFFYASQ2SXDT5 exit0（12m32.729s），21/21 raw SHA，generation result0cd7d9d511f917acff2bfb6a8b6431baf2fa34465cf2278ad352bbb098881982，bound consumer result c33cadaf4af967a4ef755f8aeb1215f281c9293c65546af7f49cea064480147a。所有符合条件的剩余显式数字源6/15；冻结anchor/role。20完整消费、1 length原样回退。zh-my corpus46.548087→48.986927、my-zh29.411270→30.947505；4译文6个源文正确事实编辑，3 anchor及3 role：2622→2026、7→12月、2000→1000公斤、合同有效期2026→2027、2→11月、22→28日。合同编号、出口吨数和专名仍错。错源/token/ID各20拒绝，无观察到实际新增误改；累计20个不同正确编辑，不是总体准确率或完整翻译。数字富集开发源，非独立正式质量，不拟合或部署。

## 49. 数量级显式单位诊断与低样本边界（EXP-075）

代码2d02e2f1ac12558631df22a221c208125cb78345，job_01M92WNCEZ00DKJXJF4FZWAG69 exit0，result3132a84b49d1a4f35ec53452156352e383264bdfac2299f624735496bcf3ec60。Fraction归一显式数字倍率，5 fixtures，train2000明确源倍率4（zh-my1 match，my-zh2 match/1 mismatch），万→သန်း1组、သိန်း→万2组，训练支持过低。315历史输出记录含源重叠；native200 id418两方向均严重数量错误，zh-my重复两侧单位，my-zh显式单位数目不匹配；新native32两臂同例未恢复，不重复计数。仅诊断，无编辑。数学单位换算可确定性知识化，但角色/跨度及符号、复合表达尚不完整，不强制自动修复；不为稀疏覆盖扩大复杂预测。

## 50. 同joint gate的L18 M/D真实拆分（EXP-076）

在原native32中选全部13 token改变来源+3 hash选不变控制，16后验诊断源。固定原侧车、decode observer及joint gate（不是旧reroute专属gate），仅M保留专家混合、仅D被删专家预测，共32新请求加4 observe/joint历史见证=36。代码cc75cfc96d61f530531ab389f9af8b620d32bc82，binary9e6193ab9f78374b64e1eff5980ca6bfd90d1938f4222383ff196ab9844cdacd，runner435e88dcaea388a5f83357d6147c0551671913dd，plan0410b7bf3b1a019c4b2fd3b387dceb0d8d172f0db01bda483c3c35b5a9e957ed，input033551643e96560098e6ab639ef3e13859780b0d5f7752d30b0282c4b76acd89。controller job_01M92WK0ZF00NQFTHNH7A9YJ1M active，上一numeric任务终态后实测5/36，终态未取得。同gate拆分防止错误将gate差异归因D；非总体或独立质量、未晋级。Fusion和门槛不变，K48暂停。

## 51. L18 同gate M/D 实际终态（EXP-077）

job_01M92WK0ZF00NQFTHNH7A9YJ1M exit0，36/36 raw SHA、4/4历史见证逐token一致，result64c9f1eafb9fe8807a63a1cc26b0e71ce76849e5c8736eb24e28315159665934。16后验诊断源，observe/M+D/M/D corpus33.686094/34.159168/34.241747/33.676119，M-observe paired+.645736 CI[-.034706,1.490516]，D-observe+.102851 CI[-.191656,.359269]，joint-M-.066656 CI[-.695283,.386385]。M/D各7改变、joint13，无截断。选择更简单M-only作为新源确认候选，暂停扩大D；不以未显著差异证明D无用，不声称已经减包（当前仍加载完整sidecar），不晋级。

## 52. 常用数量及合同编号角色（EXP-078）

脚本bf7117a8bda9d5b397dc53486667ffddc35b9bcd，job_01M92XHDJ800PR71WBE440A387 exit0，result ee4cca8cb392b186dbf3a27efaf408eeab6869b6c5737bd4bfdb385ba59fe60d。272已暴露输出、7机制fixture，显式唯一同单位kg/tonne/m2/ft2用Decimal及目标数字script；合同明确角色、前两段和尾段长度一致。新规则在旧组合后新增海产品200→320吨、合同CT-2026-102→CT-2026-108、玉米200→120吨，均直接源文核实；numeric21 my-zh15语料chrF++30.947505→31.766867，其余0新改，错源0新改。累计20冻结组合+3本轮设计=23个不同正确事实，设计暴露不算独立确认；新规则不合入冻结consumer，角色范围/复合数词及量纲歧义仍需新来源验证。

## 53. M-only 固定新源确认（EXP-079）

编译首次被Gateway并发4/4拒绝；后继job_01M92XPWY600DYDJMQWKXTPZG4 exit0，代码07e6c88b2e6300a348e07f0f19c4a7627a3115de，binary2c8eaa6991c7c0fdc774f84835ab0a3d85632a00a21c3f22a52d9c3f5e7f661b。runner cd5c258e3d68785dbef053c1e71074929f193a79，controller job_01M92XXMG600NX7WYRYTYG6V4Z已提交。排除48已用native zh-my，余52选16长度分层来源，另2历史M/observe见证；36请求，固定原joint gate，不改权重。尚无新完整结果，非独立资格；先确认再裁剪sidecar，保留共享GPU租约。

## 54. Loop Transformer 渐进研发（EXP-080）

实际HYV3配置48层（1 dense+47 MoE）、d2048、8 routed+1 shared、32 Q/4 KV head dim128。实际hy-v3.cpp SHA7bab12001749fbff698abeefce202b40ebe5b204b7e6ffb828e63212b9fef4a2，job_01M92XJ3BN007Z58XEJYWZ6RKA读回。Attention残差后、RMSNorm/MoE+shared、残差及cvec，适合作为无KV子模块递归假设；L18不是已证实最优循环层。研究2502.05171、2511.07384、2605.23872、2605.07721仅支持研究方向，其他模型与任务不能外推。独立源生成器0e792086369eae38d9d393d9381d307f05cb8474，专项计划ebca203a220f0e206254cef3dd952db8f95f4a37。Loop-0固定off=x+F(x)、scale=x+1.25F(x)、loop=x1+.25F(x1)，x1=x+F(x)，重算RMSNorm/router/专家及共享FFN，cvec一次，gamma未拟合；先验证实际off token等价、图容量、内存与延迟，再小双向panel，不盲扫层或步数。不触碰Attention/KV，无新增参数但增加计算，非完整Loop Transformer。生成部署尝试被Gateway 4/4拒绝，未实际生成/编译/执行。Loop-1完整block需独立逻辑KV及RoPE验证，理论F16 GQA单额外层2048B/token；Loop-2有证据才小量递归蒸馏及matched训练对照，Loop-3动态halting、Loop-4替代物理层条件后继。原Fusion、门槛及K48暂停不变。

## 55. M-only连接恢复与真实Loop源生成（EXP-081）

首次M-only job_01M92XXMG600NX7WYRYTYG6V4Z exit255 SSH banner timeout；只读job_01M92Y38ES00MAT9EZZH1Y1MPM确认runner/plan不存在、unit inactive、GPU0 MiB后重提job_01M92Y3YT80032CK62V66B1GJS，实际plan及6/36 raw已生成，尚无终态。Loop独立源码生成job_01M92Y4Q7V00S20XADA3SAGNNR exit0，generator784c4b16f59a6573d5214dce1e7b7612a815aa96419a20f9efa6673b705c767c，source7bab12001749fbff698abeefce202b40ebe5b204b7e6ffb828e63212b9fef4a2，generated25ed6690418383f7e8b052ab27ee9075f6dab6cedaf52b1a3b789802a1576109。Python语法及真实源生成通过；C++ syntax尝试因compile_commands无独立hy-v3.cpp条目在编译前退出，未执行编译器。后续隔离实际目标构建，不改active runtime；不将生成当编译、推理或质量证据。

## 56. M-only固定新源负终态（EXP-082）

job_01M92Y3YT80032CK62V66B1GJS exit0（9m54.483s），36/36 raw SHA、4/4 token见证exact，result7ef647bf255db7ca3f81483575aa28368c7bea7d8cab457fb6b5e742fc14a0e5。16新native zh-my，observe/M-only chrF++39.800745/39.499591，paired mean-.366858 CI[-.852643,-.018072]；6 token改变，5句级下降、1微增，无length/route miss。M-only后验优势未复现，停止扩大当前配置/门控搜索。联合候选历史正证据仍保留但未晋级；当前二进制仍加载完整sidecar。非独立总体质量。

## 57. 实际隔离Unity构建（EXP-083）

真实CMake UNITY_BUILD ON、hy-v3.cpp位于unity_4_cxx.cxx（16模型），unity SHA f66de020ce74b174d47efd210faf55c3d347faa038d642c56e4447b9640fff0d。脚本ca4c3ed6c10177c2ebf78f0e9b2fe4b7b6b2a69f，job_01M92YPBV1006WGCT68NHV1KC5 exit0，CPUQuota100%/Nice10，5.153s。仅复制unity替换HyV3 include、实际flags重新编译该object，并用ninja -t commands只读链接清单重链独立lib。44原对象及4后端库SHA不变、原lib8871ebda57ce6089c71c381579e0062a1c49e9bb2cdf0fd6dfd0cc6616a95110不变。隔离lib6dfc190b266499c8c52528a472a2eb11b1b2e2503236b9b6409aa7e9bceda6bd，object b0a82516317962f10813a8821bae5460d6e7984dab1356d65a30b8dbee735886，result c391b0c4d3b6eb36216e204e44afe6bbaf78d147b1d13cf927f85a065ff91c0b。构建终态非数值或质量资格；原运行时未改。

## 58. 外部数量/合同角色覆盖与范围回退（EXP-084）

审计job_01M92YX2SE00KBREF9AEPKV976 exit0，result254ab3d219a7375252fa2639b46ddd964351228c9bd5673527b84fb073c4f8ce。2400冻结配对train2000/dev400明确唯一角色分别12（3/9）及7（3/4），合计19/.79%；配对target0修改，新规范化dev源候选仅1条。不是独立gold或准确率。旧规则100至200吨错误截为200，缅语120到200错误截为120。v2 f624ae49d29f0c3b1269a89a5b533ee16fde9d33，job_01M92Z2DYW004FXAFFCS8Y72SK exit0，10机制fixtures及272已暴露输出回放，result0d572ea13d2e36e3e6691651903626e05bc2688c7bef93a05e7fff36ae0e5345，保留三处既有正确编辑，numeric15 my-zh30.947505→31.766867，其他0新编辑。源/目标任一显式数值范围时数量回退，合同独立；整句保守可能过拒绝日期/编号连字符，接受覆盖代价。不合入冻结consumer；23不同事实观察（20冻结+3新设计）未增加，低支持不扩大。

## 59. Loop-0真实见证与非有限终态（EXP-085）

实际driver c63fbbfa778fd9bc71338ed4a1bd4429373cff93，binary4a614c429dd597083690bbc64a68409ed721b13a43fe552aae068adeba0b26f8，dladdr检查真实加载lib，no-hook原greedy、24 GPU layers、ctx2048、batch32、F16 KV、MTP/cache off，每步KV及全logits finite检查。固定计划20875e121bec003ec67885b58fcf7d9ac040dd75e14d8113a9efdfd25a35a266，16新dev源排除237原组，2历史witness优先。controller job_01M92Z0YR80064HG44XP3N8MP3 exit1（49.377s），原库off和isolated off均2/2逐token一致，scale完成2/2，loop首源nonfinite logits、0完整loop输出，panel未启动。witness result fea1cb89eb358f4800de9596624b3835e72a07f82bf896b0b96390d14bd9a960，loop log3dd51b2420737bcfe94d273058b392752e2fdd4cf8c64b003158963da3666718。graph nodes3334→3377，CUDA0 compute buffer82.50→174.75MiB（非总显存）；两off采样peak5863MiB。关闭路径等价不代表开启有效，停止panel、不调gamma掩盖数值问题，原库不改。

## 60. 有界首非有限值诊断（EXP-086）

同首历史见证，off GPU/loop GPU/loop CPU三臂，仅prefill及最多4生成token，沿L18 ffn_inp/norm/router/topk/weights/down/MoE/shared/FFN/residual与全部l_out记录nonfinite/RMS/maxabs，重复name按序号区分。首编译因n_seq_id字段笔误失败，修正44ed3137d81efdcb45819cc0f03ef26ecef70ea3后实际编译exit0，binary640e7bd9e2519ffe85bdfc4750fd0086cb32039ce35f337625f2b78adff9fc8c。runner5c79d82a117c7999edc577b6d97c01a2b97763e9，controller job_01M92ZAP1R00XQSG4QYYVZK3BX active，尚无终态。observer可能改变scheduler，必须保留no-hook失败，不能将hook正常当修复。单源backend差异用于定位非根因或质量证明。

## 61. Loop-0首非有限值实际终态（EXP-087）

job_01M92ZAP1R00XQSG4QYYVZK3BX exit0，6/6 trace/log SHA，result b4f5aedc3e0b53384ae5cafe58a9a40ac48b3080a228a6acf9b085dfe7a932b1。off-gpu finite pos52，loop GPU24/CPU0均first batch pos32，第二次ffn_moe_down-18 seq34共524288元素中2048非有限；首次FFN、第二次norm/router/topk/weights与shared FFN正常，L18 residual2048非有限，L19全65536非有限，logits全120832非有限。L18 partial offload本身为host侧，不能简单归因CUDA或排除共享CPU/量化/调度。具体slot诊断首次job_01M92ZR0Z200HZSP1FXY8QM0QH exit1无trace；实际根因及修复未取得。保留no-hook失败，控制P1定位预算，不扫层或gamma。

## 62. 研究优先级重排（EXP-088）

Owner要求先排序再推进，#30正文第6节及专项优先级c180a88e0f996c9ef3a4110e524e14658e2f0f7b已固化：P0实际K64双向缺口/恢复性蒸馏和全模型功能/微调机制；P1专家组合、循环权重复用、外部记忆有界并行；P2动态、进一步物理裁剪暂停。P0约70/P1约30为执行者建议非硬配额。Fusion距native研究门槛1.958551/1.702481，正式质量不变。允许受控研究退化，不能无限扩大局部机制或低覆盖规则。每波以任务瓶颈和可证伪假设驱动，复用有效历史证据。

## 63. P0真实K128/Fusion任务缺口（EXP-089）

job_01M930R8TS00B7PAX8HSYRN1P4 exit0，400实际输出，1200原始SHA、请求body与prompt exact，result1ef2522aeb3ed023abd08bcc702801cebfa5bfedfcec7660599f27f5ff3fb10a。zh-my teacher/Fusion40.069283/37.110449，句均差2.815360 CI[1.777275,3.886398]，teacher领先>5/差<=5/Fusion领先>5=32/61/7；my-zh22.135310/19.432519，3.339203 CI[1.500151,5.294282]，33/55/12。均0 length。12后验builder源文复核揭示术语/上下文关系与数量级是主要观察到的真实损失，光子/Partizan/住宿等分数差含措辞，my-zh21源参考疑似异常HOLD。详见执行分支r32-p0-task-gap-and-training.md 09cb93c757c5cb8ff1aff745d7f2b68cb67b960c。部分既有案例重复，82/418为双向共享语义，非独立质量或错误率；teacher Q4与Fusion MP精度差，不能纯归因剪枝。

## 64. 训练资产审计及下一批真实P0（EXP-090）

冻结train2000双向各1000、目标Token163512/22089（7.40倍），K128选目标91/1，Gemini605/790，术语实体风险98/120、数量标识217/112、逻辑397/401。标签重叠、非gold；句数不能代替方向梯度分母。既有CE/CE+KD native32.817904/31.629962、17.841233/17.677835（KD实际任务退化）；boundary加权CE vs CE +.03455/-.264379不稳定；两训练起点非Fusion，不能作普遍结论。复用10个历史K128 journals共4000实际输出，24训练split源按冻结risk/长度分层（每方向术语/数量/逻辑/control各3），排除237原组及规范化dev/native源，24组，72原始SHA和prompt核对；panel ed17889ee94aa1738fcbdd208aa460957ff4cc7ab11d9ffda7c8b344f6788441。Fusion-only26实际请求（含2见证）eval plan3e92e774afe531f2d44e4d056f4f734e060fceca7fa9ff4137964bc3ae1b4524，controller job_01M9311W8X003PNCF8G9QQ6YMG running。无新训练或独立资格；先源文三方比较再选择新matched训练，明确Fusion初始化桥（GGUF非NF4/optimizer checkpoint）。

## 65. P0风险分层真实任务诊断终态（EXP-091）

controller job_01M9311W8X003PNCF8G9QQ6YMG exit0，36.753s，24实际Fusion+2逐token一致见证，78新raw SHA，24与历史K128 request SHA一致。native result890f1c314049082cb87a72cd1e931cb95888f6006694f39301b262c06a9baf08；CPU paired job_01M931AQV500QB0QXXF5MYMBQX exit0，result b7e4db85cfb6976bc3d30667b8815754f40a0089b4d3658ec841af5853394e51。历史筛目标下K128/Fusion corpus zh-my51.688862/43.173033，my-zh40.569882/41.008263，两方向均0截断。源文复核：D8714、8分钟、420/1360元、1/4、10点、鹿、长毛狗、退换及前50顾客、罗望子、熨衣等真实词义/数量/时序/角色失败；无风险control亦存在严重错误。my-zh指标略领先不等同事实正确；K128也有地名音译/稻种细节问题。训练split诊断，非独立质量；不重复训练旧CE/KD；后继训练先做源文目标核定、真实Fusion初始化桥、方向归一化和有明确新假设的matched训练，不直接扩大数据步数。P0先行，P1有界，P2暂停。

## 66. I01 scoped pilot 源文目标裁决（EXP-093）

24实际训练源核定20/4 HOLD，8原K128实际目标、12历史筛选目标。zh-my9条1405目标Token（3/6），my-zh11条218Token（5/6）；8校准/16开发，44源组互斥，规范化源及三字gram近重复guard（非语义证明），不访问/使用正式保护集。首次真实native finish=eos与observer stop的schema断言失败，修正ec2281e29aa581dcc3acea41e241645de4868052，job_01M932JX9Q00QTWY38EN39XD7W exit0，result c3faa4110c19885f2151e802ef023cb48254c7e3a624794b3e66583c209eb363。train255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472，cal9a3657fd95049022a7ee2e199fea96acde423f3ff21e48fb061f2d7248cef75a，dev5faf17bf38f996faf2a3fd4572ed9ea6d8a056373f497cc338018b4749deaf1e。源文决定恢复教师或纠正教师，不以教师身份直接放行；仅有界pilot，非独立人工gold。

## 67. I02 actual Fusion training representation（EXP-094）

job_01M932DYYN00V7T9BVQ64HMEND exit0，61.081s，脚本35e431396e5e35445c569ead87c280e82940c637，result1ef4de312e9ee898b0d3282d386f1ca334a91415b4a3820d36fca9f9c4d76153。exact 336 F16部署目标实际GPU权重hash匹配；9024 routed NF4线性、9649读取项、10076160可训练参数。新B零LoRA/AdamW，两个原冻结行各forward/backward，.5/方向按目标Token CE归一，grad1.513427，99/20目标Token，NLL .429663/2.040699，672 adapter更新，冻结version/grad检查、checkpoint reload一致；peak allocated10568.375MiB、reserved12658MiB。checkpoint9114fc31d473b70ce45ed0f729f801233a629db123863c64aeab1e3f4792f378。此机械步使用原冻结目标，不是I01核定标签恢复训练；HF/NF4与实际MP forward仍不同，不声称端到端等价。

## 68. I02 direct delta overlay export（EXP-095）

job_01M932Q446009S8GFWZFGQZB92 exit0，84.973s，CPU peak11.6G；直接基于Fusion actual F16目标+2 B@A，保留全部未改字节，766元数据匹配、336更新、430 untouched、306527258数值元素改变，输出11294002976B，SHA95a75ce724656d7bf013d3bbd7a995743d15f8ba35d19e367fb2b3afb80ff72c，result19598bbe0d35fff6f7e804768b1bcc63987c77dff4f88ca127b57a4ee94d2ab2。零算术336数值等价、203字节等价；no-op真正保留字节，bit差原因未核定。8校准源Fusion和bridge-step1共20请求（含见证），plan745cc00108724ddd25035106fff56559b6164fb97aab48a21185575c76e8bd6f，controller job_01M932XPES00SK2CKCDVJ4KD75已提交等待I03租约。无native终态/质量。

## 69. I03 first-decision versus path actual probe（EXP-096）

I01核定的四实际训练源：10/11点、1/4/1/2、熨衣/通电、前50位顾客/首位50份礼物。正确完整目标作最小语义替换，统一source+common answer prefix，两canonical路径含EOS，五实际模型teacher/0/A/F/AF共40 off-hook traces；first/suffix/EOS分别logp，组件interaction。prepare job_01M932SF5800CWM80JVVZ8S26Y exit0，plan ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff。controller job_01M932TZHH00K3NQ0X6P3CTXTJ running，12:30:36Z 12/40 raw，GPU64%5801MiB。局部canonical路径不是实际全错误译文或语义总概率，Q4/MP confound，后验训练源非独立质量。待实际终态再形成I04新假设，R02暂停抢占P0。
