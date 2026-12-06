> **历史记录：R32 已由 Owner 批准的 [R33 Task DAG](r33-task-dag.md) 取代。** 既有证据及负结果保留；后续执行入口为 R33。R32 exact terminal: a6b1c6232dd161981d1f87a8f9b713fc778b3586。

# R32 后继实施 Task DAG（2026-12-05）

**状态：计划已建立；节点实施须按实际证据更新。** 本文件及[机器可读 DAG](r32-implementation-task-dag.json)（JSON commit 910413a5f1389735fd5597cd39c75d4f036a4394）为 #30 原 T01–T08 研究 DAG 的后继执行层，不重复原任务，不改变正式质量合同。承接 EXP-001–091、[研究优先级](r32-research-priority.md)、[P0实际能力缺口](r32-p0-task-gap-and-training.md)与[Loop方案](r32-loop-transformer-optimization.md)。

## 1. 依赖图

```mermaid
flowchart TD
 I00["I00 继承已完成证据"] --> I01["I01 数据与教师目标"]
 I00 --> I02["I02 训练初始化与量化桥"]
 I00 --> I03["I03 全模型功能定位"]
 I01 --> I04["I04 单一恢复假设及matched实现"]
 I02 --> I04
 I03 --> I04
 I04 --> I05["I05 实际训练、导出"]
 I05 --> I06["I06 真实双向质量与资源"]
 I06 -->|满足既有门槛| I07["I07 独立正式资格"]
 I03 -.新具体机制.-> R01["R01 专家组合"]
 I00 -.有界.-> R02["R02 Loop-0"]
 I01 -.新源支持.-> R03["R03 外部记忆"]
 I07 -.条件后继.-> R04["R04 P2 后续优化"]
```

I03 的首批可证伪恢复假设是 I04 的输入，不是整个模型知识地图完成的要求。P1 支线不作为 I07 的硬依赖。R04 中各机制须另具备自己的技术与质量前提，不强绑定。

## 2. 节点实施合同

| ID | 优先级 | 当前状态 | 依赖 | 实际交付 |
|---|---|---|---|---|
| I00 | P0 | COMPLETE_INHERITED | 无 | EXP-089/091原始配对结果、错误类别、历史负结果与冻结基线引用 |
| I01 | P0 | READY | I00 | 源级教师/学生/筛选目标裁决，冻结train/calibration/dev manifest及风险分层 |
| I02 | P0 | COMPLETE_SCOPED_BRIDGE | I00 | 可重建训练起点、权重/adapter/量化清单、真实forward/backward及导出对照收据 |
| I03 | P0 | COMPLETE_SCOPED_PATH | I00 | 源文错误→首个语义分歧→logit/隐藏/route→组件与ΔW因果候选表，最多1–2个可证伪恢复假设 |
| I04 | P0 | COMPLETE_SCOPED_PILOT | I01、I02、I03 | 冻结方案、训练代码、loss/梯度测试、配对训练计划、资源上限和可证伪停止条件 |
| I05 | P0 | COMPLETE_SCOPED_MATCHED_DEPLOYMENT | I04 | 两臂实际checkpoint、日志、梯度及参数更新、可重载部署GGUF、终态及manifest |
| I06 | P0 | COMPLETE_NEGATIVE_NO_PROMOTION | I05 | 两臂及Fusion原始实际输出、固定开发评测/新源诊断、逐句/语义/资源报告及候选选择 |
| I07 | P0 | BLOCKED_QUALITY_GATE | I06 | 精确候选指纹、原#13保护集/正式双向资格及部署收据 |
| R01 | P1 | CONDITIONAL | I03 | 单个可证伪专家贡献/组合或功能替代候选及实测边界 |
| R02 | P1 | READY_BOUNDED | I00 | 具体专家槽位/激活/量化或图复用定位、一次有依据修复的off/scale/loop实际结果，或停止收据 |
| R03 | P1 | CONDITIONAL | I01 | 冻结规则/学习记忆的真实新源验证及独立外部消费结果 |
| R04 | P2 | DEFERRED | I07 | 独立后继任务设计：K48/K32、动态专家/循环、推测解码或物理层替换 |

### I00 已有研究证据与实际能力缺口

- 资源：CPU_REUSE。
- 完成条件：继承400 native输出/1200 raw SHA、24训练源+2见证实际终态；无需重复。
- 停止条件：只补确实缺失或不兼容证据。

### I01 源文核定、教师目标与训练数据

- 资源：CPU。
- 完成条件：词义/术语、数量关系、时序/主体/否定等常见错误有源文支持；区分恢复原教师与纠正原教师；源组/近重复隔离，明确方向Token及目标分母；保护集/native200不得作标签。
- 停止条件：只核定足够支持一个新假设的样本；不确定目标HOLD，不重生成全部4000教师输出。

### I02 Fusion训练初始化与量化桥

- 资源：CPU_THEN_GPU_MINIMAL。
- 完成条件：复用s214/s250/base的真实ΔW合成，明确训练表示与部署F16修改张量/MP专家差异；检查受影响权重、干净optimizer、每步zero_grad、方向loss实际分母、V100显存、重新导出后与对应部署anchor的小真实等价/差异。
- 停止条件：不可把GGUF当optimizer checkpoint；不能复现Fusion时不得假称等价，先评估明确的替代训练anchor及真实对照；影响交付则保留Fusion并暂停训练。

### I03 全模型功能与微调机制的任务驱动定位

- 资源：CPU_THEN_GPU_MINIMAL。
- 完成条件：优先复用五模型轨迹、实际Attention/FFN消融和学生自生成证据；区分词法/分词、上下文Attention/KV、norm/residual、shared/routed FFN/router、head及传播误差；同prefix或同hidden反事实，必要时最小补采。
- 停止条件：首批只分析高价值常见机制；不要求全48层/全部专家逐一归因；其他全模型研究持续但不阻塞I04。

### I04 单一新恢复假设及matched训练实现

- 资源：CPU。
- 完成条件：选择一个有源证据的新变量；例如正确/错误语义路径对比（若证据支持），不重复旧KD或边界加权CE；同训练anchor、数据/目标、batch/顺序、预算、方向权重、优化器、导出和评估，仅研究变量不同；训练目标/局部指标与自由生成分别评价。
- 停止条件：无新假设或无可靠训练起点/目标则HOLD；不做盲目LR/rank/层数扫参。

### I05 实际微调、导出与匹配对照

- 资源：V100_SERIAL。
- 完成条件：先实测forward/backward、有效loss与梯度、实际显存、checkpoint reload和export；固定小预算匹配CE/control及新机制；同mask/tokenizer/运行协议，记录FP/NF4/MP差异；复用有效旧基线但不冒充matched对照。
- 停止条件：非有限/内存超限/梯度异常/导出不可核对立即停止；不以无效训练强行占GPU。

### I06 双向真实任务质量与资源评价

- 资源：V100_SERIAL_THEN_CPU。
- 完成条件：native200同协议双向分别报告、源文严重错误/完整性及新源对照；实测体积/PP/TG/RAM/VRAM；保持Fusion强基线；研究门槛39.069/21.135及#30原语义约束不降低。
- 停止条件：无真实任务收益则停该训练配置并记录机制认识；可证伪新假设另建有界迭代而非回边；不将开发集当独立资格。

### I07 K64晋级与独立正式验收

- 资源：EXISTING_INDEPENDENT_ACCEPTANCE。
- 完成条件：仅在双向研究门槛及原有严重语义/资源约束满足后进入既定独立正式资格；使用原合同，不另增审核层。
- 停止条件：未满足门槛或独立资格不通过保持Fusion，不晋级/不启动K48。
- 条件依赖：I06 candidate meets both existing development thresholds and semantic/resource conditions。

### R01 专家组合及功能替代

- 资源：CPU_THEN_GPU_MINIMAL。
- 完成条件：同hidden与真实学生状态，受控有限干预，新源确认；记录保留/删除专家与跨层互补证据。
- 停止条件：M-only负复现已终止当前配置，不继续旧gate/rank/D扩大；无具体新机制不启动。
- 条件依赖：I03 identifies a different concrete expert-function loss mechanism。

### R02 Loop-0数值正确性与固定循环可行性

- 资源：CPU_THEN_GPU_MINIMAL。
- 完成条件：复用隔离Unity库、off等价和首次非有限追踪；先最小32token槽位定位，修复须有明确机制；off等价且loop无非有限后才运行已冻结16源双向三臂，比较质量/成本。
- 停止条件：只允许有界定位及一次有依据修复；无新证据或失败则暂停；不扫gamma/层/次数，不自动完整block/动态loop/层裁剪。

### R03 外部条件记忆及确定性事实知识

- 资源：CPU_REPLAY_FIRST。
- 完成条件：保留20冻结+3设计的已有正确事实和范围回退；仅按常用角色和新源覆盖决定扩展，源绑定、错源/非介入对照、语义和开销；不混淆神经恢复。
- 停止条件：低覆盖19/2400的新增角色不扩建；无新源支持不启动，不覆盖原输出或提前发布。
- 条件依赖：common source-grounded external facts have sufficient new-source support。

### R04 后续压缩和效率优化

- 资源：NO_NEW_GPU_UNTIL_CONDITION。
- 完成条件：仅按各自质量/资源及机制前提另行准入；完整block recurrence还需KV/RoPE，动态循环需固定循环收益。
- 停止条件：当前不实施；不将不同优化强绑定或假设添加循环即节省参数。
- 条件依赖：K64 independent qualification passed; each submechanism has its own evidence and admission。

## 3. 执行与状态语义

- 立即可并行：I01（数据及源文核定）、I02（训练起点重建）、I03（首批任务驱动定位），以CPU分析和代码为主。R02只在不挤占P0时做最小故障定位。GPU实际任务遵循#27共享租约，串行有界运行；约70%/30%是研究调度建议，不是硬配额。
- READY/READY_BOUNDED表示依赖已满足、允许开始，不表示已运行。WAIT_DEPS表示等待有效交付；CONDITIONAL表示还需显式满足条件。DEFERRED不分配新增GPU。负结果或HOLD不能自动满足正向晋级条件。
- 实施中的证据记录最小字段：task ID、输入/模型/代码指纹、唯一新增问题、实际动作、终态、结果/失败边界、下一决定。以实际产物为中心，不新建审批矩阵或每节点独立审核Issue。
- 同一节点失败不在DAG内建立环；若存在新的可证伪假设，另记有界后继wave及其依赖，否则停止。研究负结果允许完成一个机制任务，但不能冒充交付质量达标。
- 保留Fusion incumbent及既有独立保护集，native200研究门槛中→缅39.069、缅→中21.135分别满足。不得使用native200作为训练目标或放宽语义约束。正式资格沿用#13。
- 经验与方法论在每一节点终态同步：原始收据、JSONL双分支、具有迁移价值的方法写入手册。不是额外串行审核节点。原始数据、教师输出、训练结果和负证据全部继承，避免重复计算。

## 4. 近期实际成果顺序

1. I01：优先利用已取得的24源实际三方译文，冻结源文确认的恢复/纠正目标；从2000训练数据按常见词义、数量关系、实体及逻辑角色抽取足量来源，不假设教师自动正确。
2. I02：明确Fusion ΔW重建路径和训练/部署精度桥，先小实际验证，不直接以GGUF作为训练断点。
3. I03：优先复用实际轨迹/矩阵消融，在常见真实语义错误处形成最少1个可验证假设，不按层号扫全部参数。
4. I04–I06：三个首批交付有效后实施一个matched训练对照和真实双向评价，依据结果决定是否晋级I07。
5. P1：只有新具体证据或剩余有界Loop验证才投入；不延伸低覆盖外部规则或已负复现的M-only配置。P2当前暂停。

本DAG由执行者根据用户要求和最新证据拆分。节点数量、单个新机制对照及建议资源比例是实施取舍，不改变用户既有研究和交付目标。

## 5. 实施波次一实际进展（EXP-093–096）

I01首批scoped交付：24已取得真实训练源核定，20入选（8 K128实际/12筛选目标）、4 HOLD，9/11双向行及1405/218目标Token；冻结8校准/16开发，44源组互斥，有限近重复guard。result c3faa4110c19885f2151e802ef023cb48254c7e3a624794b3e66583c209eb363。非独立人工gold，仅供有界pilot。

I02实际V100训练桥job_01M932DYYN00V7T9BVQ64HMEND exit0，336真实Fusion F16目标字节核对、9024 routed NF4、10076160 trainable，fresh LoRA/optimizer实际一步更新及checkpoint reload，672更新adapter，peak allocated10568.375MiB。result1ef4de312e9ee898b0d3282d386f1ca334a91415b4a3820d36fca9f9c4d76153。CPU增量导出exit0，336更新430不变，11294002976B，SHA95a75ce724656d7bf013d3bbd7a995743d15f8ba35d19e367fb2b3afb80ff72c，export result19598bbe0d35fff6f7e804768b1bcc63987c77dff4f88ca127b57a4ee94d2ab2。zero arithmetic336数值等价、203 byte equal，no-op须复制原bytes。训练NF4/HF与部署MP仍不同。校准8源20请求已提交job_01M932XPES00SK2CKCDVJ4KD75，plan745cc00108724ddd25035106fff56559b6164fb97aab48a21185575c76e8bd6f，等待I03 GPU释放，未终态。

I03冻结四语义对照（时间、分数、动作、数量角色），5模型40 canonical路径，区分首分歧、suffix/EOS，plan ef9f6fdcb0a70f179aedf094fb857d7c5ba42c56f661de026143280a3b5961ff，controller job_01M932TZHH00K3NQ0X6P3CTXTJ，12:34:15Z实测38/40路径文件，未终态。非因果全图/非独立质量。I04仍WAIT_DEPS；R02不抢占当前P0 GPU；Fusion incumbent/K48 pause不变。经验114条，两分支JSONL blob8d76dfb889193105857bd341377065f142d097c7。

## 6. 实施波次二（EXP-097–100，2026-12-05）

- I02 COMPLETE_SCOPED_BRIDGE：实际校准20请求终态，result SHA 77cb9f4f640c6b78e0cd676782a0631008af9afd198abefea0dcc5ad1d1c683c；Fusion→bridge chrF++ 中→缅38.021758→38.776354，缅→中30.011680不变；同11294002976B/11297MiB峰值。仅机械桥，不是质量晋级。
- I03 COMPLETE_SCOPED_PATH：40实际路径，result SHA fc2ba7b5b71a9848b09f0e3b2a294031fd63a77082cd5ae2e0aa4c6737e859f3。K128/Fusion累计正确减错误logp：时间23.450609/1.075830、分数8.686568/.269472、动作14.089381/-11.989551、角色7.050389/-4.361445。角色K128首分歧-8.434294、后缀+15.484683；不能只训练首token。4训练源后验对照，非完整语义概率或专家因果图。
- I04 COMPLETE_SCOPED_PILOT：冻结单一恢复假设 CE vs CE+canonical suffix对比。两臂同Fusion F16目标/NF4专家桥、初始LoRA/优化器、seed127、lr5e-5、11步，每步一行/方向归一化CE，短方向循环2行；前两步共4对，辅助权重0/.25，均值suffix logp包含EOS，softplus(wrong-correct)。串行分图梯度，重复forward不一致即停止；CPU梯度误差0，真实train SHA255a56d11b1bee44b7fc015d682db530cd6e292f14f11a801cf706194b737472、20行/4对验证，trainer语法通过。代码937b5bc、d77acc3、1783044。选择11步、.25及均值路径分数是有界实施取舍，不是已证最优；两臂单变量且同预算，不以训练路径胜负替代真实翻译。
- I05 RUNNING_MATCHED_PILOT：首轮job_01M933YK8A005A6MJ2JBEAT1N6因CPU版Torch退出1，无arm产物；复用I02 CUDA venv并加torch.version.cuda preflight，controller job_01M9340NDW00KYJB8PH2607PF1，12:49:18Z CE unit实际启动。两臂依次持#27租约，每臂45min，controller7000s；停止非有限、重复forward异常、导出不一致或无真实收益；未宣称有效训练步/终态。后续需确认两臂实际checkpoint、同协议F16 overlay导出、I06双向质量与资源。I07条件、Fusion incumbent及K48暂停不变。
- 经验EXP-097–100已同步两分支，JSONL共同blob 3d324b84db2e75d88f1848e85e87981307e3f3cc，100持续+18历史=118。保留CPU/CUDA环境误用负记录，实际运行与合成验证区别。

### 波次二后继 EXP-101（覆盖上段的I05运行状态）

v1 corrected controller exit1：真实无梯度/有梯度重复forward分数不一致，第一步optimizer更新前停止；保留plan/journal，无checkpoint。v2不放宽阈值，改为单次grad-enabled forward分别backward，缓存CE与正确路径梯度，以实际两个分数的sigmoid系数合成；含已有CE的CPU梯度等价误差1.4901161193847656e-08，真实20行/4对检查通过。两臂同计划、同修复，11步/arm不变，v2独立输出目录。代码1d70e658、22d56bf、125fb60；controller job_01M9349JDT00Q8162MZM7EWEME 已实际启动，未终态。经验119条（101持续+18历史），双分支JSONL共同blob1c0839e078567b51bd363b1af637d10fe854a68c。I06/I07未达条件，Fusion incumbent，K48暂停。

### 波次三 EXP-102–104

I05两臂实际训练终态：controller job_01M9349JDT00Q8162MZM7EWEME exit0，11/11步各臂、672 adapter tensors更新、各checkpoint reload；CE/contrast峰值allocated均11065.886MiB、reserved均13902MiB。result e900bfff75d719ce80291042e88c070dacf0ec6cd0dec608cc82b10abdf3065a / 7a8dfc59261ab13e843cf1ad83c25a7bc7497d0a92e352812d2a767750e6d38c。工程可行性成立，质量待证。I05导出controller job_01M934Q7BV00PCNEGT674CW15Q已启动，13:04:09Z CE CPU export开始；同Fusion锚点F16 overlay、配对plan/terminal检查、336映射/430未修改tensor校验。两臂实际导出后按共享GPU租约执行native200两新臂、dev16三臂。I06配对分析代码d40f569，历史Fusion 606 raw SHA实检，复算chrF++37.1104494969/19.4325194013，无length finish；新结果未终态。配对分析controller job_01M934VPMZ007ZJB3BKVXC3MNY受两panel终态约束。两分支共同经验JSONL blob f18cc2741348e668fb322047a68c592bebb6ff16，122条（104持续+18历史）。I07不变；K48暂停。

### 波次四 EXP-105–107：实际负质量终态及 I08 诊断后继

I05/I06 两 controller exit0，实际导出各11294002976B/336映射/430未修改张量；native200 404新增请求、dev16 54请求，paired结果127c7655359309cf8e870359ee687ff1c2d42717e68ca995133f90e9461ca828、1980 raw hashes。native Fusion/CE/contrast 中→缅37.110449/36.812182/36.893757，缅→中19.432519/19.315331/19.237243，两新臂同298新增真实循环截断。I06负终态，不晋级、保持Fusion、暂停K48；I07既有质量门槛不变。源级诊断与本地CPU归一化路径复算见 [实际终态报告](r32-i06-negative-terminal-i08-path-effect.md)。

| ID | 优先级 | 状态 | 依赖与范围 |
| --- | --- | --- | --- |
| I08 | P0 | COMPLETE_SCOPED_LOCAL_EFFECT_DIAGNOSIS | I06负终态→只诊断（不回边、不替代I07）。两个新部署臂各8条原冻结路径；复用teacher/Fusion；累计/均值/first/suffix/EOS与首步NF4桥接对照。 |

I08实际controller job_01M935V0ZK0048FHGEHKWP9J2J，plan a2ba8dd484dee2db676687b46dffc44b8dac5bc36bf69602b8f885fd42f990b0，观察1/16 capture，未终态。若局部目标改变但自由生成未改善，仍不晋级；若无明确新证据停止训练配置，不盲增规模。经验两分支共同blob1e3a729d510e7c430ae42b3096399b8ce885fd47，107 ongoing+18 historical=125。

### 波次四 I08 实际终态（EXP-108–109）

I08 controller exit0，16条真实路径，result8595cf6b73df1bc6f9b2d205e8c66289639aafb2e49f8677050bb3bb1681a47b。Fusion/CE/contrast均值margin time .012657/.017134/.011268、fraction .020176/.019869/.024385、action -.930134/-.275209/-.172769、role -.609142/-.160959/-.078474；对比损失3/4局部改善但无任务质量晋级，role累计与均值符号不同。CPU真实checkpoint几何job_01M9368B4G00EP6EVFEND84XT1 exit0，result689bbabd5bf605e6038c71026fa5b4a7d21e015bf6402e1c847cd41076d62d0c；两臂2BA更新cosine .970511，差分范数为CE的24.3252%，未证明因果。下一研究取舍：区分共同与差异更新、保护Fusion原能力，需独立有界假设，不自动扩量。I07保持BLOCKED_QUALITY_GATE，K48暂停。经验127条（109 ongoing+18 historical），双分支共同blob799ab87aa791912a6263f9bf05db14e6904ee71c。

### 波次五 I09：单一差分更新干预（EXP-110–111）

| ID | 优先级 | 状态 | 依赖与范围 |
| --- | --- | --- | --- |
| I09 | P0 | COMPLETE_NEGATIVE_NO_PROMOTION | I08实际终态；W0+(Δcontrast−ΔCE)，固定系数1，复用W0/W0+C/W0+C+D，新增唯一第四格，不训练。 |

前置真实证据：I06两臂负终态、I08局部3/4改善与更新cosine .970511。助手CPU合成矩阵验证：float32预舍入C+(T−C)=T误差9.536743e−7，差分低秩拼接等价，F16结果有限。导出代码0b3e248，固定父checkpoint/训练计划/锚点，重构原两部署模型672目标hash，校验336修改目标/430未修改tensor及非目标原字节。controller2f6d466、job_01M936V6M700VD3P8KESJ64NG3已启动，检查时未取得导出或推理终态。只新增native200 202请求、dev16 18请求和8原冻结路径，复用全部三个历史臂，不扫参数。四臂配对分析代码7cf31ef已提交；Gateway 4/4并发上限拒绝分析脚本部署（未启动），待空闲槽位再部署，不抢占其他项目。D只是两个训练更新的差异，非因果梯度分解；四臂交互为描述性，不能替代任务质量。I07仍阻塞，K48暂停。

**实际增量终态：** CPU导出13:40:17Z rc0，重构672父目标，336目标/430未改，262913113数值变化，11294002976B，model bcc7dcab76a1eb7f111deacc6dd127be50e5abc49647dadd0bf81407028e7788，receipt 2a28d1b043d5486236c8a42099eba6d0d3bc6be446fb1bb83c170ebec2a8b1e5。首次GPU租约rc75（其他任务），13:41:11Z再获准，native200执行中。分析脚本并发限制已解除，job_01M9370F1600RC96H6RHHNYRP6 exit0；gated controller job_01M937126K00EKMMJW3FA095QB已启动。所有质量结果待实际终态，I07/K48不变。经验129条（111持续+18历史），双分支共同blob0d1f42cab2a35ea016ebf0c6e24bea16266278cc。

### 波次六 I09终态、I10原有能力保护（EXP-112–115）

I09两controller exit0，220新请求/8路径、2640 raw SHA，paired结果4e281247d2b41102aab3a096177d430af0ab47b975c080a59b55fbd9f9ac51e3。Difference native200中→缅37.008124、缅→中19.217265，均低于Fusion及原门槛；同298新增length finish。动作/角色局部mean margin差分-only -.916074/-.579021，CE -.275209/-.160959；单独差分未保留主要恢复作用。I09负终态，不扫系数，不晋级。详见 [实际终态及I10报告](r32-i09-negative-i10-retention.md)。

| ID | 优先级 | 状态 | 依赖及范围 |
| --- | --- | --- | --- |
| I10 | P0 | RETENTION_MANIFEST_FROZEN_CPU_LOSS_PASS_GPU_PREFLIGHT_BLOCKED_SSH | I09负终态；真实Fusion输出源级筛选，同训练表示top32+tail分布保护，实际cache/反传预检，无optimizer更新。 |

I10实际16个TRAIN源、18请求终态，7 RETAIN/9 HOLD（3/4条，537/72 tokens），54 raw SHA复核，review3d370c05eaeedfaef525a9af55c4545c5cc0cec268d6eb7f39bf5684e2b0117d、manifest8cfedd02adc736e16faac191a7639b86a6e3871f4fd04e44a14458c899f325fd。助手CPU实际loss/gradient误差3.7253e−8/5.9605e−8，同分布loss0、极端值有限。bridge代码9da6635及源码部署/语法通过；launch job_01M939YYMS007HAF5GMDGAPNP2、status probe job_01M939ZJBE00JVRJ9BEWHP9652均exit255（SSH banner超时），未确认远端controller或计算启动，当前GPU状态未知。后继先核对连接及实际状态；不重复部署/不抢占。原Fusion保留，I07/K48不变。两分支共同经验blob017298d40cb0d58d0d3ef2823fa99fd4cfa356aa，共133（115持续+18历史）。

### I10 后继：EXP-118–119（覆盖旧预检待执行状态）

独立新模型实际replay终态已核验，7/7 Top32 rankwise match=1，KL/gradient norm=0；609 tokens、peak allocated10816.627MiB/reserved13358MiB、optimizer_steps0。result 3a9ffa53bdfeb6ec08b8e9c29206821f3ac04c827e533c8dc1906868b48c229c。冻结11步源级排程，20恢复+7保留源、每方向每步各1源，保留token537/72分别归一；schedule file ff106c1ba89c4f39636b0bd60b27c01c575b3ed234adedc2ab2d3fdf80ad579a。实施单一匹配假设：CE vs CE+1.0 coarse top32+tail KL，同Fusion/seed127/AdamW lr5e−5/11步/arm，控制臂亦执行零权重KL反传。单位权重是有界实施选择，不是最优结论。助手CPU合成梯度误差0/8.84756e−8。trainer 15efa3770d4b8f65e8777d20dcd772e92a94fd8b，部署语法通过；controller 39f78ce345de4bc5661157d622d8e25c7d44db93，job_01M93DGZS4008T79SHMHDJ62BJ 实际启动，训练终态及更新步未确认。两臂完成后导出并按原合同评测；Fusion incumbent、I07 blocked、K48暂停。双分支经验共同blob6e2325de443944daa2a18bb7a211ee11649faf20，119持续+18历史=137。

### I10 后继 EXP-120–121

CE 实际11/11步终态，672 adapter tensors更新、checkpoint reload、peak allocated11065.886MiB/reserved13996MiB，result db0e784d35e228b4848c307a7d94174ff1e8b10c86daa5775af456d5e2f4615a。retain第一步实机核验与CE首步NLL/KL/grad匹配，尚未终态。助手环境复算CE step2–11保留路径KL均值中→缅.00052599465/缅→中.00278509962，均10/10正；仅有限源的更新前轨迹，不是终态KL或翻译质量。导出/评价controller69f9bd3/job_01M93DZM6H00Q6A32CZNK1TAKS、配对分析0f840b9/job_01M93E1VZT00353YZK3DS5V4FM已实际启动并受终态产物约束。native baseline实核606 raw，复算37.110449/19.432519；两新臂440请求计划，复用历史两panel Fusion。尚无新导出或翻译终态。Fusion、I07及K48状态不变。双分支经验共同blob3923363855948623546018e11d028e6683561344，共139条。

### I10 后继 EXP-122–123

两臂实际训练controller exit0，均11步/672 adapter张量更新，peak allocated11065.886MiB/reserved13996MiB。retain result a4ba9b48708da11884c1c4c259c55b9ee624ace526b31732a820e0c2af7923e9。助手环境配对分析实际收据：step2–11 KL访问均值降低13.59%/11.86%，源等权降低15.85%/14.73%，改善源1/3与3/4；中→缅排除000335后均值改善消失，缅→中逐个排除仍改善。首步相同，非终态KL或任务质量。[实际配对结果](r32-i10-matched-trajectory-result.json)。两臂导出终态均11294002976B、336目标/430未改；CE模型a778e8f97a1d5d79fcf1aaad47d05953fd09e8e34509bca7198476bffe7a6028与I05 CE字节完全相同，retain fb08bed0c1512eb9b22d9f433e090093359cacd6f58bfa5c93a62fa23ccf5c66。此次重复CE评价已运行不打断；后继在实际导出后、推理提交前按model/panel/runtime/request精确指纹去重。native CE已104 journal rows，GPU11297MiB/96%，未确认质量终态。Fusion保留，I07/K48不变；经验141条，双分支共同blob374e63791b276a8f10c20ff3704653a5e04f4e63。

### EXP-124–126：I10 负终态与 R02 有界定位

I10 两controller实际exit0，440新请求/1980 raw SHA。native Fusion/CE/retain 中→缅37.110449/36.812182/36.667525，缅→中19.432519/19.315331/19.402286；dev16两方向40.124077/39.918957/40.386777和41.511501/42.004110/41.555623。retain-CE两方向CI跨0；源文抽查298重复截断及周一→周二、33年份2009→2099、703数量四至六→四至五。未达双门槛及严重语义，I10 COMPLETE_NEGATIVE_NO_PROMOTION，停止当前配置，不扫权重。结果ff834e3a2b36728fdfbc214e41b6fdf6df8389bb4ebe936fb03061c408764125。去重预检a18ed6a实际验证历史I05与I10 CE220/220请求及输出相同，1320raw，retain不同身份均拒绝；尚未接入自动调度。R02旧loaded library拒绝，经显式lease内环境修正后实际32token诊断，L18第二次FFN gate/up首发异常，flat254→token31/slot6/local expert24；trace c15489677bf39d850bfa7d1e4206efb6c42c02443c6f28522e21defa2824c347。只读Q4_K解量化24/15/62各三矩阵均有限，未证实权重损坏。R02 SLOT_LOCALIZED_HOLD_NO_JUSTIFIED_MODEL_FIX，未改模型、不跑16源或扩大。Fusion保留、I07 blocked、K48 paused。经验144条，共同blob b88cd5198bf35750cf94aa078c2f04f187356d9f。

### EXP-127–128：I11 → I12

I11 P0 使用I03四TRAIN共享prefix，新增8个hook轨迹，controller exit0，result62b2286021fbd89ca570fb2982b55f8dd1dd70dcde576b35a93ff362cffed40a，188个首分歧逐层/799个早期记录，8/8 on/off argmax一致。teacher自身role首token错误排除于正缺口；其余三源L43被删mass均值.330808，相对早期+.217634。原E122在time/fraction占.242938/.056086。单候选同实际student h CPU局部反事实，job_01M93GQEAT0081A6NR2ZJB4VVT exit0/result dad02f68f2ab9aeb7adfc83f1c3190d26eb47ae202b36c8efd40bdacf6de5395，129矩阵hash，双方重建误差1.01–1.14%；固定teacher route参考误差time .472061→.425688，fraction .253696→.221329，action控制+.000495，role控制-.007294；local_screen_pass true。I11 COMPLETE_SCOPED_LOCAL_SCREEN；I12 READY_BOUNDED_RUNTIME_PROBE（依赖I11），同预算单专家实际运行时反事实、off/observe等价、同prefix实际下游logit、新TRAIN源验证；未启动。两见证替换最弱专家不同（58/119），禁止直接全局物理淘汰；无新源或实际收益停止。非交付资格。DAG唯一性与无环检查通过。Fusion保留，I07 blocked，K48暂停；经验146条，共同blob842c17f13d312987e57859228e26d721995ce2f7。

### EXP-129：I12 实际单位置运行时干预终态

12次实际forward/24 raw，controller job_01M93H6W7C00RGDW5XKTV7Z9KE exit0，result82f8f2a4d916fd7ee73e689cb6ce03e72f08c7619fac5ff1887dfb838ab595c8；历史off KL=0四源，observer KL最大.000175703，4/4槽位一致，真实加权输出重建误差<=6.854e-8。实际observe→swap margin增量time+.111551、fraction+.048426、action控制-.030807、role控制+.031838，全部argmax不变。两目标正向但fraction未达冻结.05；witness gate true/margin gate false，I12 COMPLETE_SCOPED_RUNTIME_EFFECT_BELOW_GATE。保留局部因果证据，不修改门槛，不进行该配置新源/free-generation扩量。探针原8项均计算，另CPU计算E122，不能当作生产8-call优化。原模型未改。初次编译链接失败后采用已存在版本库显式链接成功，无系统改动。Fusion保留/I07 blocked/K48暂停，经验147条，共同blob ab0e5504588a870dce863d57b88f98a625c8e8e3。

### EXP-130–131：I13 跨层协同与 I14 新源复现

I13实际16次forward/32 raw，controller job_01M93J9EP900F8Z7W8WEZRNYG2 exit0，result e036a135fd827d7a7b3115b9e9f1b99a4024e2f9e36781de0908e2cb5dc7f147。L40原E114/L43原E122两目标同位置共激活。共同观察器四臂time A/B/AB +.235048/+.087763/+.355398，fraction +.096264/+.025335/+.159691；交互+.032587/+.038092，联合超过最佳单臂+.120350/+.063427；controls joint-.109930/+.061213，负交互-.073908/-.093953。历史off/B/上游一致性通过，argmax均不变。I13 COMPLETE_SCOPED_INTERACTION_PASS；保留I12原负门槛。I14 FROZEN_NEW_SOURCE_REPLICATION_RUNNING，四个新TRAIN ID 000575/001941/001233/001305（前两zh-my，后两my-zh）；source-only冻结plan249ccb7ff79ea3243fb60dcb993f1eec33e00e87d698e58f4c789f81d8a59104，controller job_01M93JHF4000WAR34PTMWN15HM已启动，24预期forward，无终态。目标teacher正确margin>0及共激活、同I13门槛；不按输出事后选择，失败停止组合。四源非独立gold，不宣称质量或8-call部署。Fusion保留，I07 blocked，K48暂停。DAG无环/唯一性通过，经验149条，双分支共同blob eedde3d783989b379110611e05093f65bb32c366。

### EXP-132：I14 新源实际负终态

controller exit0，24实际forward/40raw，result c4b92a9e94f3b4eea1126898f78b5bd5f7cb8bb473aec665d296d85ad6acd70c。两目标分别：time K128共激活/正确margin9.002672，联合-.137749、交互+.083323、低于最佳单臂-.072008；fraction K128两专家均未激活、margin5.350195，联合-.010727、交互-.005083；controls joint+.177132/-.020748，均过门槛。全部observer/upstream通过，witness true/replication false。I14 COMPLETE_NEGATIVE_NO_PROMOTION，停止当前组合，不扩大候选或free-generation、不修改原模型。保留I13局部证据，正交互不等于正收益，共激活不是恢复触发器。Fusion保留/I07 blocked/K48暂停。经验150条，双分支共同blob22e899ea54679335c69d9f5a7cdf9e7f471b2858。

### EXP-133：I15 同实际学生状态贡献分解

新增4 Fusion hook轨迹实际完成，复用12条，8 TRAIN源×L3/5/40/43=32状态；CPU job_01M93K2GH000A9NF3KQYGD5CQ4 exit0，result0cafa05fe25e4985a7826c5850e2ad5fe6466332fc24fddac48c81c25b7b14be，16 trace/971权重hash。T-A=D+(T-D-C)+(C-S)+(S-A)。teacher router重建32/32，双方最大输出重建误差.021117/.022392，observer KL max.005537；实际受限route set32/32一致，助手环境按原专家ID比对366/366实际使用矩阵raw SHA一致。route/representation项最大相对范数1.275e-7/5.069e-7。选择/复现组删除项精确oracle剩余误差比.528329/.545798，重分配项.869664/.834010；删除项更优16/16和14/16；同状态full route与teacher实际状态route重合6.5625/6.1875 of8。I15 COMPLETE_SCOPED_COMPONENT_DIAGNOSIS，定位局部缺失贡献+重分配，不宣称全模型或语义因果，不准入oracle作为部署候选。后继需fit/holdout源组隔离的功能替代证据，不继续扫固定专家。Fusion保留/I07 blocked/K48暂停。DAG无环检查通过，经验151条，共同blob8f9065b0c4b34c8ad9f179db4d19453b802263dc。

### EXP-134–135：I16 保留专家功能补偿负终态

CPU job_01M93KMF5100HVSSNYD3ZD0HK7 exit0，result b7475200021e685c5ac2cd2f0619ce016a0326e5df33961f71f8b3a645c7b776，复用16轨迹、84层状态/904权重hash，重建门槛通过。L3/L43关键决策位置任意有符号固定总权重仿射oracle剩余.959271/.962866；现有专家激活down-proj ridge fit剩余.098892/.101429，holdout .972782/1.007355，未过.85门槛。I16 COMPLETE_NEGATIVE_NO_PROMOTION，不导出或扩大。后验绝对归一化误差decision .689264→.671105/1.651427→1.650505；每层21 holdout有4个与fit真实prefix完全相同，decision无重复；排除重复后17状态源等权 .520780→.504726/.893202→.897154。L43近零baseline造成巨比例，实际扰动.002257–.032524，不能宣称整体爆炸。未来冻结prefix去重、绝对误差及保护状态，不事后改门槛。Fusion保留/I07 blocked/K48暂停。经验153条，共同blob31cc2002ba1e9aa457a8da0bc7385365bf0d8889，DAG无环检查通过。

### EXP-136–138：I17固定容量、I18三层功能筛选、I19物理候选及I20实际评价

I17 128 TRAIN源96/32、1151真实学生状态、54097/54097路由桥接、0精确prefix重复；固定3008槽位。留出中→缅incumbent/uniform/variable .798653/.924759/.927284，缅→中 .760032/.912753/.922870。非均匀相对均匀+.002525/+.010118未过双向.01；I17 COMPLETE_VARIABLE_PROXY_BELOW_GATE。均匀32/32源正收益，1127槽位变化，不能直接整体部署。I18按fit深度三段选L11/32/41，32留出源864层状态、1599权重hash、重建max.023817，六层方向局部功能门槛全过；result6be51907d92ee968879ee5b6c38bfaf46b0ebe531dc074b110e8adb56937780f。I18 COMPLETE_SCOPED_FUNCTIONAL_PASS。I19实际CPU export job_01M93MPCM600SZQ9R1ZQSPFEZ8 exit0，model45bebc988d1918a99aa78d8ae9b9be50b52411d48c942673d648717e7f1f685e，receipt3c6fd0473cb6f1e3c5105baf911a07dd36adc3a9d15fe8aa390d5c880f1e95ab，11294002976B、88槽位、15张量修改、751未改字节验证，I19 COMPLETE_PHYSICAL_CANDIDATE。I20真实评价controller job_01M93MV1R700G22AZN58DW4EHG已启动，18 dev+202 native请求，历史Fusion精确基线复用，未取得terminal。原I07双向质量/语义门槛及独立#13不变，Fusion保留/K48暂停。经验156条，两分支共同blob8ce0e046bf8942e0c37175ab6dfe7ba208e401d2；DAG无环检查通过。

### EXP-139–140：I20实际负终态与I21首分歧诊断

I20 controller job_01M93MV1R700G22AZN58DW4EHG exit0，220请求；paired job_01M93N7X550024DDMXD6Y3J6PX exit0，result b295b456a325ec3cec7674e1627fbc3f6d6f6f7ae297c92e32476bc0eae10cdb，1320 raw校验。native中→缅37.110449→36.720576，缅→中19.432519→19.102750；句级CI均跨0，两原门槛均未达。dev40.124077→41.303371/41.511501→39.891658。source复核: zh-my:370/:298新增重复截断640，:33 2009→9900；部分低chrF为同义改写，高chrF也不保证数字正确。I20 COMPLETE_NEGATIVE_NO_PROMOTION。I21固定六条实际生成见证，使用共同因果前缀、三模型off/on，要求原server两K64下一token及观察等价见证才解释48层距离；仅诊断，不用native训练或选mask。plan ce52eb3a1877229f75218c5fc67c693a79cfab357944712d9224b34c8b166440，job_01M93NDDAP00HVT2824W2CK16E已启动，预期36采集，尚无终态。Fusion保留/I07 blocked/K48暂停；经验158条，共同blob2e89383eef960928e8a24f73091e6a23fdb0a181，DAG无环检查通过。

### EXP-141–142：I21实际轨迹终态与I22输出头桥接资源等待

I21 controller exit0，36实际capture，result70eff2bb97bd1de367e676e5b0f46b488349568a5a1e10feddefeb69a49bd82f。两K64 off原server greedy见证12/12；5/6观察等价，:298 Fusion on argmax变更排除。助手环境全48层配对summary d3ed8f4412ab9a4ef160fb676146c8f653d539d6：有效5源L0–10完全一致，首次l_out变化L11四源/L12一源；每源34个未改权重MoE层输出变化。末层hidden距离5/5改善但实际teacher KL/pair margin仅3/5；年份及重复案例KL恶化，:370三个改层MoE均更接近teacher仍生成退化。I21 COMPLETE_SCOPED_TRAJECTORY_DIAGNOSIS，不据此认定因果，不用native训练/选mask。I22实际输出RMS norm/LM head CPU重建代码b8e27bf736f76e51c7b6d34dd18f2462474e7bd6已部署，冻结KL<=.01/margin误差<=.25/argmax一致；首次SSH超时，经核对无执行，后两次共享CPU租约rc75 MT_PROCS_ACTIVE holder mt-r30-zcode，I22 READY_RESOURCE_HOLD，未计算，不绕过租约、不再盲重试。Fusion保留/I07 blocked/K48暂停。经验160条，共同blob55c7896ac044eae974ec89b49ab71e8c636a89ee；DAG无环检查通过。

### EXP-143–144：I22共享资源阻塞核实及I23源级完整路径基线

I22最新租约rc75，实际进程清单确认其他Domain-Harness任务使用mt-pruning venv触发MT_PROCS_ACTIVE；不终止进程、不改规则，未执行。I23助手环境复用I03四完整路径及I14四首token实际结果，summary ba5770ae70a245175b8126f5b92b4b097191bbcf。I03 teacher首token正确偏好3/4、完整4/4，Fusion2/4两者；数量角色teacher首-8.434294、suffix+15.484683、总+7.050389，不能将首token视为完整语义标签。I14仅首token双方4/4，不推断完整路径。基于I01/I10已记录TRAIN源冻结16条新对比开发清单（双向各6恢复/2保护意图），manifest c7bfff3115a06ad1a4a24c49f8ddaf8ccbf52fb6，scorer c850eca8bb890ef2fb05ffccb9b74444ef598610。部署请求被安全检查拦截，无远端部署/运行确认；I23 MANIFEST_AND_SCORER_COMMITTED_NOT_EXECUTED，后续64预期实际采集，须先通过source/token/prefix核对和合法租约。历史TRAIN非独立测试，canonical路径评分不替代真实翻译。Fusion保留/I07 blocked/K48暂停。经验162条，共同blob07143eed1252817f2b7d79637fd6fbedfb12ed7a，DAG无环检查通过。

### EXP-145：I23本地评分测试与配对前缀证据补强

最新只读状态probe job_01M93Q42ZQ00VZ214DMMTB9TAW exit255 SSH banner timeout，资源状态未知，不重复提交。I23原score_file可分别接受相同prompt却不同实际logits的两份capture；已增加共同前缀每个prefill chunk endpoint logits SHA256字节一致硬门槛及方向/角色计数，scorer78c10640b2875872ee87d9ee649a5f8afa9c7771。助手环境复制评分函数15项合成检查通过（9评分、4损坏拒绝、2前缀哈希检查，解析概率容差1e-12），可复用test52cedafc391de5b20097e6f8c9d97d81f89ce865，receipt60657399ef98bd9ea54c5d7affc84c2e36e60d38；16源静态ID/声明hash/字面修改核对通过。不是完整仓库模块端到端测试、实际tokenizer或模型结果。I22保持历史资源等待，最新状态未知；I23仍未部署/执行，原安全检查阻塞保留。不绕过、不调整证据门槛。Fusion保留/I07 blocked/K48暂停。经验163条，双分支共同blob96eacab2c5129f37b367fab83733ab6c3ff08ba2，DAG无环检查通过。

### EXP-146：I22负载等待及I23完整评分模块合成集成

SSH已恢复，GPU实测0MiB/0%，disk66G free。I22单一合法dispatch job_01M93QGQYZ003GHBWP9GWX9VPA code SHA OK，STEP_BEGIN waiting_for_load；最新probe job_01M93QQZ2V00KP48HB92H16YKP exit0，load1=12.25，服务inactive，无结果；既有lease-step门槛<5.0，I22 LOAD_WAIT_DISPATCHED_NOT_EXECUTED，不重复提交。I23助手环境还原精确Git blob651225e5a5bae0f5754ef5d8c2610665a5dcf534、SHA97d5db94b748299f8a32252d1492c60244a14677613466e84c6dbd277b351963，完整analyze合成64capture/16对/32模型对，6项集成通过，解析概率容差1e-12，实际prefix logits和prompt不匹配均拒绝且不产生结果；test4deafbe16faaa9c99a83d1285ac9f0d762f6fdf2。仅合成analyze，不是实际prepare/tokenizer或GGUF；I23原部署阻塞保留。Fusion保留/I07 blocked/K48暂停。经验164条，共同blob2443887ccb10ab6c2033b6a5cf24e03255c4ae10，DAG无环检查通过。

### EXP-147–148：I22 实际输出头终态及 I23 事实级 V2

I22单一既有job_01M93QGQYZ003GHBWP9GWX9VPA负载4.71准入，exit0；result fb620359bfb3ea6c09a7654ac8d88390d3a20c13baf226ff04774161491dae8f。三模型head/norm原始hash相同，实际on logits重建argmax18/18，最大margin误差.014271、KL.0000544，I21有效5/5通过；原排除:298不恢复资格。原末层hidden接近5/5，RMS归一化后4/5，pair margin接近3/5。I22 COMPLETE_SCOPED_READOUT_BRIDGE_PASS，不将几何接近当作决策充分条件。I23历史真实自由翻译逐事实审计：V1原16对比目标4错误、11已保留、1不确定；原12恢复意图中7个事实已正确。V2保持16源/正确路径/hash不变，9对比调整至实际错误事实，恢复5/5、保护2/3、诊断1/0；manifest b7b02d3c18e4b9cf6767a6c817016a0e81e0dc79，scorer9328db9eb9fef5c38f0e754c8cfcce29a7f55304，score_file原字节一致，V2静态校验通过、未执行prepare/analyze及实际模型。旧部署安全阻塞保留，readback GPU10829MiB/83%、disk66G。I23 FACT_ALIGNED_V2_COMMITTED_NOT_EXECUTED。Fusion保留/I07 blocked/K48暂停；经验166条，共同blob e165ae560ff10c4c48f4874ef50a8aaf856fe043，DAG无环检查通过。

### EXP-149：I23 V2 实际历史教师事实资格

只读最新probe job_01M93SF7E2007EV8WN3QMYBR83 exit0，GPU0MiB/0%、load1=12.67（既有门槛<5）、disk66G free，未见I23实机产物。复用已固定实际P0 15条双模型生成及I10 1条Fusion保留记录，16源逐事实核验commit87d50cbdfa4de61f6ae38ae344f2e164415a0087。10恢复中教师支持7、部分1（针织泛化为羊毛针织）、非规范地名2；后3条不直接用教师作为正确目标。5保护事实教师同样保留3、非规范1、无输出1；1不确定诊断不作极性反转。教师局部事实正确不意味着全句正确或完整路径偏好；7条仅待真实路径核验，3条源目标必要，5保护，1诊断。V2原16源/正确路径及分组保持不变；无新推理、训练或部署，旧安全阻塞保留，本地精确tokenizer不可用。I23 FACT_ALIGNED_V2_COMMITTED_NOT_EXECUTED，后续先取得允许的实际部署与真实64采集，不扩大辅助工作。Fusion保留/I07 blocked/K48暂停；经验167条，共同blob50b2614aa03f0b4d5bca2a676662a4db90ebd50c，DAG无环检查通过。

### EXP-150：I23 V2 固定执行入口与主机负载定位

最新只读probe job_01M93SSS5K00JMAZ01DQT4JVGJ/job_01M93STMR500NEGBW9D8FC67EV exit0：GPU0MiB/0%，16逻辑CPU、load1=12.03、11个运行clang及make、可用RAM59GiB、CPU/IO PSI采样0、未见D状态，磁盘66G free。并行编译解释当前负载，不中断、不修改<5负载门槛。固定controller b1fdd743af08ef10ac5ac614645db994ae5e91e6，blob504194fc6eb735478a2e4865a2aa28cc0f7bab27，SHA f43e29c659a5fbf8a4a996288d6269b7ea626ac08ab44ee0d119c4881e4cbdbf，本地精确blob、bash -n及两个内嵌Python AST检查通过。仅供获准部署后执行，固定manifest/scorer/runtime/model/lease指纹，CPU prepare→teacher32/Fusion32串行GPU→CPU analyze，实际64 raw/16源门槛，不自动重试或清理；未部署、未运行，原部署安全拒绝保留。I23 FACT_ALIGNED_V2_COMMITTED_NOT_EXECUTED，Fusion保留/I07 blocked/K48暂停。经验168条，共同blob91725ff4d52d73a51462be4a7b5ba1b9b5826fb0，DAG无环检查通过。

### EXP-155：I23 部署阻塞核实、实际部署与64真实采集终态

部署阻塞核实：先前UNRESOLVED_TOOL_DEPLOYMENT_REFUSAL是上一会话派发前的工具层拒绝，网关无对应job，原始拒绝文本不可恢复。本地执行者直接SSH只读核实不存在服务器端权限拒绝：uid 1000 cc可登录、四把锁空闲无持有者、GPU 0MiB/0计算进程、无rNN/akg活动单元、mt_procs=0、磁盘156.6GB可用，钉死的capture/lease/plan/两模型/9个运行时库/tokenizer/I01与I10源文件SHA全部与仓库一致。解除依据是Owner派发的I23任务书（先核实资格，再部署钉死V2资产并真实采集）；未修改权限、负载门槛或租约规则；controller经SSH直接启动为普通进程（未经过先前会话的派发网关），四段资源占用仍全部经既有lease-step准入。部署取git对象库的blob字节而非工作区文件（Windows工位autocrlf为CRLF，SHA不同）：scorer blob8239a2f5/SHA4488e469、manifest blob3c0a7012/SHA91b7111a、controller SHA f43e29c6，tar --keep-old-files不覆盖。正式执行前用完全相同的prepare()对临时目录预演（随后删除）：真实tokenizer回读、I01/I10源与目标逐字段相等、16个决策前缀互异，32行，plan fd668dcb与正式prepare逐字节一致。

实际执行：controller 2026-12-05T20:32:43Z启动，四段均rc=0且tree_terminated——prepare CPU 21.9s、K128 Teacher GPU 168.1s、K64 Fusion GPU 203.5s、analyze CPU 4.8s，准入load1依次0.00/0.29/4.08/4.62（既有<5.0门槛），零租约拒绝。每模型32条路径=166个prefill块+1513个强制token共1679步，最长路径413 token，64个原始文件1,623,057,512字节；GPU峰值9181MiB/75%（1s采样），主机内存峰值2.17GiB，四段墙钟合计398s，磁盘可用156.64GB→154.93GB。result fc2f138049a689f6ba04af644579eec6a2ea91eefcb6f0047cb2b5b323a55cdb，plan fd668dcb，inputs 3191d75c。

共同前缀一致性：评分程序断言之外，另用纯标准库脚本从64个原始文件独立重算（不引用评分程序），32/32模型对的prefill各块末端logits字节摘要参考=对比，16/16来源的两模型前缀摘要互异；128项首决策/EOS对数概率重算与评分程序最大偏差3.06e-15，首决策rank全部一致。累计位置pos的记录预测下标pos的token，故首决策在最后一个prefill记录计分；读回脚本首版误取第一个解码记录，经rank对照发现并修正，评分程序索引无误。

结果（Δ=参考−对比路径对数概率，正表示偏好源文正确路径）：K128 Teacher完整路径16/16（中→缅8/8、缅→中8/8）、首决策16/16、后缀14/16，间隔+3.401至+32.641。K64 Fusion完整路径10/16（两方向各5/8）、首决策9/16、后缀7/16，3处首决策与完整路径符号相反（zh-my:000787、001546，my-zh:000202）。EOS差值绝对值最大1.97e-4，无区分度。

四类分层：①7个教师支持恢复候选：教师完整路径7/7偏好正确路径（最小+3.446），事实级教师资格通过实际完整路径核验；Fusion仅3/7（000787 +0.778、001546 +6.912、001643 +0.257），4/7偏好错误（000159 −1.840、001370 −13.807、000552 −2.063、000202 −1.623）。②3个需源文目标：教师强制路径3/3偏好规范名（000807 +9.168、000851 +12.480、000398 +3.401），但其历史自由生成未给出规范名，路线不变；Fusion 1/3偏好正确（000851 +0.563且均值−0.083），000807 −3.634、000398 −7.203。③5个已有能力保护：Fusion 5/5（最小+1.954）、教师5/5（最小+9.784）均偏好正确路径，留作回归保护集。④1个诊断：教师+17.990、Fusion +11.642均强烈偏好显式禁止路径，自由生成中的遗漏不是极性反转。

局部概率与实际翻译质量：10个恢复来源中Fusion历史自由生成全部出错，但强制完整路径仍偏好正确路径的有4个（000787首决策−3.231而后缀+4.010，001546首决策−0.497而后缀+7.409，001643 +0.257，000851 +0.563）；偏好错误路径的6个中，000159/001370/000552/000807的错误首token在决策位排第1，与自由生成错误一致，000398（首决策−2.891，参考/对比首token分列第11/第2）与000202（首决策+0.463，参考首token排第1但后缀−2.086）的错误首token均未在决策位排第1；000202在canonical决策位会选对，实际错误只能来自不同的自由生成上下文。canonical路径偏好只是局部概率诊断，不能替代真实翻译评价。

下一轮恢复性训练的证据与边界（仅证据，未启动训练）：7个教师支持候选均具备事实级完整路径支持；其中Fusion强制完整路径偏好错误的000159/001370/000552/000202（教师−Fusion完整路径差+13.926/+17.253/+34.704/+17.754）及需源目标的000807/000398，是教师或源目标蒸馏有证据支持的候选，尚未经训练验证；000787/001546/001643/000851强制路径已偏好正确，仅提高canonical路径概率不足以修复自由生成，需要学生前缀/自由生成上下文目标。5个保护来源作为回归保护集。EOS不提供训练信号，首决策标签不可单独作语义标签。边界：16条历史TRAIN开发来源、canonical强制路径、序列概率含长度与措辞偏差、历史自由输出非独立gold、未使用native200/dev；不构成质量声明、训练准入、mask选择或候选晋级。I23 COMPLETE_SCOPED_FACT_ALIGNED_DECISION_PATH_BASELINE_V2；Fusion保留/I07 blocked/K48暂停，双向门槛不变。本次无可回收构建产物（原始轨迹、plan、哈希清单与日志均为证据，预演临时目录已删除），其余大文件自EXP-154起未变、未删除。经验169条（151持续+18历史），双分支共同blob b00910f94a2e4adc6e042521918dd3fb2805c5c6，DAG无环检查通过。
