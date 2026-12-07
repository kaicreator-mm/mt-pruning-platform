# R34 — 从模型理解到领域小模型生成

Owner 2026-12-07 批准。唯一现行 #30 研究执行入口；R33-LA3 44节点与原始证据保持原样、停止其独立调度。机器DAG [JSON](r34-task-dag.json) c2a3a852401565c892335583366161b4bb05f2d2，17节点、23依赖边已实际验证无环、ID唯一、依赖完整。R33-LA3 predecessor blob 61ba2be504acf4fbc28bf88dfb9d82b97d3107b9。

## 原则与范围
- 从283条历史记录综合研究家族、实际结果和反证，而非统计283个独立实验。建立可重建索引、架构知识库、能力地图、技术机制与决策矩阵；复用既有SQLite与原始证据，不另建平台。
- 理解目标是预测改造影响和区分可替代功能，不求解释每个参数。A/B优先CPU复用，每个B节点至多一次有决策价值的缺口补证。不能用路由频率当因果、局部代理当翻译质量、技术运行当产品成功。
- 参数/记忆/计算统一建模：Loop研究独立参数复用（不仅增加循环），N-gram/Engram研究可替代的词汇/条件记忆（区别规则与推测解码），专家合并研究真实权重功能迁移。三者平等比较，非预定胜者。
- 建议第一阶段研究精力20%历史、35%整体理解、20% Loop、20% N-gram/Engram、5%其他，不是硬GPU配额。
- C01–C04均给出GO/NO_GO，D01最多选择两条独立路线，也允许0条；每条一个冻结配置、匹配控制和路线级停止条件。无证据停止，而非不断增设DAG。
- 原质量、语义、容量和资源合同保持：Fusion现任37.110449/19.432519、native200门槛39.069/21.135、#13独立资格、#27租约、每层<=64/no K80/K96、K128冻结、K48仅H01后。超范围结构仅概念比较，须Owner另行授权；禁止native200和历史held/dev/protected作为训练目标。现有有效证据/产物保留。
- 每波同步实验经验、方法和产物清理，CPU与V100低负载并行，GPU仅在真实机制准入后使用。负结果保留，不抢占或空转。

## Task DAG
| ID | 优先级 | 依赖 | 任务 | 初始状态 |
|---|---|---|---|---|
| A01 | P0 | — | 历史记录整合 | READY |
| A02 | P0 | A01 | 机制与结果综合 | CONDITIONAL |
| A03 | P0 | — | Hy-MT3 结构与运行时知识库 | READY |
| B01 | P0 | A02,A03 | 层级功能和残差流 | CONDITIONAL |
| B02 | P0 | A02,A03 | Attention/MoE/共享专家协作 | CONDITIONAL |
| B03 | P0 | A02,A03 | 专家功能、知识分布与互补 | CONDITIONAL |
| B04 | P0 | B01,B02,B03 | 双向翻译能力形成机制 | CONDITIONAL |
| B05 | P0 | B04 | 参数/记忆/计算可替代性 | CONDITIONAL |
| C01 | P1 | B05 | 专家合并与剪枝感知训练 | CONDITIONAL |
| C02 | P1 | B05 | 功能驱动Loop参数复用 | CONDITIONAL |
| C03 | P1 | B05 | N-gram/Engram知识迁移 | CONDITIONAL |
| C04 | P1 | B05 | 领域学生模型及其他结构方案 | CONDITIONAL |
| D01 | P0 | C01,C02,C03,C04 | 方案比较与实验筛选 | CONDITIONAL |
| D02 | P0 | D01 | 实际候选模型生成 | CONDITIONAL |
| D03 | P0 | D02 | 实际双向翻译与资源验证 | CONDITIONAL |
| H01 | P0 | D03 | 独立正式K64资格 | CONDITIONAL |
| H02 | P2 | H01 | 进一步压缩 | DEFERRED |

详细交付、准入、停止条件以JSON为准。A01与A03初始READY；A02依赖A01；B01/B02/B03并行，B04/B05整合。C路线设计并行，D01以四路线终态（含NO_GO）决策，D02/D03仅正向候选，H01正式独立资格和H02进一步压缩不提前。旧R33 K02及未准入后继不再调度，既有负结果不改。

## wave01 / EXP-284 实际进展

- A01 COMPLETE_SCOPED：283条历史收据全部连续、唯一、结构字段核验，索引[JSON](r34/evidence-index.json)，commit62edb17e6646aadb52f3436a86b2a2dd48f02fa9；索引算法3项fixture在当前CPU JS执行通过，Node CLI完整执行未验证，索引标签仅检索提示。
- A02 COMPLETE_SCOPED：[决策级机制综合](r34/a02-mechanism-synthesis.md)，969303de1e99a011936302af99c0eb20df8f2ad2，覆盖11个关键家族的代表性实际结果/负边界/未知，不宣称逐条独立因果审核283项。
- A03 COMPLETE_SCOPED：[真实模型结构及运行源](r34/a03-hy-mt3-architecture.md)，1b3d754428b05c21410e7c6bd44b9abee62243bb；真实header与tensor几何读取成功，K128 30,064,725,888/Fusion15,865,037,760存储元素，文件18,236,702,240/11,294,002,976 bytes；Fusion路由专家+router占payload76.23%，Attention/共享/dense已转F16；非同量化比较不可单归因为剪枝。模型全文权重hash沿用既有证据，本轮非新rehash、非推理。原生图/路由helper身份有记录；知识功能未知留给B阶段。
- B01/B02/B03 READY并行；B04/B05以及C/D/H条件依赖不变。机器DAG最新1d6883ff6919bf2cf8298c3dc3b3495593ca53e0。GPU最后读取0MiB/0%，无新任务调度；不为占用率重复实验。旧R33 blob及所有门槛实际核对不变。

## wave02 / EXP-285 实际进展

- B01 COMPLETE_SCOPED：重新聚合29,184层观测、12源组、4模型、prefill/decode及4层带，按源等权。16个层带/方向/阶段Fusion残差距K128均比base远但真实翻译更好；I21五有效见证，每例34未改权重MoE输出变化，末层距离改善5/5但KL和margin距离仅3/5。不等同跨层同输入函数可替代。
- B02 COMPLETE_SCOPED：实际旧2×2同请求组件对照，A=Attention/F=dense+shared，完整Fusion真实收益+.3233/+.9249 chrF++；交互-.0318/+.7740，两方向逐句交互CI跨0；my-zh单项KL更低但完整组合翻译更好。不能分离共享专家语义功能或将KL当质量。
- B03 COMPLETE_SCOPED：3008保留专家层键、160实际源组。双向路由质量差异train/dev的47层中位Pearson prefill .983091/decode .972827，top8绝对差重合中位7/8；train跨阶段中位Pearson仅.294982。描述性phase关联，非语言专家所有权。I40四zh-my源、32状态等源权重oracle，deleted/redistribution重要性随层变化；无my-zh因果泛化，无安全替代证据。
- [实际机器结果](r34/wave02-functional-evidence.json) eebab6be75d739fd8aa3e93d2fd043fe3a5370a7、[解释与边界](r34/wave02-functional-understanding.md) c97bad1ebe9994fb6d02ac7711f786f4a8f8ca0e。实际只读CPU job_01M97JAH1V00R4XK6GP3MNHRJ0 rc0；GPU11923MiB/52%在用，无新推理/训练/抢占。
- B04 READY（基于普通翻译任务与源文事实的能力机制crosswalk），B05后才进入四C路线。尚无跨层共享因果证据或N-gram语义替代证明，不新增GPU实验。最新JSON ea2fdc9ffcf0dc8b138f66e3a1059ce77baac5a2；原门槛不变。

## wave03 / EXP-286 实际进展

- B04 COMPLETE_SCOPED：实际读取6个历史任务cohort、101个唯一源ID（I52/I56同32源，I57重合1）。I33语义改变的3个request/commitment对Fusion译文完全相同、teacher均不同；I31数字改写12对中2对token及译文相同；E02实际旧源文事实裁决重新计数，PF恢复zh-my5/my-zh3，保留已通过命名事实3/7，其他历史面板仍严重collateral，非产品通过。词汇/表示/语义关系/事实组合/生成连续性/方向训练差异与已知功能证据建立crosswalk，不宣称专家语义归属或新金标。
- B05 COMPLETE_SCOPED：实际A03几何导出理论预算。单MoE物理块217,597,184–243,549,440B；共享4个物理块毛节省0.870–0.974GB（未实现），旧额外4逻辑循环无权重节省、32额外专家调用及16MiB KV@2048。FFN768->640不满足down量化行256对齐，不能声称可部署；768->512仅几何毛节省2.860GB，质量未知。非路由F16→Q8_0理论1.097GB，未经真实验证。记忆必须计入索引/权重/缓存并证明替代功能。四路线明确独立对照和NO_GO。
- [机器结果](r34/wave03-task-and-cost-evidence.json) 86c49f5e43adbea042d2b3a6ce1a196bf14a22d2；[任务机制及替代矩阵](r34/wave03-task-mechanism-substitution.md) a1a0adb5fcf085fe74baaeb2912b312494c14999。实际只读CPU job_01M97MMAP10040WF2B54EYRJ94 / corrected job_01M97MNHMD00ZXAJFRQNMT1Y2D rc0。V100初查0MiB/0%，无新推理、训练或候选。640对齐缺陷已修正代码和结果；原质量/容量门槛未改。
- C01–C04 READY（只进行有界方案设计及GO/NO_GO评估），D01条件等待，最多选两条或0；最新JSON 03f4c89465d6b5857e3d9798254b5b34ddf9ff08。Loop与N-gram仍重点研究但不预设晋级，禁止重跑旧负配置。

## wave04 / EXP-287 实际进展

- C01 COMPLETE_SCOPED NO_GO：真实神经元对齐/专家合并及剪枝前功能迁移区别于旧线性输出方案，但尚无可安全替换的donor/recipient组证据；不重跑I16/I42/D02。
- C02 COMPLETE_SCOPED NO_GO：保留48逻辑访问、物理层共享+每访问适配是不同于额外循环的方向，尚无跨层同输入等价可替代层对；不随意挑层或重复L02/L06/L12。C03 COMPLETE_SCOPED NO_GO：条件语义记忆有价值但缺足够覆盖和参数替代证据；外部事实模块保留为独立资产，不重跑N02/N06/侧车。
- C04 COMPLETE_SCOPED GO_DESIGN_ONLY：实际F16 K128原始source header读取、mask/形状检查及native量化小切片验证成功。16/16抽样专家原始F16→Q4字节精确重现Fusion，Q6误差均降低，平均7.1076%→1.7697%；六Attention Q8抽样相对权重误差0.5336–0.5693%。非翻译质量。提出等payload两臂：共同192 Attention F16→Q8_0，24同层Q4_K Down或Gate bank从原始F16提升Q6_K。各理论payload11,062,382,336B，节省226,492,416B，保留全部专家数量/已训练dense/shared/其余550张量；不从Q4反量化升位。D02须完整来源和全部目标Q4字节复验，D01先冻结鲜源双向和资源语义门槛。
- [实际切片结果](r34/wave04-c04-quant-source-screen.json) 2c0cd39f2e6fd8b8888ed31a74ffd022bf34a463，job_01M97QR4HV00AVKNYJAHP2XEZM rc0；[方案及退出决策](r34/wave04-mechanism-portfolio.md) 0f6bdee878b7e14fa7e25a65d119b27bc715a7a0。V100初查0MiB/0%，CPU小切片设计可行性，无新模型/推理/训练；未重hash全部源权重。
- D01 READY（最多C04一条或0，冻结两等字节臂和真实评估，未准入D02），最新JSON 60559aa9b5e15fe1d3de85632f29d107ddd7427f，原门槛不变。三个NO_GO是本波准入结论，非技术一般不可行。

## wave05 / EXP-288 实际进展

- D01 COMPLETE_SCOPED：固定C04一条路线、Down/Gate两种等字节精度分配臂，其他三路线本波NO_GO。冻结[准入合同](r34/d01-admission.json) a99c96956c64423cdbce9452fe9b19631db08644，SHA256 3605d138c2af25adbfbbda3dd70f292649338b6327f4d25cd531d94470df2670。原始F16的历史验证收据实际读取，expected SHA256 c0f31f9243f2be7c67971b3195606bbb5ed4fa9ceb035add2520480b67f38e5b，完整新rehash待D02。
- [双向评价panel](r34/d01-prospective-panel.json) 83977d31201f6d209e153454a3a66bf3dfec07c5，SHA256 0a9dc0d6681fb5e6f44264c010eb72c147a1b6e511097c5b0049230536824ab4。复用原LA2冻结未消费dev02，16源8/dir，旧4240源字面审计0重叠/max.625，实际tokenization job_01M97V0VEA00BDJAPM0RV44247通过16/16历史提示词精确roundtrip。构建者参考非独立金标、不用于拟合；原native200与#13不变。D03固定3臂共54请求（48独特arm/source+6repeat），双向非降/至少一向+1 chrF++、保留事实、无新增截断，<=16GiB、decode>=95%、prefill<=110%对照；最多一臂通过后准入native200。
- D02 已实际派发：构建器 a132fe64911814aa5430d3ccae9635c3d2933f9a / SHA256 efdd5cd254dc8d68b15b058e195d81dad1f4afb19dadbaf930c22d60d83505ec，部署与语法检查job_01M97V89D200R267ZPNZ47E4W2 rc0，CPU job_01M97V9108002DH41HXAEDTABA RUNNING（STEP_BEGIN / LOAD_OK 0.77），#27租约合同35分钟。完整原始权重和Fusion重hash，每臂24×64=1536目标expert slots完整Q4复现、Q6 native重建、550 untouched逐张量哈希、实际文件大小和SHA；保留partial失败收据，不改原模型。暂未观察终态/完整新源hash/实际候选文件，D03保持条件等待，不派发GPU。最新机器DAG314ae99de1dd6e4f864faa2f31c70278b94eea3d，所有原门槛不变。

## wave06 / EXP-289 实际进展

- D02 COMPLETE_SCOPED：job_01M97V9108002DH41HXAEDTABA rc0，原始F16及Fusion完整SHA重新核验成功；Down/Gate各实际11067510560B（较Fusion减226492416B），每臂1536/1536目标专家槽Q4字节完整重建及550/550未修改张量哈希；192共同Attention完全一致，臂间48个张量不同。Down SHA3629476320b00595d551b95226dd7dff132d8556b9a10c53ccb186fbfb75bfb4，Gate SHAe2fe80c3a07f9bbc6d94d833cd920d60ec99b2cd5377951f9ec8d635b31ad641。构建终态及读回[收据](r34/wave06-d02-terminal-d03-dispatch.md) 55b9c1673989f0a1c58df37fe4edbe2af8b71d69。
- D03 dev02真实V100 job_01M97VPDRT00M86GKBD0FRNCAV rc0，54请求、6精确重复、无截断。Fusion45.555854/31.234710、Down44.368727/34.303797、Gate46.277207/32.903693。Down中→缅-1.187127未过双向门槛，退出；Gate+.721353/+1.668983，decode114.956432 vs114.746905 tok/s，prefill.745756 vs.684641ms/token，峰值11089 vs11293MiB，数值资源门槛通过。全16源builder对照确认无新增严重回退；Gate恢复12/5数量但增加药瓶特指、月底对照少“月初”，有非严重细节偏差，非独立金标或正式资格。[实际结果](r34/wave06-dev02-actual.json) ed6a1c36ca2dcd541a94c9071d510da907cca560，[逐源复核](r34/wave06-dev02-screen.md) acff0bfa4fdc23f63bc8aabda61456cbaedddf62。
- D03 唯一Gate native200 READY，[冻结计划](r34/d03-gate-native200-plan.json) 1ab37e7ef208301523a17d025a4eb352d2cf68c2 SHA526c581b1f00b27c87e8ef7034a81715113abaf2c8ef45963853d44a80b2dbc4，202请求。旧Fusion同profile/原结果及journal hash核验，实际新请求匹配和门槛待验证。V100后续检查14821MiB/36%，无共享租约记录，不能抢占；未派发native200。原39.069/21.135、#13、容量门槛不改，H01/H02仍条件等待。最新JSON 6212735740fbcd95c746cd3875a3fa8ce5ce60fe。

## wave07 / EXP-290 实际进展

- GPU占用期间完成CPU只读Fusion native200历史原始证据复验：job_01M97WPRCF00H8PZGK7JVNJZQ5 rc0，200唯一源、202请求、606原始文件、2确定性重复，SHA/请求协议/原始输出和评分精确一致。双向37.11044949691679/19.43251940126127；未重跑推理或全权重rehash。脚本a1a50aa6b901606381928bfba9e9a83f680e87e6，[机器结果](r34/wave07-native200-baseline-replay.json)72198aa7e793f889351ae3aefd145c5fd36dcb81，[收据](r34/wave07-native200-replay.md)b0f7dc304d70de67205540849258fb3605fedf57。--paired分支待Gate终态，原门槛不变。
- V100当时11599MiB/5%，voxcpm计算进程在用，无抢占。原机器DAGfaccdff075686aaa79168cf7c8d6ec851d1de936。

## wave08 / EXP-291 Gate native200 actual execution

- V100恢复0MiB/0%，计划SHA、执行器SHA、租约脚本SHA全部校验；Gate-only冻结native200实际派发job_01M97ZC83F005B7Y2VB0T8B87Y，35分钟共享GPU租约于2026-12-07T10:04:24Z获得，四锁持有、预检0进程/0显存。实际完整Gate SHA e2fe80c3a07f9bbc6d94d833cd920d60ec99b2cd5377951f9ec8d635b31ad641与合同一致，运行库哈希一致（job_01M97ZGT500085NE660YFYPQ6J）。
- 实际进度已读取132/202请求，尚未观察终态；D03 NATIVE200_GATE_ACTUAL_GPU_RUNNING，H01/H02条件等待。机器DAG f125a1dbbd57353c702a8c521a5d2a8de78058aa。仅此固定臂，不重跑Fusion、不增加候选、不调整门槛；终态后执行既有paired raw replay。

### wave08 终态

Gate native200实际202请求完成，GPU job_01M97ZC83F005B7Y2VB0T8B87Y rc0；paired replay job_01M97ZJPW8000P48QVZMM1M9CM rc0，202/202原始请求SHA一致、1212原始文件验证、4重复一致。Gate 36.950412/19.129482 vs Fusion37.110449/19.432519，双向均未达39.069/21.135，新增1次截断，资源门槛通过但质量否决。CI均跨0，不能断言显著下降。小样本收益未复现，C04固定路线终止。D03 COMPLETE_SCOPED_NO_GO，H01 BLOCKED_NOT_ADMITTED，H02 DEFERRED；R34 TERMINAL_SCOPED_RESEARCH_NO_GO，Fusion保留，不晋级K48，不重开扫参。完整语义复核未实施，已有硬门槛失败足以否决。[实际结果](r34/wave08-gate-native200-actual.json)12ec6fd2c41633e5b9880cdc457cd1abef930bfe，[终态收据](r34/wave08-native200-terminal.md)c18d5a081bbef48b95e5a2f986c118a5debf16d1，机器DAG7ed654a36af110ac070b0ac08a9972e0d1c2552d。
