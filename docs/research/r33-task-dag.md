# R33 Task DAG — Owner approved / active

本文件与 [机器可读 DAG](r33-task-dag.json) 共同作为 #30 唯一当前实施入口。R32 保留为历史证据，不再无依据追加 I66 等局部实验。R33 在现有 monorepo 和现有研究分支内实施，无新平台或额外独立审核层。

## 目标和硬边界

在V100可部署的K64容量范围内，通过专家功能/结构、选择性恢复和条件记忆减少剪枝损失，产出真实质量更好的中缅双向模型；有效再压缩，不以局部诊断或审核次数为目标。

- 冻结原 K128，现任 Fusion（37.110449/19.432519），Primary-Fusion 仅研究锚点；不宣称新模型发布。
- native200 研究双向门槛 39.069/21.135；严重语义及保留无实质退化；保护集/正式独立 #13 不变。native200 不参与训练。英语仅低成本诊断。
- 48层（首层dense、47 MoE），top8 为对照；每层至多64路由专家。非均匀等预算对照平均值必须小于64（平均64且上限64只能全部64）；超过64需单独Owner批准。K80/K96不新建、不调参；K48仅在K64正式达标后启动，K32同理。
- 先减少剪枝造成的能力损失，再根据真实结果做针对性恢复；专家地图按增量证据构建，不要求完整覆盖才生成模型。
- N-gram统计/外部条件记忆/Engram式内部记忆/推测解码是四类不同机制，分别验证；外部词典不等于Engram，推测解码不承担质量恢复，内部记忆不自动替代专家。Loop首先解决R02数值故障；计算深度增加不自动节省参数或加速。

## 实施 DAG

```mermaid
flowchart TD
 A01 --> B01
 B01 --> B02
 B01 --> B03
 B02 --> C01
 B03 --> C01
 B02 --> C02
 B03 --> C02
 A01 --> D01
 A01 --> E01
 E01 --> E02
 D01 --> D02
 B02 --> D02
 D01 --> D03
 E01 --> D03
 E02 -.按需.-> D03
 A01 --> N01
 N01 --> N02
 E01 --> N02
 N02 --> N03
 N02 --> N04
 N03 --> N04
 N04 --> N05
 A01 --> N06
 A01 --> C03
 A01 --> L01
 L01 --> L02
 L02 --> L05
 L01 --> L05
 L05 --> L06
 L06 --> L07
 L01 --> L07
 L07 --> L08
 D01 --> L08
 E01 --> L08
 L08 --> L09
 H01 --> L09
 L02 -.任一固定循环正向.-> L03
 L02 -.任一固定循环正向.-> L04
 L07 -.任一固定循环正向.-> L03
 L07 -.任一固定循环正向.-> L04
 L08 -.任一固定循环正向.-> L03
 L08 -.任一固定循环正向.-> L04
 L09 -.任一固定循环正向.-> L03
 L09 -.任一固定循环正向.-> L04
 C01 -.候选.-> F01
 C02 -.候选.-> F01
 D02 -.候选.-> F01
 D03 -.候选.-> F01
 N03 -.候选.-> F01
 N04 -.候选.-> F01
 N05 -.K64候选.-> F01
 L02 -.历史候选.-> F01
 L07 -.正向候选.-> F01
 L08 -.正向候选.-> F01
 X01 -.候选.-> F01
 F01 --> G01
 F01 --> G02
 G01 --> H01
 G02 --> H01
 H01 --> H02
 H01 --> L03
 H01 --> L04
```

F01 是按候选来源独立触发，不是全部分支汇合后的必经大节点。X01 至少两个已证明独立有效的机制才组合，不设置循环依赖。C03/N06 可独立做运行效率对照，不阻塞K64质量晋级。H01/G01/G02同一候选身份。若候选失败保留现任，下一批只能在新的可证伪机制下单独登记。L03/L04必须H01及L02/L07/L08/L09任一实际固定循环正向；若涉及K48的N05进入H02后继，不回连F01形成循环。

## 原始任务清单（28节点；历史初始状态，现行状态以JSON为准）

| ID | 优先级 | 依赖 | 任务 | 资源 | 初始状态 |
|---|---|---|---|---|---|
| A01 | P0 | — | 历史证据与模型能力缺口整合 | CPU_LOCAL | READY |
| B01 | P0 | A01 | 专家路由与贡献数据库 | CPU_LOCAL | PENDING |
| B02 | P0 | B01 | 专家功能与方向性 | CPU_LOCAL_THEN_BOUNDED_GPU | PENDING |
| B03 | P0 | B01 | 跨层互补、替代与贡献组合 | CPU_LOCAL_THEN_BOUNDED_GPU | PENDING |
| C01 | P0 | B02, B03 | 均匀专家组合优化 | CPU_LOCAL | PENDING |
| C02 | P0 | B02, B03 | 非均匀专家容量分配 | CPU_LOCAL_THEN_BOUNDED_GPU | PENDING |
| C03 | P1 | A01 | 动态专家激活 | CPU_LOCAL_THEN_BOUNDED_GPU | PENDING |
| D01 | P0 | A01 | 选择性微调组件与训练信号 | CPU_LOCAL | PENDING |
| D02 | P0 | D01, B02 | 关键路由专家选择性微调 | CPU_LOCAL_THEN_GPU | PENDING |
| E01 | P0 | A01 | 现有蒸馏数据质量与覆盖 | CPU_LOCAL | PENDING |
| E02 | P0 | E01 | 能力缺口驱动的增量训练数据 | CPU_LOCAL | PENDING |
| D03 | P0 | D01, E01 | 恢复性蒸馏与训练策略 | CPU_LOCAL_THEN_GPU | PENDING |
| N01 | P0 | A01 | 双语N-gram知识与专家关联 | CPU_LOCAL | PENDING |
| N02 | P0 | N01, E01 | 知识覆盖与冲突分析 | CPU_LOCAL | PENDING |
| N03 | P0 | N02 | 外部条件记忆实际翻译验证 | CPU_LOCAL_THEN_BOUNDED_GPU | PENDING |
| N04 | P1 | N02, N03 | 轻量内部Engram式模块 | CPU_LOCAL_THEN_GPU | PENDING |
| N05 | P1 | N04 | Engram与专家容量替代验证 | CPU_LOCAL_THEN_GPU | PENDING |
| N06 | P1 | A01 | N-gram推测解码 | CPU_LOCAL_THEN_BOUNDED_GPU | PENDING |
| L01 | P1 | A01 | Loop数值正确性 | CPU_LOCAL_THEN_BOUNDED_GPU | PENDING |
| L02 | P1 | L01 | 固定循环能力补偿 | GPU_SHARED_LEASE | PENDING |
| L03 | P2 | H01 + ANY固定循环正向 | 循环替代独立层参数 | CPU_LOCAL_THEN_GPU | DEFERRED |
| L04 | P2 | H01 + ANY固定循环正向 | 动态循环深度 | CPU_LOCAL_THEN_GPU | DEFERRED |
| F01 | P0 | A01 | 候选物理模型构建（按独立候选批次） | CPU_LOCAL_THEN_GPU | PENDING |
| G01 | P0 | F01 | 真实双向翻译质量验证 | GPU_SHARED_LEASE | PENDING |
| G02 | P0 | F01 | 资源和推理性能验证 | GPU_SHARED_LEASE | PENDING |
| X01 | P1 | A01 | 已验证机制组合 | CPU_LOCAL_THEN_GPU | PENDING |
| H01 | P0 | G01, G02 | K64最终晋级与交付 | EXISTING_INDEPENDENT_ACCEPTANCE | BLOCKED_QUALITY_GATE |
| H02 | P2 | H01 | 进一步压缩K48 | CPU_LOCAL_THEN_GPU | DEFERRED |

## 每项任务实施和停止条件

### A01 历史证据与模型能力缺口整合
- 交付：R20–R32证据索引、模型指纹/掩码/训练/实际配对结果、方向及常见失败类别；复用EXP-001–233
- 验收：逐项区分真实质量、局部代理、负结果、未验证；不重新运行已有结果；给出可操作的优先假设
- 停止：没有新证据不重跑历史；缺失明确标注

### B01 专家路由与贡献数据库
- 交付：增量SQLite索引及原始文件引用；按模型/层/原始专家ID/方向/prefill或decode/源/位置记录权重、贡献及证据等级
- 验收：索引与真实轨迹及原始ID一致；复用R27/R32；查询可回溯且未知值不填猜测
- 停止：不全量重新采集或建设新平台

### B02 专家功能与方向性
- 交付：以常见数字、实体、术语、语气、关系等真实任务为索引的功能证据图；优先前15层、缅→中及实际弱项
- 验收：区分频率、贡献、同状态干预、实际翻译；多源复现、双向及保留控制；局部相关不当因果
- 停止：只补足能改变候选选择的证据，不要求完整6144专家标签

### B03 跨层互补、替代与贡献组合
- 交付：可复用的互补/冗余关系与同状态输出重建，候选组合证据
- 验收：基于真实状态、方向、新源和反事实；与I12–I20/I39–I48历史负结果去重
- 停止：无新机制不重复固定专家对或小token扫描

### C01 均匀专家组合优化
- 交付：在每层64内生成至多2个新增候选掩码；优先Primary-Fusion优势与Fusion保留能力结合
- 验收：使用任务贡献与互补证据而非单一频率；同预算、同量化、同解码；相对既有mask有明确独立假设
- 停止：只换少量局部槽位的旧I20路线、旧Primary全转移不直接复跑

### C02 非均匀专家容量分配
- 交付：等总实际路由权重字节预算的均匀/非均匀对照，真实可部署ragged候选及单层上限检查
- 验收：遵守每层≤64；只有平均K<64才可在此上限内非均匀；I17路由覆盖负结果不重跑；功能/真实任务收益与runtime支持均成立
- 停止：平均64且某层>64需Owner明确批准；无收益或不支持停止，不把mask当物理压缩

### C03 动态专家激活
- 交付：在同一物理模型上记录实际top-k/dispatch、吞吐与质量；复用既有动态实验
- 验收：真实稀疏dispatch、配对翻译与实测速率/显存；不以mask冒充速度
- 停止：先证明K64不劣及真实速度收益；不扫旧阈值
- 条件：不同于已失败阈值且有可执行的稀疏机制

### D01 选择性微调组件与训练信号
- 交付：复用I59/I64/I65真实更新与局部贡献，按能力缺口选择最小目标组件和训练信号，明确对照
- 验收：证据支持具体组件和机制；方向独立、保护能力；不据前15层相关性直接定因
- 停止：无具体机制不启动泛CE或相同训练配置

### D02 关键路由专家选择性微调
- 交付：少数保留专家低秩/局部输出或logits蒸馏可部署候选；实际forward/backward/冻结身份/导出
- 验收：匹配未训练、既有Attention/shared方案与新干预；V100显存可行、实际物理输出及局部收益
- 停止：与已失败I16补偿区分；无实际质量收益停止
- 条件：需B02/D01指向具体可调路由专家且部署可行

### E01 现有蒸馏数据质量与覆盖
- 交付：复用已有4000匹配教师输出、2000训练源及R31数据；方向/概念/领域/教师错误/泄漏分层
- 验收：源文核定、教师优劣证据；数据角色和源组固定；native200与#13绝不作训练目标
- 停止：不重新生成已有有效数据，不因数量假设有效

### E02 能力缺口驱动的增量训练数据
- 交付：只补常用且覆盖不足的能力类别，双向与保护回放，源组隔离
- 验收：相对E01可解释的覆盖增量，目标语义核定与训练预算匹配，保留反例
- 停止：不扩大低频case或无依据扩充数量
- 条件：E01证明存在具体覆盖缺口

### D03 恢复性蒸馏与训练策略
- 交付：在已选物理候选或现有Fusion上做一个有区分力的matched CE/KD/局部信号对照，按需要消费E02
- 验收：同源/方向/步数/预算/量化对照，终态实际翻译；I59/I64负配置不直接重跑；只消费已完成的早期物理候选批次
- 停止：质量或保护失败则关闭该配置；不自动扩大数据或步数
- 条件：选定新假设，所需数据已实际准入；若依赖E02必须先完成E02

### N01 双语N-gram知识与专家关联
- 交付：源文token/词或字符n-gram、双语短语/术语、实际路由与贡献关系索引；缅语分词/规范化对照
- 验收：已有真实语料与轨迹，方向分开；区分统计关联与因果；允许词边界不确定
- 停止：不把高频、路由共现直接当知识归属

### N02 知识覆盖与冲突分析
- 交付：真实高频词汇、术语、固定表达的覆盖/歧义/冲突/源绑定统计；新源与不命中控制
- 验收：按方向和源组报告实际覆盖、歧义、错误命中及预期成本；训练与开发隔离
- 停止：低覆盖或高冲突不强行扩展

### N03 外部条件记忆实际翻译验证
- 交付：一个源绑定、上下文可拒绝的检索/软引导候选；无记忆/错源/不命中/相关语境对照
- 验收：真实双向译文的事实恢复及保留，CPU RAM/查询和端到端延迟；记忆不覆盖原输出，无命中回退
- 停止：I50/I51硬标记失败不重复；无新源收益或退化关闭
- 条件：N02有常用、高可信且有区别于旧标记的覆盖

### N04 轻量内部Engram式模块
- 交付：小型条件向量查找与上下文门控/融合；off等价、分词/哈希冲突、容量和可训练/可导出原型
- 验收：原生runtime可支持；冻结底座、matched对照、实际内存/速度/质量；静态表不等于原论文完整架构
- 停止：不默认可替代专家；只做一个可行性原型
- 条件：N02覆盖支持内部记忆；N03实际终态已读（可为负结果，但须有不同机制证据，不能自动晋级）

### N05 Engram与专家容量替代验证
- 交付：记忆off/on × 原容量/减少容量的匹配对照；报告总权重+记忆字节、驻留与质量
- 验收：先证明内部模块独立实际收益，独立双向保持、端到端成本；K48及更小仍须H01/K64正式资格
- 停止：未通过不继续压缩，不把CPU内存迁移当总体参数减少
- 条件：N04独立实际质量通过；本节点只验证K64范围内候选，不得启动K48；K48或更小的记忆联合压缩归H02后继

### N06 N-gram推测解码
- 交付：核实现有native runner支持，在冻结模型上做greedy等价及速度对照
- 验收：输出token序列与非推测greedy等价；接受率/PP/TG/延迟/显存/短长句实测
- 停止：无端到端速度收益或不等价关闭；不当质量恢复

### L01 Loop数值正确性
- 交付：复用R02第18层第二次循环非有限、9个有限权重矩阵等证据；只在明确机制下有界修复
- 验收：off/单次等价，固定第二次循环全有限；保持原路由、残差/norm、共享专家语义；故障定位与收据
- 停止：无具体可修复机制则HOLD，不重复gamma/层/次数扫描
- 条件：R02已定位故障，必须新增可证伪修复依据

### L02 固定循环能力补偿
- 交付：同物理权重的top8×1、top4×1、top4×2匹配真实双向对照；明确实际计算成本
- 验收：L01数值通过；固定循环收益、保留、实际PP/TG/显存和专家调用；不声称top4×2等价top8
- 停止：无质量/成本收益停止，不自动扩展动态循环
- 条件：L01正向通过

### L03 循环替代独立层参数
- 交付：确有依据时评估权重共享/层替换，先证明KV/RoPE/残差兼容
- 验收：真实参数减少、质量与端到端成本；单独准入
- 停止：不默认移除层，不与L02自动绑定
- 条件：L02/L07/L08/L09任一实际固定循环收益且H01完成，额外结构准入

### L04 动态循环深度
- 交付：固定循环获益后才构建有界退出策略
- 验收：固定对照、真实质量/速度、无不受控循环
- 停止：无固定循环收益不做
- 条件：L02/L07/L08/L09任一实际固定循环收益且H01完成，独立资源准入

### F01 候选物理模型构建（按独立候选批次）
- 交付：从C01/C02/D02/D03/N03/N04/N05/L02等已交付的独立候选中逐个构建/注册；每批最多2个新模型
- 验收：至少一个候选满足对应来源交付和正向局部证据，准确SHA/实际字节/形状/原始ID/冻结张量/可运行；保留无训练对照
- 停止：不等待所有研究分支；失败停止对应批次，不污染Fusion
- 条件：ANY：具备一个已准入来源；每个候选记录实际依赖、各臂未通过不得组合

### G01 真实双向翻译质量验证
- 交付：先源组隔离常用语义与保留小面板，合格才native200；配对源/译文/严重错误/截断/CI
- 验收：两方向≥39.069/21.135；无实质严重语义/保留退化；native200开发非正式测试；不得用方向平均抵消
- 停止：小面板失败只关闭该候选；不重复跑同模型或扩大诊断

### G02 资源和推理性能验证
- 交付：实际模型及外部记忆总字节、GPU/CPU驻留、RAM、PP/TG、首token/端到端、实际expert dispatch
- 验收：冻结同一协议、V100 16GiB和现有资源门槛；区分真实物理压缩、外部表和计算增加
- 停止：不能在目标硬件运行或明显成本退化则不晋级

### X01 已验证机制组合
- 交付：有实际独立收益的机制做最小交互对照，作为新F01候选
- 验收：至少两个机制单独达到各自门槛；明确组合额外成本与回退；不强制Loop/Engram/MoE同时使用
- 停止：组合无增益关闭，不进行全组合扫参
- 条件：ANY 两个独立正向结果，显式登记依赖；K48边界不变

### H01 K64最终晋级与交付
- 交付：同一exact候选通过双向开发及资源门槛后沿用#13独立正式资格、部署模型清单/收据
- 验收：G01/G02必须同一模型身份且通过；#13独立语义保护和正式质量合格；对照与回退保留
- 停止：否则Fusion继续作为研究现任，不发布新候选；不增加审核层

### H02 进一步压缩K48
- 交付：K64正式达标后单独冻结K48候选、真实物理构建、同标准质量与资源验证
- 验收：K64正式资格成功；K48两方向不降原门槛并有明确体积/效率收益；K32另行条件准入
- 停止：当前不启动，不自动跨越K64
- 条件：H01正向通过

## 继承及负结果保护

- I17 variable width routing proxy below threshold; new objective and actual functional evidence required
- I20 three-layer local gains failed real native200
- I50/I51 hard marker injection collateral failure
- I56/I57 Primary-Fusion scoped improvement but collateral fail
- I59/I64 same one-pass direct CE failed; I65 early-layer update difference descriptive only
- R02 second-loop nonfinite: only evidence-based repair
- ordinary router LoRA, repeated threshold scans and low-value tiny exposed-token sweeps closed

R32 exact terminal commit a6b1c6232dd161981d1f87a8f9b713fc778b3586 / blob fbdd90520e9efad6f233802009e449a91ab5ad67；EXP-001–233有效证据全部继承。保留旧DAG、模型、源/检查点、掩码、代码、日志和原始评价；不把失败变成通过。

## 执行调度

- priority: P0 first, P1 independent bounded opportunistic, P2 deferred; effort guidance not hard quota
- scheduler: GPU single bounded wave per shared #27 lease, yield to audio-kg queued work; CPU/assistant environment parallel, aliyun-sg jump/temporary build only; persistent evidence on source host/GitHub. When no credible GPU candidate do CPU work rather than fake utilization.
- dependencies: depends_on means mandatory valid artifact; condition is additional admission. Negative/hold not silently positive; N03 terminal disposition is an input, not automatic N04 promotion. F01 and X01 use explicit per-candidate ANY conditional dependencies on earlier-wave valid deliverables; register exact source artifact and status. G01/G02 per same candidate, H01 only same passed candidate. E02 conditional D03 dependency. N05 only K64-bound; any K48 memory compression belongs to H02 successor. L03/L04 depend on H01. Never add a backward edge; earlier candidate batches are frozen inputs.
- batch: At most 2 new physical candidates per wave, exact matched baseline, freeze inputs before real runs; append new candidate-wave ID for new falsifiable mechanism, no back-edge. Do not require all branches or full expert map to finish before candidate acceptance.
- evidence: GitHub source of truth; exact SHA model/mask/source/runtime/inputs/outputs and actual terminal; unit+real testing as part of implementation, batch review. Record evidence level and negative results in common ledger; retain raw original model/checkpoint/data and post-delete receipt. No repeated historical reviews.
- cleanup: Existing #30 section8 unchanged, explicit allowlist, reconstruction inputs, #27 lease, actual absence/df; no automatic broad deletion.

建议研究资源比例：专家与结构40%、N-gram/Engram 20%、微调与数据15%、真实构建评价15%、Loop 5%、其他效率5%。非硬配额，优先满足当前产品瓶颈和实际资源。历史初始唯一READY为A01；当前实际状态及可执行节点以JSON为准。真实GPU串行，不为利用率启动无收益实验。

Owner批准R33作为后续实施主线。本次是设计固化，不表示R33新实验已经实施或任何质量门槛已通过。

## R33-LA1（2026-12-07，Owner批准研究建议纳入DAG）

新增五个节点，总计33节点。原有L01限定数值通过、L02固定全局Top4+L18循环质量负结果和所有K64门槛不变。训练自由改造与原生循环训练分别验证；参考 [Training-Free Looped Transformers](https://arxiv.org/abs/2605.23872)、[LOOM](https://arxiv.org/abs/2610.01153)、[Sparse Looped MoE](https://arxiv.org/abs/2605.09165v3)、[Inkling 2 Mini](https://thinkingmachines.ai/news/inkling-2-mini/) 和 [Recurrence Pay Off](https://arxiv.org/abs/2611.35712)。

| ID | 优先级 | 依赖 | 任务 | 资源 | 初始状态（本增量） |
|---|---|---|---|---|---|
| L05 | P1 | L01, L02 | Loop研究转译与真实轨迹诊断 | CPU_LOCAL | COMPLETE_SCOPED_ACTUAL_ROUTE_AUDIT |
| L06 | P1 | L05 | 残差预算守恒与固定互补路由 | CPU_LOCAL | ACTIVE_LOCAL_IMPLEMENTATION_TEST_REMOTE_REPLAY_BLOCKED |
| L07 | P1 | L01, L06 | 免训练固定局部Loop原生验证 | CPU_LOCAL_THEN_BOUNDED_GPU | CONDITIONAL |
| L08 | P1 | L07, D01, E01 | 循环感知低秩适配与蒸馏 | CPU_LOCAL_THEN_GPU | CONDITIONAL |
| L09 | P2 | L08, H01 | 循环专用路由与状态注入 | CPU_LOCAL_THEN_GPU | DEFERRED |

### L05 Loop研究转译与真实轨迹诊断
- 交付：区分免训练改造和循环训练架构；论文/开源实践映射，真实路由重复/互补、共享与路由输出尺度、实际成本证据
- 验收：复用实际轨迹并区分证据等级；证明具体可证伪机制；不得将路由多样性直接当质量
- 停止：已有论文和轨迹证据足以定义一个机制即停止，不进行全层扫参
- 条件：L02终态可为负，必须保留历史裁决

### L06 残差预算守恒与固定互补路由
- 交付：同层真实权重与冻结轨迹回放；保持原Top8权重和，4+4不重复分配，控制共享专家更新；同状态等价、局部Top8/Top4/旧循环对照
- 验收：有限值、完整源组与权重指纹；原路由/归一化重建达标；每方向相对Top8局部误差改善>=1%，最差源退化<=5%；保护组不降；同状态拆分等价；成本显式记录。历史代理不能代替真实译文
- 停止：重建失败先定位；若明确负结果关闭本配置，不调整gamma/层数/专家强制多样性；执行阻断不当算法失败
- 条件：L05存在具体证据；只做一个冻结配置，真实回放仍须正常授权执行

### L07 免训练固定局部Loop原生验证
- 交付：固定物理K64、全局Top8与原生off基线；一个中间局部循环配置，fresh双向源组面板，真实路由/残差、KV与生成/PP/TG/显存/端到端
- 验收：L06正向且有未消费源组；off/单次等价与全有限；同计算预算对照；双向质量与事实保护不退化，具有实质收益；如仅提效须同质量且实测端到端收益
- 停止：失败停止此配置；不默认全层Top4，不扫循环系数与层数；不得据局部代理晋级
- 条件：L06真实终态正向，冻结新面板和完整运行时身份、#27资源准入

### L08 循环感知低秩适配与蒸馏
- 交付：一套明确训练信号和最小适配组件；冻结底座、训练单次对照及循环对照，同源预算与实际部署导出
- 验收：L07提供具体可训练缺口且数值/运行时可行；真实forward/backward、冻结张量与可导出验证；未消费双向开发集、保护与资源；与原生Loop-trained架构区分
- 停止：无具体训练机制或未通过保护/资源停止，不扩充泛CE/步数/层数扫描
- 条件：L07运行终态且明确可训练缺口与实际功能信号；非自动晋级，数据角色冻结，native200/#13禁止训练

### L09 循环专用路由与状态注入
- 交付：参考LOOM，在单独准入后验证少量loop-conditioned router/输入再注入/跨轮残差机制，先做固定深度
- 验收：L08及H01正向，匹配固定路由及训练预算；实际路由贡献、稳定性、部署体积/质量/速度；独立候选批次
- 停止：无增益关闭，不训练完整新模型或扫组合；不绕过物理层替换与动态退出边界
- 条件：H01正式资格且L08真实独立收益；明确额外结构准入

F01按候选注册新增L07/L08正向产物，runtime-only必须绑定权重+运行库+配置SHA，不虚构物理压缩。L03/L04保留H01并登记任一正向固定Loop产物，L09需H01和L08正向，不回连现有F01/G01/G02/H01；H01后继批次单独注册，避免倒边。L06历史回放执行被安全检查阻断，只允许正常授权执行，不视为模型负结果；独立本地单元测试可并行。无新GPU准入。研究资源比例不变。

### R33-LA1 wave16 实际执行终态（2026-12-07）

L06 真实回放已完成；数值真实性校验通过，局部功能门槛双向及保护组失败。控制器已从服务器按SHA256核验原始结果并重新聚合252个位置/84个源组。L06=COMPLETE_SCOPED_ACTUAL_REPLAY_NEGATIVE_LOCAL_PROXY_GATE_FAIL，L07=BLOCKED_L06_NEGATIVE_LOCAL_PROXY_GATE，L08=BLOCKED_L07_NOT_ADMITTED。L03/L04/L09/H02仍暂缓，H01质量门槛未通过，当前无READY节点。保持原配置负结果，不扫描gamma、层、次数或专家组合，不提前启动GPU。具体结果见[控制器终态](r33/wave16-la1-l06-controller-terminal.md)。本段为实际状态更新，前文增量初始状态仅作历史记录。

本地执行分支 `task/mp-r33-la1-l06-zc` head `2ea10a0215976e7cf5943e4ebc494536f62f009f` 尚未推送，控制器记录真实结果而非合并其提交。后续须保留并发布原分支，再核对执行器独有代码及证据，避免覆盖控制器DAG和重复EXP-276。模型、质量门槛、正式独立资格合同不变。

## R33-LA2（2026-12-07，多层训练型Loop研究增量）

现行38节点，原33节点历史状态及全部质量/容量/资源门槛不变。设计详见 [r33-la2-trained-block-loop.md](r33/r33-la2-trained-block-loop.md)，设计commit d388b7ba7b4f0d41cc4a2655648202f01b2672da；机器DAG commit362c2b4faa0a7c43ca156d51f7baeb9a33b26a17 / blob7f7e61164669e1f76d7a59f1629be0ad2288e045。全部76条含ANY候选边无环、ID唯一、依赖存在。前文为历史，不覆盖本节当前调度。

```mermaid
graph TD
 L05 --> L10
 L10 --> L11
 D01 --> L11
 E01 --> L11
 L11 --> L12
 L12 --> L13
 L10 --> L13
 L13 -.研究正向候选.-> F01
 F01 --> G01
 F01 --> G02
 G01 --> H01
 G02 --> H01
 H01 --> L14
 L13 --> L14
 H01 --> L09
 L08 -.任一正向.-> L09
 L13 -.任一正向.-> L09
 H01 --> L03
 H01 --> L04
 L13 -.任一正向固定循环.-> L03
 L13 -.任一正向固定循环.-> L04
```

| ID | 优先级 | 任务 | 依赖 | 当前状态 |
|---|---|---|---|---|
| L10 | P1 | 完整多层Loop运行时与实际基线 | L05 | COMPLETE_SCOPED_ACTUAL_RUNTIME_POSITIVE_UNTRAINED_QUALITY_NEGATIVE |
| L11 | P1 | 训练型跨轮状态与逐token出口：数据和可行性 | L10, D01, E01 | READY_BOUNDED_CPU_DATA_AND_FEASIBILITY |
| L12 | P1 | 跨轮状态桥与出口门控最小实际训练 | L11 | CONDITIONAL |
| L13 | P1 | 训练型多层Loop原生部署与实际双向收益 | L12, L10 | CONDITIONAL |
| L14 | P2 | 循环感知专家功能与物理剪枝 | L13, H01 | DEFERRED |

### L10 完整多层Loop运行时与实际基线
- 资源：CPU_LOCAL_THEN_BOUNDED_GPU
- 交付：继承wave19真实隔离库/原生见证/16源双向对照；48物理/52逻辑、L15–18、独立KV、原始输入再注入
- 验收：原库/off/恒等原生数值及token一致、实际非零循环有限、模型字节与缓存实测；记录免训练质量负结果
- 停止：复用已完成收据，不重跑、不扫参；不将技术正向当作质量正向
- 条件：wave19 exact技术证据；L06/L07/L08历史状态不变

### L11 训练型跨轮状态与逐token出口：数据和可行性
- 资源：CPU_LOCAL_THEN_CONDITIONAL_BOUNDED_GPU_PREFLIGHT
- 交付：冻结单一最小bridge+exit结构、等参数单次控制、真实K64/K128对齐训练信号、源组/文章隔离的fit/selection/新native开发面板；量化权重保真、真实训练内存/梯度路径和预算设计
- 验收：固定L15–18/两轮/Top8/no MTP；明确同输入教师块目标或对齐logits/CE，禁止错配hidden target；保护和双向训练角色、未消费源证据；真实权重可行性、预先冻结rank/loss/增量收益及资源门槛
- 停止：无真实目标、无可行梯度/导出路径或16GiB不可行则HOLD；不因数据量扩大训练、不做全模型预训练、不用历史dev/outcome或native200/#13训练
- 条件：L10技术正向是所需证据，允许原免训练质量负终态；仅CPU准备READY，GPU preflight需冻结合同及#27独立准入；E02仅实际覆盖缺口时消费

### L12 跨轮状态桥与出口门控最小实际训练
- 资源：CPU_LOCAL_THEN_GPU_SHARED_LEASE
- 交付：一个冻结量化底座的低秩或最小状态bridge+有界逐token出口；等参数单次残差训练控制、同源同token/steps/optimizer，记录训练计算和成本；实际forward/backward、导出sidecar
- 验收：off和初始depth2恒等、有限梯度及bridge/exit可学习性（避免双零梯度死路）；真实训练冻结权重校验；同源预算、teacher/CE/KD/first-pass retention目标和held功能/保护门槛预冻结；实际导出及原生映射可行
- 停止：真实可学习性或held门槛失败关闭固定配置；不扫rank/layer/gamma、不自动扩充CE/steps/数据；不以NLL替代翻译
- 条件：L11实际通过、已冻结真实数据/模型/目标/预算和#27准入；不依赖L07/L08；最初不更新router/专家/attention/base

### L13 训练型多层Loop原生部署与实际双向收益
- 资源：CPU_LOCAL_THEN_GPU_SHARED_LEASE
- 交付：adapter sidecar和完整模型/掩码/tokenizer/runtime/config/adapter SHA清单、训练到量化运行时一致性；fresh配对实际自由生成，untrained Top8和等参数单次训练控制，质量-实际计算成本对照
- 验收：L12实际门槛通过；off精确、零初始depth2等价、数值桥/有限/EOS；双向分别不降vs两个控制，L11预定实质增益（默认至少一方向相对单次训练+1 chrF++且另一方向不降）；无新重大语义错误；实际字节/PP/TG/VRAM/RAM/端到端及配对CI，不把等参数当等计算；仅研究小面板
- 停止：原生部署不忠实先修真实性；实际双向/保护/增量/资源不达标关闭该配置；非正向不启动native200或更大训练
- 条件：L12真实训练/导出正向、L10 exact runtime、fresh未消费源组和#27；通过后才新F01候选批次接G01/G02，不直接晋级H01

### L14 循环感知专家功能与物理剪枝
- 资源：CPU_LOCAL_THEN_GPU_SHARED_LEASE
- 交付：实际逐轮专家功能/路由/互补轨迹，比较普通K64与一个循环感知物理掩码；匹配真实字节和成本，独立新批次
- 验收：L13正向且H01正式资格；保留每层<=64；真实物理节省或质量/成本实益，独立fresh双向及保护；若使用L09 router须有其正向产物
- 停止：无真实功能贡献或质量/成本收益不做；不强制路由多样性、不扫掩码、K48仍需H02
- 条件：H01后继，不回连既有F01/G01/G02/H01；L09仅在确需专用router时消费


F01新增L13的ANY研究候选入口，G01/G02同一准确候选与H01正式独立资格不变。L09改为H01+ANY(L08,L13)正向，基础bridge/exit不再重复；L03/L04原ANY增加L13，L14只在H01+L13正向后建立新的剪枝候选批次。L09/L14/L03/L04后继不回连既有F01/G01/G02/H01。旧L06负、L07/L08阻断保留。L10只表示原生运行时技术通过、固定免训练质量负；不得重跑或扫参。当前仅L11的CPU/数据/可行性READY；GPU preflight、训练与原生质量都需各自真实条件及#27准入。建议Loop按实际机会投入10–15%研究精力，现有非硬性比例不修改。原33节点结果无变化，本轮无新增实验或训练。

## R33-LA2 wave23 实际终态（2026-12-07）

L11实际冻结模型梯度可行性通过。L12实际训练两臂各8步、856目标token，原任务rc0，独立于训练代码的终态核验rc0。中→缅Loop相对base/single CE改善0.1220%/0.1064%，缅→中4.7403%/3.2193%；原双向各>=1%门槛不通过。L12=COMPLETE_SCOPED_ACTUAL_MATCHED_TRAINING_SELECTION_NEGATIVE；L13=BLOCKED_L12_NEGATIVE_SELECTION；L14/L09/L03/L04/H02暂缓，H01仍质量阻断。现有DAG无READY或RUNNING节点。未启动原生推理或新GPU任务，dev02仍未消费，不重跑或扫参。详细证据与方法见[wave23终态](r33/wave23-la2-l12-terminal.md)，机器DAG commit 3d5585634d06a4a98429ed8bb4d2783ed23cbecc。前文初始状态为历史记录。所有质量/容量/资源门槛不变；后续仅有新机制及未消费证据方可重新准入。

## R33-LA3（2026-12-07，Owner要求按LA3推进）

以真实教师知识和任务能力缺口为核心，不预设Loop优先。新增6节点，总44，89条含ANY边已验证无环、无缺失、ID唯一。原38状态及产品/资源门槛不变。详见[LA3专项设计与实际库存](r33/r33-la3-teacher-evidence-recovery.md)，设计commit 4fb3b4de36c804296ed2a0ae96a974c12cd9fb06，机器DAG db81049a7203dd5510fb8ef22bce74436ff955ce。

| ID | 优先级 | 依赖 | 交付 | 状态 |
|---|---|---|---|---|
| K01 | P0 | A01,L12 | 教师真实证据与旧KD负结果库存 | COMPLETE_SCOPED_ACTUAL_METADATA_AND_HISTORY_INVENTORY |
| K02 | P0 | K01,E01 | 缓存校验、源角色、方向缺口与新机制 | READY_BOUNDED_CPU_EVIDENCE_ALIGNMENT |
| K03 | P0 | K02,B02 | 实际同前缀教师差距/同输入功能定位 | CONDITIONAL |
| K04 | P0 | K03 | 一个机制对齐匹配恢复训练 | CONDITIONAL |
| K05 | P0 | K04 | 真实原生部署、fresh双向质量与成本 | CONDITIONAL |
| K06 | P1 | K03,K05,L10 | 有证据才开展跨轮状态教师恢复 | CONDITIONAL_DEFERRED_UNTIL_DISTINCT_EVIDENCE |

F01 ANY新增K05/K06正向候选。旧L12负、L13阻断、H01阻断、H02暂缓，不恢复或修改门槛。K01实际读回32源组/2471 Top64+tail目标位置，旧CE+KD实际质量负结果、历史student-prefix诊断和I21同前缀证据存在；元数据确认不代表原始raw已重验或数据已准入。V100读回10891MiB/16%，未抢占或启动新训练。K02首个READY，先CPU核验和去重，不重复旧全响应KD或I25第一决策方案。
