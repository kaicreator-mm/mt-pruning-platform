# 模型研究经验资产索引

从 D01 原型到 R32 当前研究，按问题、方法、实际证据与决策累积；适用于后续其他 MoE 或 Dense 模型的专用化和能力恢复。研究手册优先于盲目复用旧参数；历史结果保持其原始适用范围。

## 入口

- [通用模型剪枝与能力恢复研究手册](../model-pruning-playbook.md)：S0–S10 工作流、方法选择、证据与停止条件。
- [D01–R30 历史回溯](hy-mt3-d01-r30-history.jsonl)：HIST-001–018，18条，覆盖早期原型、真实模型解剖、采样协议、代理搜索失败、指标校准、物理部署、量化与训练、执行恢复。
- [R27–R32 持续经验记录](hy-mt3-r27-r32.jsonl)：EXP-001 起，持续增量。与历史回溯交叉引用是有意的：同一方法的早期发现与后继验证可以关联，不计为独立重复实验。

## 详细手册（本分支为经验文档的维护入口）

- [01 模型解剖、有效子网络与物理剪枝](handbook/01-architecture-and-pruning.md)
- [02 计算轨迹、功能定位及最小能力恢复](handbook/02-traces-and-capability-recovery.md)
- [03 数据、受控训练、量化桥与真实任务评价](handbook/03-training-quantization-and-evaluation.md)
- [04 实验工程、证据组织与经验迁移](handbook/04-experiment-engineering-and-reuse.md)
- [05 全模型计算功能与微调机制研究](handbook/05-whole-model-and-finetuning-research.md)

独立分支从原研究分支 exact commit fe502034689286595d6dee5881eb958e92ad0d45 建立。实施代码仍以 research/r32-capability-recovery 和原始 Issue 为事实源；经验分支后续只更新文档、索引和必要模板，按实际收据增量同步，不要求合并整条执行分支。当前两份JSONL共114条唯一记录（18历史+96持续），其中有关联/重叠经验，不代表独立实验数。EXP-019 是新语义续写及训练方案；EXP-020 是实际优化器终态；EXP-021 是真实训练日志及导出分析，均不是部署质量结果；EXP-022 已记录实际部署及目标事实恢复负结果；EXP-023 为实际正确路径概率差距与分词路径诊断；EXP-024 为实际数字多路径负结果和交付锚点恢复决策；EXP-025 为实际部署权重融合及历史端点同协议复核；EXP-026 为融合实际质量及全模型权重差异图；EXP-027 为实际融合语义变化与全层轨迹对照准备；EXP-028 为全模型实际轨迹终态、冻结专家路由变化与组件干预设计。EXP-029 为实际互补组件干预四臂同协议评价、条件边际与交互不确定性。EXP-030 为48新轨迹终态和固定前缀代理指标/实际任务排序反转。EXP-031 为实际四臂源文语义风险复核和显式最小事实对照准备。EXP-032 为48条显式语义路径终态、首分歧/后续/EOS分解及层带干预设计。EXP-033 为实际互补Attention层带路径反例及真实任务后继。EXP-034/035 为实际层带任务终态、冻结语料N-gram可行性及专家功能迁移路线。EXP-036/037 为实际外部概率补偿与同隐藏残差记忆化负证据。EXP-038 为真实源文检索上下文负证据，M2b终态见EXP-039。EXP-039/040/041 为条件门控终态、学生侧结构分解和Unicode词组局部补偿。EXP-042–046 为双语对齐、实际Fusion残差、专家专属记忆、真实Token词组及侧车导出。EXP-047 为实际GGUF侧车运行验证与真实自由翻译后继。EXP-048/049 为侧车真实翻译小样本正证据、外部起始和序列评分消费边界。EXP-050/051 为互斥源真实翻译累计复现与源文事实年份修复。EXP-052/053 为同observer阶段归因（终态见EXP-058）和训练数字锚点事实保持；EXP-054–057 为R31早层mask代理、五教师风险数据、优化器及实际显存、checkpoint/scale/decode历史回溯。EXP-050/052共享两批原始推理，EXP-051/053共享3例年份修复，不能重复计为独立实验。EXP-058 为20请求同observer阶段补偿终态。EXP-059/060/061为去除Prefill观察实际终态、冻结数字记忆跨ALT验证、真实学生自生成采集（终态见EXP-062）。EXP-062/063/064为真实自生成状态局部恢复、新Fusion源事实修复及单层干预（终态见EXP-065）。EXP-065–068为单层真实终态、复合事实角色、源文绑定消费和方向专属复现（终态见EXP-069）。EXP-069/070为方向复现终态、外部非介入及中→缅单方向跨域确认（终态见EXP-073）。EXP-071/072为两批方向专属累计重算、真实语义边界与新数字留出/原生双臂外部消费（终态见EXP-073/074）。EXP-073–076为原生跨域与双臂外部终态、新21数字源事实修复、数量级低支持诊断及同gate M/D拆分（终态见EXP-077）。EXP-077–080为同gate M/D实际终态、数量及合同角色设计、M-only复现（负终态见EXP-082）、Loop递归阶段设计及原型（实际源生成见EXP-081）。EXP-081为SSH恢复、M-only实际启动与Loop真实源码生成（C++编译终态见EXP-083，实际执行见EXP-085）。EXP-082–086记录M-only新源负终态、实际Unity构建、外部范围歧义回退、Loop关闭等价/开启非有限值及首异常诊断（终态见EXP-087）。EXP-087为循环第二次专家下投影首观测非有限及CPU/GPU对照终态；EXP-088–090为研究优先级重排、真实K128/Fusion任务缺口、训练资产方向审计与P0风险分层实际生成（终态见EXP-091）。EXP-091为24源K128/Fusion同请求真实终态及普通语义/事实缺口定位。EXP-092为研究优先级后继实施DAG、条件依赖与停止条件（规划证据，非实施终态）。EXP-093–096为I01源文目标冻结、I02真实Fusion训练桥与增量导出、I03首分歧路径实际执行（校准/路径待终态）。详细手册是基于原始记录和研究推导的方法总结，不声称所有旧原始文件已重核。

## 历史来源导航

| 研究阶段 | 主要事实源 | 应提取的经验 |
|---|---|---|
| D01、R1–R8 | [#1](https://github.com/kaicreator-mm/mt-pruning-platform/issues/1)、[#2](https://github.com/kaicreator-mm/mt-pruning-platform/issues/2)、[#3](https://github.com/kaicreator-mm/mt-pruning-platform/issues/3) | 最小原型、许可和数据分割、真实与合成验证边界 |
| R9–R19 | [#4](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4) | 评价门槛与完整性、可恢复统计、实际 Attention shape、物理与行为等价 |
| R20–R22 | [#4](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4)、[#5](https://github.com/kaicreator-mm/mt-pruning-platform/issues/5) | 有效采样、真实 native 评价、方向保护 mask |
| R23–R25 | [#5](https://github.com/kaicreator-mm/mt-pruning-platform/issues/5)、[#6](https://github.com/kaicreator-mm/mt-pruning-platform/issues/6) | 近似代理校准、专家组合、固定轨迹搜索预算、失败停止 |
| R26 | [#7](https://github.com/kaicreator-mm/mt-pruning-platform/issues/7)、[#8](https://github.com/kaicreator-mm/mt-pruning-platform/issues/8) | 真实任务优先、影响集中度、语言感知评价 |
| R27 | [#8–#14](https://github.com/kaicreator-mm/mt-pruning-platform/issues/8)、[#22](https://github.com/kaicreator-mm/mt-pruning-platform/issues/22)、[#23](https://github.com/kaicreator-mm/mt-pruning-platform/issues/23)、[#24](https://github.com/kaicreator-mm/mt-pruning-platform/issues/24)、[#25](https://github.com/kaicreator-mm/mt-pruning-platform/issues/25)、[#26](https://github.com/kaicreator-mm/mt-pruning-platform/issues/26) | 稳定路由语义、实际CPU/GPU机制验证、单独直接物理质量研究 |
| R28–R30 | [#1](https://github.com/kaicreator-mm/mt-pruning-platform/issues/1)、[#28](https://github.com/kaicreator-mm/mt-pruning-platform/issues/28)、[R30收官](https://github.com/kaicreator-mm/mt-pruning-platform/issues/28#issuecomment-7335894995) | 动态激活、NF4实际覆盖、低秩训练、混合精度、原始教师序列恢复 |
| R31 | [#29](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29) | 训练数据/方向权重、早层mask代理、五教师风险数据、真实机制资格、检查点/scale/解码、源文语义（EXP-005–007、054–057） |
| R32 | [#30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30) | 内部计算轨迹、soft label、Router、低秩补偿、学生生成错误边界 |

本索引整理的是已复查的主要研究问题和证据，不是对每条历史审核、每个代码版本、所有远端原始文件进行重新核验。具体历史结论以记录链接的原始收据为准。任何未完成的计划不能当作实测经验。

## 新模型消费顺序

1. 建立模型身份、真实拓扑、目标任务、硬件和部署约束。
2. 按当前失败问题查询两个 JSONL 的 stage/problem/evidence_level/decision/transfer/limits；先复用通用验证方法，再决定最小实验。
3. 同一模型的历史结论可以直接复用已验证证据；跨模型必须重新核实结构、精度、tokenizer、router、目标数据、运行环境。历史层号、阈值、K、Rank 和具体学习率不是默认值。
4. 遇到旧负结果时，只有假设、实现或任务条件有实际变化才重新试验；不要为了记录或审核重跑历史。
5. 记录模型专属实测结果与证据边界，增量追加。现阶段用 Markdown + JSONL；不强制新数据库、服务或审核流程。

