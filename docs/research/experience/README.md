# 模型研究经验资产索引

从 D01 原型到 R32 当前研究，按问题、方法、实际证据与决策累积；适用于后续其他 MoE 或 Dense 模型的专用化和能力恢复。研究手册优先于盲目复用旧参数；历史结果保持其原始适用范围。

## 入口

- [通用模型剪枝与能力恢复研究手册](../model-pruning-playbook.md)：S0–S10 工作流、方法选择、证据与停止条件。
- [D01–R30 历史回溯](hy-mt3-d01-r30-history.jsonl)：HIST-001–018，18条，覆盖早期原型、真实模型解剖、采样协议、代理搜索失败、指标校准、物理部署、量化与训练、执行恢复。
- [R27–R32 持续经验记录](hy-mt3-r27-r32.jsonl)：EXP-001 起，持续增量。与历史回溯交叉引用是有意的：同一方法的早期发现与后继验证可以关联，不计为独立重复实验。

## 详细经验文档维护分支

已建立 [research/model-pruning-experience](https://github.com/kaicreator-mm/mt-pruning-platform/tree/research/model-pruning-experience/docs/research/experience)，详细四章手册在该分支。此执行分支保留原始简要索引和增量事实记录，详细文档以经验分支为入口；每次新实验终态同步证据、适用边界及决策，不要求反复合并研究代码。当前共46条唯一经验记录（18历史+28持续）。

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
| R31 | [#29](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29) | 训练数据/方向权重、不同检查点、解码影响、源文语义 |
| R32 | [#30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30) | 内部计算轨迹、soft label、Router、低秩补偿、学生生成错误边界 |
| 既有语料本地准入 | [mt-corpus-existing-data-local-admission-v1.md](mt-corpus-existing-data-local-admission-v1.md) | 独立复核、历史训练暴露登记、族级评测隔离、数据集内近重复、双语准入、按模型分词上限、准入与调度解耦 |
| 既有语料准入增量整改 | [mt-corpus-local-admission-v1-1-focused-delta.md](mt-corpus-local-admission-v1-1-focused-delta.md) | 单一矩阵口径、真实训练加载器契约与负向测试、逐条审读记录、模板簇修复、最小修复边界、并行合并契约 |

本索引整理的是已复查的主要研究问题和证据，不是对每条历史审核、每个代码版本、所有远端原始文件进行重新核验。具体历史结论以记录链接的原始收据为准。任何未完成的计划不能当作实测经验。

## 新模型消费顺序

1. 建立模型身份、真实拓扑、目标任务、硬件和部署约束。
2. 按当前失败问题查询两个 JSONL 的 stage/problem/evidence_level/decision/transfer/limits；先复用通用验证方法，再决定最小实验。
3. 同一模型的历史结论可以直接复用已验证证据；跨模型必须重新核实结构、精度、tokenizer、router、目标数据、运行环境。历史层号、阈值、K、Rank 和具体学习率不是默认值。
4. 遇到旧负结果时，只有假设、实现或任务条件有实际变化才重新试验；不要为了记录或审核重跑历史。
5. 记录模型专属实测结果与证据边界，增量追加。现阶段用 Markdown + JSONL；不强制新数据库、服务或审核流程。

