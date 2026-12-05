# 04 实验工程、证据组织与经验迁移

从真实交付出发，以最小可证伪实验、阶段产物和实际终态支撑研究决策。来源 D01–R32，HIST-001–003/006/008/010/018、EXP-016。目标不是增加审批步骤，而是减少无效算力和不可重现结论。

## 1. 运行前的最小真实探针

在启动大批量实验之前，必须看到实际请求协议、有效采样、模型及runtime身份、真实EOS/长度、同模式重复、设备与显存、最小数据加载。R20客户端 --server-base 忽略 seed/temp/top_k/top_p/n_predict，实际默认 top_k40/top_p.95/temp.8。291已记录请求（120/120/51）保留但不算确定性质量。后改原生 /completion 并核对原始请求/响应/server日志、冻结prompt IDs、explicit sampling，两次tiny实际输出相同，再开展真实128/96。[R20](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4#issuecomment-7203597301)、[保留证据](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4#issuecomment-7211530781)。

通用原则：配置文件或命令行中出现参数不等于运行时已生效。实际server响应或独立探针证实才可使用；如无证据，明确未知。新runtime/量化/硬件组合需小探针重新校准。检查资源峰值，而非仅GPU瞬时利用率；GPU offload设置不等于所有tensor/operation驻留。

## 2. 阶段产物、终态与失败恢复

推荐以真实依赖组织而非以审核循环组织：
    plan + source pins → actual run journal → immutable checkpoint/trace
    → terminal receipt → conversion/export → actual task result → decision
每一阶段只校验必要输入，实际新产物独立命名、不覆盖历史；断点恢复从不可变逐样本记录重建，而非用内存计数和新增行覆盖整个聚合。D01旧routing stats resume丢历史行，masked audit覆盖上一行；保存每行输出、route cells、audit及绑定，聚合重建和确切覆盖。参见[初始缺陷](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4#issuecomment-7170552638)、[后继修正](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4#issuecomment-7175649904)。

| 历史故障 | 保留的实际状态 | 正确处理 |
|---|---|---|
| R19 SSH reset/tee SIGPIPE | baseline完整已提交，resume新增0 | 不重新跑baseline；区分真实K96 equivalence fail |
| R23 SSH banner超时 | 当前进程/设备状态未知 | 不擅自推断卡死或重复dispatch，恢复连接再核对 |
| R30 SSH timeout255 | 宿主独立服务90/90 EOS、lease terminal rc0 | 从真实终态继续，而不是依SSH返回码重跑 |
| R30 量化后CPU_BUSY | 第一组merge/quant完成 | 只恢复第二组剩余阶段 |
| R32 Python版本file_digest/收据路径/导出命名 | 部分实际计算成功但controller失败 | 保存原故障，核验checkpoint/log与source pins；仅修复失败环节，不伪造成功 |

[R19](https://github.com/kaicreator-mm/mt-pruning-platform/issues/4#issuecomment-7197308998)、[R23](https://github.com/kaicreator-mm/mt-pruning-platform/issues/5#issuecomment-7242660568)、[R30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/28#issuecomment-7315853580)、[R32](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7431156639)。共享GPU任务按已有锁/lease串行，CPU离线研究并行，CPU量化和训练资源冲突也需协调。采用持久运行环境，临时跳板不保存长期成果。不要抢占不属于当前任务的进程，不因瞬时GPU0%重复启动。

## 3. 证据等级与停止规则

| 等级 | 可作出的结论 | 不能据此声称 |
|---|---|---|
| synthetic / offline | 结构或代码机制在构造输入上成立 | 真模型、真质量或GPU可用 |
| actual observation | 指定模型、输入、runtime下已观察到现象 | 单一因素因果 |
| controlled local intervention | 同输入局部改变产生的差值 | 整体任务或全局最优 |
| actual deployment task | 指定开发集、模型与runtime实测 | 独立正式资格、普遍泛化 |
| independent final qualification | 完整冻结独立任务及发布约束满足 | 跨模型无条件迁移 |

失败、未测、待执行、被阻断、有限通过必须独立标记；结果页或汇总不是原始证据的替代品。独立脚本重放不同于独立模型推理，后验分析不能更改当时冻结的决策。避免过度审查，但不省略改变实际结论的关键检查。

交付停止或不晋级：真实部署无益、资源收益不够或明显副作用。研究继续条件独立：Owner 2026-12-05 确认允许研究中质量下降，只要能增进对全模型与微调作用的理解。应在尚有可区分的机制假设时继续有界研究；仅在无新增认识、假设已充分证伪且无新条件、重复实验或成本不相称时暂停或换方向。可恢复故障只恢复剩余阶段。R25 91候选0通过，后建立新native研究，保留旧失败；R32局部补偿大幅改善却最终argmax不变，停止复杂部署；R32当前KD降低NLL却实际质量下降，停止扩大当前权重。明确条件变化才再研究，不把负结果当作永久禁止其他方法。

## 4. 经验如何服务下一个模型

该独立分支只维护通用方法、案例、结构化索引与必要模板；实施代码及原始实验事实仍在原研究分支和Issue。每次同步使用原记录的exact commit/issue/comment/sha256，不要求整分支合并，也不复制大权重和受保护文本。经验记录是知识提炼，不能改变原实验授权或裁决。跨模型迁移先验证模型结构、训练/部署精度、tokenizer与目标任务，不能复用具体K、layer ID、权重scale、Rank、阈值作为默认。

每次最小可复用增量：
- 问题和任务失败证据；
- 主要假设和替代假设；
- 具体方法、输入、必要对照、成本；
- 实际观测和原始证据；
- 结论、失败/限制、继续或停止条件；
- 可迁移方法、必须重新校准的参数及未测项。

需要时从两份JSONL按stage/problem/evidence_level检索，回到详细章节与实际证据。经验量小保持Markdown/JSONL；SQLite仅作为派生检索层。独立分支维护不是要求每次再独立审核或复跑。

## 5. R31–R32 增量工程经验补漏（EXP-035–057）

| 实际情况 | 可复用处理 |
|---|---|
| 多教师语义判断单行证据不可靠，整批拒绝导致重复开销（#29/7377043138） | 行级不确定标记、保存已验证212行、只恢复缺失；源文独立生成与exact lineage保留，不把flag当gold |
| 物理构建成功但GPU租约CPU_BUSY、MT_PROCS_ACTIVE（EXP-054/048） | 固定原plan/input/weights，只有明确rc75且无raw时有界重试；已有产物不得覆盖，不杀其他流程 |
| SSH banner超时而实际服务已终态（EXP-038/039） | 保存终态，恢复连接后读回result/hash；不因读回失败重复计算 |
| 已验证探针单次64样本，160条输入被拒绝（EXP-040/043） | 保留失败，精确64/64/32分批、原输入与binary不变、统一全局索引；不是扩大探针功能 |
| Python缺struct import、C++链接参数错误（EXP-045/046） | syntax check不等于实际运行；修复只失败环节，保留旧失败、明确库路径，重新编译/重放不改实验假设 |
| 真实导出侧车与离线预测差异、实际observer影响logits（EXP-046/047/050） | 验证primal/dual导出保真、真实tensor布局和聚合、后端写回及读回、独立off/observe/功能对照；注意观察模式本身可引发截断 |
| 首批正向第二批退化（EXP-050/052） | 固定参数互斥源复现；累计从原逐句文本计算corpus，区分句均和语料指标；说明普通/分层bootstrap，阶段干预与历史见证分离 |
| 并行写入经验分支（本轮） | 先读精确blob和ID，发现变化停止覆盖；按已登记实际内容合并增量、避免重复计数，同步两分支后验证完整记录；计划与结果的终态索引分开 |

历史收据补漏遵循：只提炼有原issue/comment/哈希支持的方法，不把重新阅读当作重新运行或独立验收；关联实验标明重叠，保留前序待执行记录的时间语义，并在索引以终态指向后续记录。R31具体数据、模型、训练资格由#29为事实源，R32由#30为事实源。本文不要求新服务、复杂审核或独立重跑。

## 6. 真实运行及消费绑定经验（EXP-058–072）

- 捕获器先用历史原始token/finish见证证明当前运行模式可复用；有差异时缩小观察范围或限定比较，不把hook自身差异当模型收益。实际GPU结果存在时，解析器方向码(0/1 vs zh-my/my-zh)、EOS协议(eos vs stop)和哈希参数错误只修CPU分析，保留GPU原始文件；不要为解析缺陷重跑。
- 同一语料的累计语料级metric从逐句文本重新计算，不能平均各批语料分数；选层批和确认批标记独立cohort，配对分层bootstrap和语义检查分别记录。
- 外部消费绑定可信plan/result、原始response哈希、请求ID、精确源及其SHA、完整EOS、实际token和解码文本。旧schema缺source hash仅允许从独立pinned源记录核对ID/source/prompt/direction后派生；不降低原请求绑定。错误来源、token、ID的负对照必须拒绝。保留原始/锚点/修订及编辑lineage；绑定不是认证，也非语义精度验证。
- 共用GPU优先一次实际生成多种后续CPU消费；一个任务使用GPU时，另一任务冻结计划、编译、做离线分析，待前任务释放租约再执行。控制器使用有界依赖等待与共享lease，不抢占、不把pending当完成；依赖终态缺失时停止，不用不完整数据发布结论。

## 7. 最小隔离重建与循环数值诊断（EXP-082–086）

- CMake可能使用Unity Build；单文件缺编译数据库条目不是源码失败。读取实际unity include和编译flags、只读获取真实target链接清单。复制受影响unity，独立替换include/object、重链新的动态库；44未改目标文件及4后端库、原lib SHA前后一致（EXP-083）。禁止直接执行现役build target覆盖运行库，不把局部重链称完整发布构建。
- 实际加载库需用运行时符号地址/路径（dladdr）核对，不能只信LD_LIBRARY_PATH或文件名。固定process mode及no-hook greedy协议，原库对历史token、实验库off对原库见证，再scale与loop；任何打开路径非有限值立即停止面板。记录真实graph nodes、compute buffer和采样显存，区分分配量与进程总显存。
- 数值故障优先最小真实输入和最短prefix，沿实际L18输入、norm、router、权重、MoE/shared、residual和后续层记录nonfinite数量/RMS/maxabs；重复同名tensor按执行序号区分，CPU/partial GPU对照。observer会改变调度，hook正常不等于no-hook已修复。修复诊断工具字段/API错误仅重做受影响诊断，不重跑有效历史推理。
- 候选复现失败则止损，后验选型不代替新源确认；外部规则用原始实际输出增量回放，覆盖数据和reference一致性不当真实模型收益。常见范围测试暴露语义缺陷后保守回退并保留此前正确编辑，避免为小概率表达做大规模语法扩建。
