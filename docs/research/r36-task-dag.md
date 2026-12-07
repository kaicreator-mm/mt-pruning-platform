# R36 — 端到端质量恢复与训练驱动压缩

状态：**DESIGN_FROZEN_PENDING_INDEPENDENT_REVIEW_AND_ADS_ADMISSION**（冻结供审核，不授权实施）。主 Issue #30，R35终态 commit 1cd369f34b184a25eefff522c6ca9ca9c5fc3ab5，receipt 20ae654a4fcb19b99da27c2c7b1e37faf7042028，EXP-001–294继承；基准 122d5cb1752bd9716774369e394e26e016a338c5。机器DAG `r36-task-dag.json` 为同一合同。

## Product / L1

先验证固定K64端到端恢复是否能取得双向真实质量收益；再条件式探索训练驱动压缩。允许零候选，不重复历史失败。 当前Fusion 37.110449/19.432519，距离硬门槛分别1.958551/1.702481。R35 L02 donor .688252/.704126 vs zero .528026/.515321；W02 decode .393337/.500340；N01 held matches 0/0；M01改善7.805%/5.377%未达10%。R34 Gate小样本正向未复制。R32 I36、I64/I65及R33 D03等历史恢复负证据优先继承；不宣称完整模型理解或序列目标一定成功。

R36核心改变：固定物理K64先用端到端任务结果判定恢复路线，不以局部重建误差作为唯一晋级依据；序列偏好是**待验证假设**（完整正确/错误译文、冻结reference margin），A01必须证明与历史不同，否则停止。保留Loop/Engram/FFN宽度及专家合并作为有条件结构研究，不做配置扫参。结构压缩是条件后继而非质量恢复硬依赖；不得修改#1/#13/#27硬约束。固定K64恢复阶段只要求不扩大净持久字节；压缩阶段要求真实净节省。

## L2 / 机器DAG

12节点/15依赖；ID唯一、依赖存在、拓扑无环已程序检查；各任务细节在JSON内。所有任务 WAIT_DESIGN_REVIEW，不是READY。失败或阻断后继明确skip，Z01为terminal-only收敛，H02默认deferred。C02/H02另行授权；不把闭环记录变成新增GPU任务。

|ID|优先级|依赖|工作|资源|
|---|---|---|---|---|
|A01|P0|—|历史反证与新机制准入|CPU_LOCAL|
|A02|P0|A01|训练源、教师与独立评价面板|CPU_LOCAL|
|A03|P0|A01|训练与部署可行性桥|CPU_LOCAL_THEN_GPU_SHARED_LEASE|
|B01|P0|A02,A03|端到端序列目标匹配训练合同|CPU_LOCAL|
|B02|P0|B01|一次真实匹配训练与精确导出|GPU_SHARED_LEASE|
|B03|P0|B02|真实自由生成与机制/质量判定|GPU_SHARED_LEASE|
|B04|P0|B03|native200完整匹配评价|GPU_SHARED_LEASE|
|H01|P0|B04|独立正式K64资格|CPU_LOCAL|
|C01|P1|A01|训练驱动结构压缩可行性设计|CPU_LOCAL|
|C02|P1|C01,H01|独立结构压缩准入与一次候选|CPU_LOCAL_THEN_GPU_SHARED_LEASE|
|H02|P2|H01|K48条件后继|CPU_LOCAL|
|Z01|P0|H01,C02,H02|终态、经验与方法论|CPU_LOCAL|

## 冻结边界

- native200_sha256: 2ac3d14bd1f55a11e539be4a44f230fac0f35e63b570d54638b9470f160bcd63
- zh_my: 39.069
- my_zh: 21.135
- independent_issue: 13
- resource_issue: 27
- capacity: 48 logical layers, first dense,47 MoE; max64 routed experts/layer; top8 reference; no new K80/K96; frozen K128; K48 only after H01 and separate authorization; K32 after K48
- semantic: both directions independent, no material severe fact regression or new truncation; English diagnosis only; native200 and #13 never training
- #27共享锁、实际GPU/CPU/IO/SSD检查；禁止抢占；离线准备时不连接V100；按需调度有价值任务而非为GPU利用率重复负实验。权重/数据/检查点/证据保留，仅回收明确可重建且无依赖的产物，aliyun-sg /tmp不作为持久证据。
- 首批不超过两训练臂加冻结Fusion，不做K80/K96，不放宽K48条件。每臂最多64更新，数据与训练参数在结果前冻结；预算不足即停止，技术故障仅一次修复。没有声称真实训练、GPU实验、质量或正式资格。
- 实施写集限本monorepo研究脚本/测试/合同/经验及证据索引；先检查Git状态和独占写集，按任务冻结精确路径。实际证据存源主机持久盘、GitHub存身份/哈希/收据，不上传权重或大语料。

## 对抗审核（设计者自审，非独立）

初始0 P0 / 8 P1 / 2 P2，已在上述设计中处理，非独立PASS；仍需Reviewer逐项核定。

|ID|级别|风险|设计整改|
|---|---|---|---|
|AR01|P1|R35局部失败并不证明端到端训练有效|A01先核对历史同类序列目标，A02真实配对，B03真实自由生成；无新证据允许零。|
|AR02|P1|把教师输出/历史开发集当真值或训练数据|A02源组隔离、许可、源事实核验，native200和#13禁训，fresh冻结。|
|AR03|P1|重复R32 I25/I36/I64、R33 D03普通CE/KD/首决策恢复|A01配方差异审查；B01完整译文偏好对照，不从既有失败配置改超参；如重复则不准入。|
|AR04|P1|不同长度和负序列增加计算造成假收益|B01固定正序列和更新预算、长度归一化、EOS、额外计算披露；不称等FLOPs；CE独立候选。|
|AR05|P1|参考模型共驻留超过16GiB，或NF4收益不能迁移GGUF|A03离线reference、真实梯度/导出桥；B02实际资源与精确物理工件。|
|AR06|P1|将质量恢复与结构压缩捆绑，局部代理门槛拦截全局收益|B03端到端优先，固定容量不要求缩小；C02须独立准入和H01，不以局部误差作为主线硬门槛。|
|AR07|P1|小样本筛选/均值抵消或保护事实退化|B03双向独立、事实/截断、配对区间，B04绝对门槛，H01独立；无资格时不更换。|
|AR08|P1|设计通过被当成训练/合入授权|全节点WAIT_DESIGN_REVIEW，独立审查绑定exact HEAD后才ADS Product/L2/DAG冻结、授权、写集/测试/CI；本轮不运行。|
|AR09|P2|条件节点或终态依赖造成等待死锁|按terminal-only处理Z01；C02/H02需条件，负终态传播为SKIPPED/DEFERRED；主线NO_GO不强行候选。|
|AR10|P2|经验记录膨胀与无效GPU利用|复用现有ledger、一次受控训练、一次技术修复、CPU并行、GPU共享锁，不新建平台。|

## 独立审核与 ADS 4.19 准入

1. 审核者必须非设计者、非实施者、非标签作者。核对精确HEAD、JSON/MD、R35终态、#1/#13/#27、历史实际反证；重点审查是否值得做、序列目标是否真正新、训练/独立评价隔离、预算和终止规则。输出 ACCEPT_SCOPED 或 CHANGES_REQUESTED，P0/P1逐项并写回#30。新SHA需定向复核。设计者不得自称独立。
2. 独立设计通过、Owner确认后，按 ADS 4.19 进行 Product/L1、L2、DAG/Task授权与精确写集；检查真实Git状态、固定ADS规范SHA、建立适用任务与验证合同。实施前预检，代码语法/单测/实际桥接/适用Woodpecker验证；Exact HEAD绑定执行收据；独立实施验收后由Controller按expected HEAD受控集成；无授权不merge/release/deploy。Research gate不等于正式模型资格。
3. 本设计分支不修改R35终态和主Issue现行执行入口；独立+ADS通过才将R36设为唯一活动主线。设计变更、失败、未达门槛均保留；批量审实际结果，经验同步，不重复历史审核。
