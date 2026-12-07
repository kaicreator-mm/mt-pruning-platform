# R37 Task DAG — Hy-MT3-CM-R

**Design freeze, pending exact independent design acceptance and ADS task admission.** Owner requested construct CM-R, A only; B paused. R36 remains terminal. This supersedes draft sequence as implementation plan, not historical results. A00 is inherited, never re-materialized. New design uses one terminal anchor barrier to allow independent evidence-backed memory/Loop even if donor withdrawal fails; not permission to recycle old recipes. No forced candidate.

- Nodes 14 including A00; native tasks 13; edges 27 (native), 30 (incl inherited).
- Original 48 logical, <=64/Top8, K128 frozen, #1/#13/#27, native200 39.069/21.135, no K80/K96; no K48 before formal K64. No quality pass or model release.

|Task|Priority|Dependencies|Gate|Resource|Title|
|---|---|---|---|---|---|
|A00|P0|—|INHERITED|CPU_READ_ONLY|继承实际历史、数据角色、运行时及终态|
|D01|P0|A00|POSITIVE|CPU_LOCAL|当前学生状态供体机制与准入|
|N01|P0|A00|POSITIVE|CPU_LOCAL|合法语义记忆覆盖及消歧准入|
|L01|P0|A00|POSITIVE|CPU_LOCAL|参数复用候选及接收状态准入|
|D02|P0|D01|POSITIVE|CPU_LOCAL|匹配供体撤除训练与数据合同|
|D03|P0|D02|POSITIVE|GPU_SHARED_LEASE|真实迁移训练及原生物理导出|
|D04|P0|D03|POSITIVE|GPU_SHARED_LEASE|纯K64双向实际增量评价|
|A01|P0|D04, N01, L01|TERMINAL_ONLY|CPU_LOCAL|冻结共同研究锚点与可执行分支|
|L02|P1|A01, L01|POSITIVE_WITH_BRANCH_GATE|CPU_THEN_GPU_SHARED_LEASE|真实共享bank与学习状态替代|
|N02|P1|A01, N01|POSITIVE_WITH_BRANCH_GATE|CPU_THEN_GPU_SHARED_LEASE|源条件记忆与模型状态适配|
|C01|P0|A01, L02, N02|TERMINAL_ONLY|CPU_THEN_GPU_SHARED_LEASE|联合替代的组合决策与有界实际对照|
|Q01|P0|C01|POSITIVE|GPU_SHARED_LEASE|实际可部署产物与native200门槛|
|Q02|P0|Q01|POSITIVE|SEPARATE_AUTHORIZED_CPU_OR_GPU|#13独立正式双语资格|
|Z01|P0|D01, N01, L01, D02, D03, D04, A01, L02, N02, C01, Q01, Q02|TERMINAL_ONLY|CPU_LOCAL|终态与增量经验归档|

## Frozen acceptance and stop contracts

### A00 — 继承实际历史、数据角色、运行时及终态
- 继承R36终态和EXP001–295及R34/35/36的架构/功能/训练/评价收据，不创建新历史任务。精确九份代码源身份及八份Python AST语法检查以设计preflight登记，不是新功能验证。
- Stop: 发现源身份漂移只定位缺项，不重跑历史。
- Write set: docs/research/r37/
- Review: recommended

### D01 — 当前学生状态供体机制与准入
- 仅比较I40/I41/I47/I59/I64、EXP044/248/272/277/293/295实际公式/状态来源/供体/目标/训练参数，证明训练期实时供体撤除与旧静态/永久/普通CE/KD不同；不能只凭改名。固定最多一个受证据支持层/窗口，避免层扫描。
- 同一学生输入经K128和K64各自原始router/选择偏置/Top8/归一化尺度，T=完整冻结K128 routed函数，S=真实学生routed函数，D=原教师Top8中被删专家加权输出，R=T−S−D。teacher选择/权重不重新归一化；不得把T−S都称D。冻结原ID映射、量化桥与teacher precision；记录真实非零D和R、语义/方向/phase证据。仅可用真实合法训练来源；若只缓存旧状态，明确近似且不得冒充实时供体。
- 计算CPU/chunked detached donor路径的资源上界，真实16GiB前向/反向留D03；若超训练期Top8/64执行边界（同token额外供体计算）必须在D02合同中明确申请独立授权，部署恒Top8/64。K128不训练、不新K80/K96。
- Stop: 无不同机制、非零真实供体支持或可行路线→NO_GO；资源未知→BLOCKED_RESUMABLE，不用旧训练替代。
- Write set: docs/research/r37/d01/
- Review: required

### N01 — 合法语义记忆覆盖及消歧准入
- 复用EXP238/241/294词表与负结果，只检验完整词义/搭配、数字单位角色、实体等新上下文候选；按方向记录普通源组覆盖、正确义项、歧义、错误命中与拒绝；不能用目标参考检索。合法train-only建立索引、同一源组不跨角色，fresh/dev及保护仅评价。授权前不得读取#13控制内容。
- 在此前未曝光的独立源组每方向>=32，至少8个经独立源义核验的可用非重复源组/方向（覆盖率>=25%），每方向至少8个歧义/无关反例，核验所有命中、错误候选拒绝率>=90%、严重错误接受0；阈值是设计建议的研究筛选，非人口准确率。若不够合法真实源或未能验证上下文，不得补造标签。冻结完整单元、Unicode/规范化、来源、许可、碰撞及源组hash。
- Stop: 不足即NO_GO_COVERAGE；不降阈值、扩大原表或重试旧typed grammar。
- Write set: docs/research/r37/n01/, scripts/r37/memory_coverage.py, tests/r37/test_memory_coverage.py
- Review: required

### L01 — 参数复用候选及接收状态准入
- 复用EXP279/282/293、原生off/identity和独立KV工具。只提出一个有实际训练源支持的共享routed FFN bank/逻辑位置组合；需明确与R35直接donor/局部适配负结果的机制区别，基于同学生状态下功能重构及相应的非共享控制、零donor控制；相关/相似不足。
- 冻结逐逻辑层Attention/norm/router/独立KV、original-ID到共享bank的双向映射及量化布局；验证alias/删除可行性和真实物理净字节估算，48逻辑访问、47×8、不得偷增重复计算。共享的物理slot与每层原ID语义须明确；不能把新映射当原ID不变。
- Stop: 缺少新功能替代依据、同输入证据或真实删除可行性即NO_GO；不做旧相邻层/重复L15–18/rank sweep。
- Write set: docs/research/r37/l01/
- Review: required

### D02 — 匹配供体撤除训练与数据合同
- 固定K64 Fusion exact SHA、K128及原权重身份、同一初始表示/桥、同一trainable参数、种子、训练源、正目标、optimizer、更新、源权重及方向预算。直接K64 α=0对照和训练期供体退火臂；可选共同local supervision必须两臂完全一致。仅alpha路径不同；D(h) stopgrad，严禁用教师自身轨迹代替当前学生状态。训练至少最后25%更新纯K64（α=0），含纯学生端点/zero-donor检查，提前冻结schedule；同时记录额外供体计算，不称等FLOPs。
- 合法训练每方向>=32、<=128独立源组；fresh>=32/dir，另retention>=16/dir；角色、许可、近重复/反向/变体、历史曝光、#13独立custodian不泄漏overlap承诺，native200/#13禁止训练。优先已有合法数据，不生成新批次；DeepSeek/Gemini须先核定具体许可及事实。每个方向源均权且报告实际token/梯度分布；完整prompt+response<=512、response<=384，不截断制造标签。每臂<=64更新、<=1024序列、<=524288 token、microbatch1、累积<=16；仅一次预算内技术修复。D03总GPU<=4h且每个租约以#27更严格限制、CPU重算/导出<=2h，实际磁盘峰值与>=15%管理目标及#27硬限。事前冻结容差/停止条件。
- Stop: 数据/权利/同状态资源不合格或训练额外供体范围未独立授权则HOLD，不偷改原K64约束。
- Write set: docs/research/r37/d02/
- Review: required

### D03 — 真实迁移训练及原生物理导出
- 先真实零供体与原模型等价、当前学生状态D重算、非零供体输出、finite梯度/实际更新、最大长度和实际GPU/RAM/SSD/时间预检；明确实际teacher路由/专家调用次数。阶段0全PASS才训练。实际两臂顺序同参数预算，按合同退火至0并纯学生训练至少25%更新。Frozen K128不训练，不同驻；捕获当前h身份与权重/alpha/checkpoint/梯度、两方向消费记录。
- 实际导出两臂，保留无关张量身份、精确文件hash、量化数值桥、纯学生无供体/无缓存/无外部教师依赖运行；净部署持久字节<=Fusion，峰值<=16GiB。只完成训练/导出，不宣称质量。
- Stop: 预检或导出失败只一次技术修复；不换loss/rank/层/预算。无正向产物不运行D04。
- Write set: docs/research/r37/d03/, scripts/r37/donor_migration/, tests/r37/test_donor_migration.py
- Review: required

### D04 — 纯K64双向实际增量评价
- Fusion、直接训练和供体撤除臂实际fresh/retention自由生成，严格同源/请求/运行时/greedy/ctx2048、原始译文与source-group paired corpus chrF++及95%CI，独立source事实核验；双向相对Fusion和直接训练非降、至少一方向分别+1；retention两方向不降且严重事实、截断/EOS、HOLD硬门槛。资源TG>=95%、PP耗时<=110%基准，峰值<=16GiB，部署字节<=Fusion。若只直接训练达标，独立记录，不归因供体；作为可选质量锚需明确未证明机制。
- Stop: 局部loss/供体开启表现不算；纯K64无优势→NO_GO，不再扫参。
- Write set: docs/research/r37/d04/
- Review: required

### A01 — 冻结共同研究锚点与可执行分支
- D04正向优先选供体撤除模型；D04无准入候选则保留exact Fusion作为研究锚（仍未正式合格），只有N01/L01各自正向且新的独立证据足以支持其机制才允许继续。直接训练若过质量门槛可作为明确标注的独立锚候选，不能冒充供体机制。固定唯一anchor、runtime、源组角色和预算，不能根据native200或held调整。N01/L01负向传播分别skip，不将D分支失败冒充N/L无效；全部无证据→终止。
- Stop: 所有前驱实际终态前不冻结；若只剩可恢复BLOCKED不进入；无独立机制则各分支skip。
- Write set: docs/research/r37/a01/
- Review: required

### L02 — 真实共享bank与学习状态替代
- 仅L01正向且A01准入；在固定唯一锚点上重核同状态/原ID映射和量化布局，无法迁移则skip。固定唯一共享bank/逻辑位置，不重复已有直接donor或增加访问。训练同参数/数据/更新的非共享单次/零donor对照，接收状态联合训练；实际运行48逻辑独立KV、Top8原生、off/identity/no-hook，物理删除或唯一存储alias必须经文件/loader证实。预先冻结资源（每臂<=64更新、<=1024序列、<=524288 token；总GPU<=90min且#27更严上限、一次技术修复）及fresh/retention角色。实际独立质量、净字节和PP/TG门槛；净字节必须低于锚点，不以增加逻辑访问或CPU备份冒充节省。
- Stop: 不成立→NO_GO，不换其他bank或重复旧Loop。
- Write set: docs/research/r37/l02/, scripts/r37/shared_transition/, tests/r37/test_shared_transition.py
- Review: required

### N02 — 源条件记忆与模型状态适配
- 仅N01正向且A01准入；同锚冻结当前输入source候选检索、可学习上下文门控、无命中/歧义拒绝、因果decode只访问源文和生成prefix；禁参考/未来目标、禁logit强制纠正。匹配no-memory、wrong/irrelevant-memory、等参数无检索神经特征控制，验证源事实和拒绝；固定一个注入位置与预算（每臂<=64更新、<=1024序列、<=524288 token；总GPU<=90min及#27更严上限）。报告所有table/index/adapter/runtime资产、峰值和PP/TG。实际fresh/retention双向门槛，独立证明相关记忆比匹配神经特征有增益；无可归因移除功能则仅作质量增强，不宣称压缩，净部署字节不得超Fusion未经授权。
- Stop: 无足够有效命中、错误记忆伤害保护、无质量增益或超预算→NO_GO；不扩大表/重扫门控。
- Write set: docs/research/r37/n02/, scripts/r37/context_memory/, tests/r37/test_context_memory.py
- Review: required

### C01 — 联合替代的组合决策与有界实际对照
- 所有前驱终态。只在真实正向独立L/N机制或预先提出且有具体因果证据的交互时允许组合；否则保留已正向单模块/迁移候选或0。独立L/N正向时同一anchor、实际相同evaluation与训练预算对比none/L/N/L+N；交互预注册、因果memory/访问计数、相同参数/访问控制、额外计算分开披露。不得把分别训练于不同anchor的adapter直接拼装当已验证。最多一个组合候选；GPU<=90min且#27更严限制、不得重复已匹配臂。双向与retention硬门槛、事实、资源及实际净字节（如宣称压缩须<anchor）。按质量优先、再净字节、TG/PP选至多一个可晋级模型，不使用held/native200调参数。
- Stop: 无增益不强制组合；可择已准入单模块，若无则NO_GO。
- Write set: docs/research/r37/c01/, scripts/r37/composition/, tests/r37/test_composition.py
- Review: required

### Q01 — 实际可部署产物与native200门槛
- 仅实际选中候选，精确物理包权重/sidecar/index/runtime/配置/hash，部署无donor，<=64/Top8/48逻辑，<=16GiB。保留相同fresh/retention与资源收据；EXP125 exact reuse guard（hash、runtime、panel、request、raw complete）逐臂复用原K128/Fusion。native200双向实际corpus chrF++>=39.069/21.135，无严重事实/EOS/截断回退、独立方向，不以平均抵消。报告真实PP/TG/KV/峰值/净bytes及计算访问。
- Stop: 任何门槛失败→研究NO_GO，保留Fusion；不改阈值/重复native200。
- Write set: docs/research/r37/q01/
- Review: required

### Q02 — #13独立正式双语资格
- 独立私密custodian控制及重叠承诺、两名合格盲化双语reviewer及独立adjudicator、实际protected matched candidate/K128自由生成，独立两方向chrF++下降<=1且无严重源事实、EOS/截断回退，原#1/#13合同与独立证据完成。单独授权与共享lease，不允许优化者访问私密控制答案。正式合格才允许命名合格Hy-MT3-CM-R并考虑K48；不自动K48/K32或发布。
- Stop: 缺独立控制/真实推理/资格/授权→BLOCKED_RESUMABLE；不伪造资格。
- Write set: docs/research/r37/q02/
- Review: required

### Z01 — 终态与增量经验归档
- 所有任务实际终态；继承A00非新Task，无RUNNING/READY/可恢复BLOCKED；各支路显式SKIPPED/NO_GO/DEFERRED，保留收据；append-only ledger从EXP296按实际发生，不把设计/单测冒充实验。记录候选物理/质量/成本、工具复用、未解决边界、产物生命周期，允许零候选。R37不是外部模型或B实施授权。
- Stop: 存在可恢复阻塞则不关闭；仅实际结案，不强行启动可选实验。
- Write set: docs/research/r37/z01/, docs/research/experience/hy-mt3-r27-r32.jsonl
- Review: required

## Designer adversarial findings and mitigations (not independent)

1. **P1 donor shortcut**: positive assisted loss may disappear; pure α=0 final >=25%, same direct K64 optimizer/data/params and actual export/free generation. Donor h must be current student state, teacher original weighted Top8; distinguish D and R. Extra training compute and scope require explicit approval.
2. **P1 terminal cascade**: D NO_GO need not falsify independent N/L; A01 terminal-only with exact one anchor; N/L only specific positive gate and fresh evidence, no stale re-run. C01 terminal-only selects zero/one, Z01 all actual terminal, resumable block not terminal.
3. **P1 memory leakage/false coverage**: lawful role separation, complete semantic units, direction and ambiguity coverage, wrong/irrelevant control and no target access. Coverage insufficient is not zero accuracy. Memory must demonstrate incremental actual task gain, only actual removed function+net bytes count as compression.
4. **P1 Loop false compression**: no extra logical visits, independent KV/router/norm, original-ID map/actual unique physical storage, equal-budget untied/zero-donor control. R35 negative prevents arbitrary sharing.
5. **P1 interaction confounds**: anchor/params/data/budget and actual cost fixed before results; no untested composition, actual free generation and source facts; choose useful subset/zero. No use of held/native for tuning.
6. **P1 resource/permission**: frozen #27 lease, per-batch caps, preflight actual GPU and current-state recompute before training, no forced GPU use, no new K80/K96 or K128 optimization, #13 separate authorization. No external teacher calls automatically.
7. **P2 evidence and process**: source AST/algebra fixture not real quality; original ledger immutable, separate append, native readback only after independent acceptance; disjoint worker paths and no broad history recreation. No CI pass claimed.

Self-review addressed 6 P1 and 1 P2 at design level; independent exact review required. Read-only source identity and graph/geometry fixtures passed; actual runtime/gradient/translation not executed.
