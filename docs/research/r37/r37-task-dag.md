# R37 Task DAG — Hy-MT3-CM-R

**Design delta freeze, pending targeted independent acceptance and ADS task admission.** Owner requested construct CM-R, A only; B paused. R36 remains terminal. This supersedes draft sequence as implementation plan, not historical results. A00 is inherited, never re-materialized. New design uses one terminal anchor barrier to allow independent evidence-backed memory/Loop even if donor withdrawal fails; not permission to recycle old recipes. No forced candidate.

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
- P1-01：N01资格筛选源组及语义标签仅用于预冻结候选的eligibility判定，标记已曝光，禁止训练门控/记忆、纳入共同fresh/retention或称为最终独立泛化。独立fit/calibration与eligibility分组，按共同合同数据/因果边界，所有源组和排除收据可追溯。
- Stop: 不足即NO_GO_COVERAGE；不降阈值、扩大原表或重试旧typed grammar。
- Write set: docs/research/r37/n01/, scripts/r37/memory_coverage.py, tests/r37/test_memory_coverage.py
- Review: required

### L01 — 参数复用候选及接收状态准入
- 复用EXP279/282/293、原生off/identity和独立KV工具。只提出一个有实际训练源支持的共享routed FFN bank/逻辑位置组合；需明确与R35直接donor/局部适配负结果的机制区别，基于同学生状态下功能重构及相应的非共享控制、零donor控制；相关/相似不足。
- 冻结逐逻辑层Attention/norm/router/独立KV、original-ID到共享bank的双向映射及量化布局；验证alias/删除可行性和真实物理净字节估算，48逻辑访问、47×8、不得偷增重复计算。共享的物理slot与每层原ID语义须明确；不能把新映射当原ID不变。
- P1-01/02：L01训练fit与机制screen分组、标记曝光，禁止screen反馈拟合或纳入共同fresh/retention；只在合法fit上确定一组bank和映射，预注册判定，不通过硬门槛不得复用。
- Stop: 缺少新功能替代依据、同输入证据或真实删除可行性即NO_GO；不做旧相邻层/重复L15–18/rank sweep。
- Write set: docs/research/r37/l01/
- Review: required

### D02 — 匹配供体撤除训练与数据合同
- 固定K64 Fusion exact SHA、K128及原权重身份、同一初始表示/桥、同一trainable参数、种子、训练源、正目标、optimizer、更新、源权重及方向预算。直接K64 α=0对照和训练期供体退火臂；可选共同local supervision必须两臂完全一致。仅alpha路径不同；D(h) stopgrad，严禁用教师自身轨迹代替当前学生状态。训练至少最后25%更新纯K64（α=0），含纯学生端点/zero-donor检查，提前冻结schedule；同时记录额外供体计算，不称等FLOPs。
- 合法训练每方向>=32、<=128独立源组；fresh>=32/dir，另retention>=16/dir；角色、许可、近重复/反向/变体、历史曝光、#13独立custodian不泄漏overlap承诺，native200/#13禁止训练。优先已有合法数据，不生成新批次；DeepSeek/Gemini须先核定具体许可及事实。每个方向源均权且报告实际token/梯度分布；完整prompt+response<=512、response<=384，不截断制造标签。每臂<=64更新、<=1024序列、<=524288 token、microbatch1、累积<=16；仅一次预算内技术修复。D03总GPU<=4h且每个租约以#27更严格限制、CPU重算/导出<=2h，实际磁盘峰值与>=15%管理目标及#27硬限。事前冻结容差/停止条件。
- P1-01：以R37-COMMON-CONTRACT-v1固定完整共同合同，固定32 fresh+16 retention/dir及至多2固定重复/arm；同时预先固定未来L/N组合可使用的共同fit/schedule/控制兼容条件，无权利不足不生成。D04、A01/L02/N02/C01严格继承。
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
- P1-01/P2：共同合同具体实例、所有臂逐臂exact复用/实际free generation与盲核；直接训练臂相对Fusion可独立PASS，即使供体不达增量门槛；供体相对Fusion和direct各自双向非降且各至少一方向+1。依实际收据分别标记，D04 PASS可为direct-only，但不证明供体。
- Stop: 局部loss/供体开启表现不算；纯K64无优势→NO_GO，不再扫参。
- Write set: docs/research/r37/d04/
- Review: required

### A01 — 冻结共同研究锚点与可执行分支
- 所有前驱实际终态后，以共同合同R37-COMMON-CONTRACT-v1为准。D04正向供体撤除臂与直接训练臂按各自硬门槛分别登记（直接臂相对Fusion通过即可，不归因供体；供体臂还须相对直接臂通过）。若多个均合格，按共同面板相对Fusion的最小方向delta降序、双向delta和降序、总部署bytes升序、TG降序、PP耗时升序、artifact SHA字典序选唯一锚；无合格D臂则原exact Fusion（研究锚、未合格）。N01/L01仅各自PASS且新证据可迁移到该锚才准入；各自负向、硬门槛失败或缺新依据→skip。若没有D合格候选也无任何分支准入，A01=NO_GO但记录锚及全部终态，C01可终态决策无候选。不得根据native200/held调参或新选假设。
- P1-01：强制引用/冻结R37-COMMON-CONTRACT-v1的具体实例和hash；若D02执行过，精确继承，不得另选源或阈值；若D02跳过，必须先冻结相同完整合同再发任何L02/N02/C01。N01/L01 eligibility与共同研究选择面板隔离，Q02 private独立；无合法数据按实际阻塞/NO_GO。
- Stop: 所有前驱实际终态前不冻结；若只剩可恢复BLOCKED不进入；无独立机制则各分支skip。
- Write set: docs/research/r37/a01/
- Review: required

### L02 — 真实共享bank与学习状态替代
- 仅L01正向且A01准入，引用R37-COMMON-CONTRACT-v1冻结实例。固定一个共享bank及两个（或已冻结的逻辑位置）映射：每逻辑层原始expert-ID↔物理slot的明确双向一一映射/必要重编号，验证无碰撞、选择偏置/Top8原始逻辑router权重归一化和尺度、gate/up/down量化布局及每层独立Attention/norm/router/KV。总唯一物理存储/训练自由度/逻辑访问/驻留分别计量，禁止loader、sidecar、CPU或重构隐藏完整副本。独立逻辑访问48、名义376 routed/token，实际计数；off/no-hook/identity仅指结构替换前的原anchor，tied零adapter不会恢复删除权重。对照限定：未改anchor（精确旧收据）、untied adapted（同初始化/训练数据/steps/optimizer、适配器容量及共同目标，实际trainable自由度与unique bytes不同则报告）、tied without learned receiving-state/zero-transfer（同物理tie和固定映射，no learned state；如需训练同共享参数预算/updates）、tied learned state（候选）。两种tied臂除接收状态适配外尽可能匹配；不宣称untied与tied总物理参数相同；实际纯模型导出、真实PP/TG/峰值、共同合同的相对锚和untied及tied-zero控制双向/retention非降、净bytes<anchor；相对tied-zero至少一方向+1且两方向不降。未证实学习接收状态边际收益，不声称learned Loop有效；可记录tie本身独立收益，需独立满足所有硬门槛且按C01单模块选择。总预算包含preflight/train/export/eval，按下文budget；只允许一组bank和一次范围内技术修复。
- Stop: 不成立→NO_GO，不换其他bank或重复旧Loop。
- Write set: docs/research/r37/l02/, scripts/r37/shared_transition/, tests/r37/test_shared_transition.py
- Review: required

### N02 — 源条件记忆与模型状态适配
- 仅N01正向且A01准入，引用R37-COMMON-CONTRACT-v1冻结实例。在同anchor上固定一个注入位置、完整source语义候选、只用合法fit训练context gate；因果decode只访问当前源文与已生成prefix。两个训练臂：contextual retrieval/gate候选 vs 等trainable参数（含门控/适配器）非检索神经特征控制，同数据/初始化可匹配部分/steps/optimizer/目标；任何预算/自由度差异披露。推理干预在同一memory-trained checkpoint上固定correct-retrieval、memory-off、wrong/irrelevant候选挑战；自然no-hit/ambiguous子组记录真实拒绝/使用计数并要求无强制输出，不额外训练或以人为错误挑战造成退化当收益。基准anchor可精确复用；候选对anchor、off及训练非检索控制均按共同gain/retention/事实/资源硬门槛；wrong/irrelevant仅测试拒绝和不伤害，严重错误接受0。禁参考/未来目标泄漏、禁logit强制纠正。全量table/index/adapter/runtime资产与calls/PP/TG/峰值记账。若未识别实际移除神经功能，仅标签QUALITY_AUGMENTATION，不称参数替代；只有一项预冻结实际移除功能与同一removal-without-memory/with-memory matched证据、无隐藏副本且实际净bytes或计算下降并硬门槛全过才可称记忆替代。该移除不是N02强制实验，若预算不足不做，后续C01仅在正向证据/范围及剩余预算可支持时准入；不能扩臂。
- Stop: 无足够有效命中、错误记忆伤害保护、无质量增益或超预算→NO_GO；不扩大表/重扫门控。
- Write set: docs/research/r37/n02/, scripts/r37/context_memory/, tests/r37/test_context_memory.py
- Review: required

### C01 — 联合替代的组合决策与有界实际对照
- 所有前驱实际终态，引用R37-COMMON-CONTRACT-v1同一实例。可组合仅当L02与N02各自完整PASS（含硬门槛及其独立收益），不接受gain-negative/interaction-only例外，不复活任何失败/不合法/超资源分支。否则只选已合格单模块或D锚候选或0。冻结共同anchor、相同fit组/role、schedule/目标/适配器容量与optimizer/steps、对照、推理请求、物理/compute成本；仅匹配真正兼容的旧none/L/N/L+N收据，不把不同fit或更新的同anchor适配器视为因果2×2。若缺兼容臂且在C01总预算内有既定独立授权才运行最少缺失臂；不够则保留合格单项、比较仅描述性且不宣称协同。最多一个组合候选；对最优合格单项（含D合格锚）两方向fresh/retention非降、所有硬保护/资源门槛，且至少一方向+1 chrF++，或真实净bytes严格下降（含全部附加资产），或同实际质量不降且TG>=105%或PP ms/token<=95%最佳单项（另一个速度指标非退化），才可进入最终候选池；仅速度提升不是参数替代。单项/组合先通过所有约束，按A01同一相对Fusion排序键确定最佳单项与最终至多一个候选；不因标签自动优先组合，允许符合增量门槛的组合因排序落后而不选。交互为条件于同一锚的L/N实际匹配比较，语料chrF交互描述量，非三路协同证明。若N仅质量增强，即使L物理节省也不声称N替代或三者联合替代已证；记忆替代需N02定义的真实移除匹配证据，如在C01追加须计入同一总预算、仅在独立授权且不破坏最小匹配2×2时，不得放宽控制。native200/#13不得参与选择或训练。
- Stop: 缺两个独立PASS不得组合；有合格单项则按固定排序选一项，无合格候选→NO_GO；BLOCKED_RESUMABLE保持非终态，不强制组合或重跑。
- Write set: docs/research/r37/c01/, scripts/r37/composition/, tests/r37/test_composition.py
- Review: required

### Q01 — 实际可部署产物与native200门槛
- 仅实际选中候选，精确物理包权重/sidecar/index/runtime/配置/hash，部署无donor，<=64/Top8/48逻辑，<=16GiB。保留相同fresh/retention与资源收据；EXP125 exact reuse guard（hash、runtime、panel、request、raw complete）逐臂复用原K128/Fusion。native200双向实际corpus chrF++>=39.069/21.135，无严重事实/EOS/截断回退、独立方向，不以平均抵消。报告真实PP/TG/KV/峰值/净bytes及计算访问。
- P2：只选C01一个实际候选；冻结native200每方向100源共200唯一+2固定重复/arm，至多3臂共606请求（含所有需新跑的K128/Fusion reference）；每臂EXP125 exact复用优先，不兼容按预算HOLD或单独审批，不新增训练/调参。
- Stop: 任何门槛失败→研究NO_GO，保留Fusion；不改阈值/重复native200。
- Write set: docs/research/r37/q01/
- Review: required

### Q02 — #13独立正式双语资格
- 独立私密custodian控制及重叠承诺、两名合格盲化双语reviewer及独立adjudicator、实际protected matched candidate/K128自由生成，独立两方向chrF++下降<=1且无严重源事实、EOS/截断回退，原#1/#13合同与独立证据完成。单独授权与共享lease，不允许优化者访问私密控制答案。正式合格才允许命名合格Hy-MT3-CM-R并考虑K48；不自动K48/K32或发布。
- P2：未取得#13私密独立资格或资源授权为BLOCKED_RESUMABLE，Q01 PASS不等于正式资格/发布。Q02单独授权前冻结独立protected panel数、重复数、reference/candidate实际总请求与CPU/GPU/SSD/时间上界及#27 lease（不要求公开控制内容）；没有此独立合约不派发。
- Stop: 缺独立控制/真实推理/资格/授权→BLOCKED_RESUMABLE；不伪造资格。
- Write set: docs/research/r37/q02/
- Review: required

### Z01 — 终态与增量经验归档
- 所有任务实际终态；继承A00非新Task，无RUNNING/READY/可恢复BLOCKED；各支路显式SKIPPED/NO_GO/DEFERRED，保留收据；append-only ledger从EXP296按实际发生，不把设计/单测冒充实验。记录候选物理/质量/成本、工具复用、未解决边界、产物生命周期，允许零候选。R37不是外部模型或B实施授权。
- P2：BLOCKED_TERMINAL仅明确不可恢复/Owner放弃且有实际理由和authority才能终态；普通BLOCKED_RESUMABLE永不计终态。未执行节点须显式SKIPPED/DEFERRED、NOT_RUN，不能模拟PASS；Q02缺独立资格不可结案为合格。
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

## Targeted delta — #30/7485255030 (P1-01/02/03, P2-01)

Retain all 14 nodes, 13 material tasks, 30 planning / 27 native edges, same scope and write sets. Earlier self-review is historical, not independent approval. Current acceptance/stop contracts above and shared contract below govern.

### R37-COMMON-CONTRACT-v1 (mandatory exact instance)

- **id**: R37-COMMON-CONTRACT-v1

- **freeze**: D02在D03前固定共享合同内容与hash；A01必须沿用D02的已冻结角色/请求/metric/预算；若D02跳过或无已冻结合同，A01在任何L02/N02/C01执行前建立等价合同并固定hash。不得用D输出改变共享合同、角色或阈值。每个JIT Task Pack引用精确合同及所在commit/blob，否则HOLD。N01/L01先于此仅在独立合法fit/eligibility数据上预检，不接触共同研究评价标签。

- **data**: 每方向训练独立源组32–128，合法train-only与源文/目标/来源许可/teacher身份可追溯；独立fit/calibration及机制筛选组不得跨角色。冻结fresh研究选择面板32/dir及单独retention16/dir（合计96唯一源），在任一分支输出前固定源组/请求/参考/metric/hash；所有N01 eligibility及L01机制筛选源组标记已曝光，禁止纳入训练和共同fresh/retention，N01筛选>=32/dir另有歧义/无关反例。禁止train、calibration、eligibility、fresh、retention、native200、#13之间源组/近重复/逆向/变体重叠；#13由独立custodian仅提供不重叠承诺，不打开私密内容。共同fresh/retention在D/L/N/C反复使用时只能称冻结研究选择/保护面板，不是独立最终泛化；所有输出禁作再训练、调参、选新机制/阈值。Q01 native200既有暴露研究门槛、Q02独立盲化protected正式资格保持不同角色。无足够合法源或合法权利时NO_GO或明确可恢复阻塞，不补造或默认再生成。Gemini/DeepSeek须核定具体产品许可、源义和事实才可训练。

- **causal**: 所有训练分支因果输入、无目标参考/未来target进入检索或状态；训练监督标签只用于loss、不得进入检索/teacher特征。源文/方向/phase仅由实际可用信息推导；禁止held输出训练。完整prompt+response<=512、response<=384（训练，不截断造标签）；共同推理同冻结ctx2048、统一greedy、max生成tokens预先固定且不得将生成限制误作质量提升；每方向源均权、报告实际tokens/梯度及微批累积；每臂<=64更新、<=1024消费序列、<=524288 tokens、microbatch1、accum<=16。精确源组、模型/量化/配置/运行时/请求/metric版本、种子、训练参数set、初始化/steps/optimizer与实测差异固定。

- **eval**: 共同fresh与retention分别每方向corpus chrF++、source-group paired bootstrap 95% CI（固定实现/seed/resamples，CI报告不冒充显著性）；对每个新增候选与锚/匹配控制实际自由生成、独立源事实盲核（来源、完整词义、实体、量/单位/角色、否定关系），无新增严重事实错误或实质退化、新截断、异常EOS、未决HOLD；retention每方向非降；生成完整性与实际质量均为硬门槛。研究gain：相对锚与适用匹配训练控制每方向delta>=0，且对每个该比较至少一方向delta>=1 chrF++；记忆错误挑战只评拒绝/鲁棒性，不是人为降级gain基线。质量恢复允许同样体积；真实物理共享/压缩独立准入可用两方向及retention不降且严格净物理bytes下降，不要求+1，但必须相对适用非共享训练控制与锚均不降；D04不放宽，Q01/Q02不变。所有研究筛选另须TG>=95%、PP ms/token<=110%锚，峰值<=16GiB，全部部署资产bytes<=Fusion；明确无容差放宽，实测同资源配置/重复协议；无可比证据不得晋级。每臂96唯一+至多2固定重复=98请求；每个原始或新臂都按EXP125逐臂exact reuse（模型、runtime、panel、request、metric、raw完整），兼容才复用，不兼容则在总预算内重新运行或HOLD，不重跑已匹配结果。

### Bounded execution accounting (P2)

每Task聚合全部新工作，含preflight、所有训练/控制/reference/重复/导出/评价、一次范围内技术修复；既有exact-compatible收据不计新请求。限制不是排队保证；预测无法在cap完成则HOLD，不截断控制或缩小质量门槛。每个GPU lease<=45min（或#27更严），CPU source-host lease<=30min（或#27更严）；分段checkpoint/终态释放，不抢占；CPU本地独立并行。CPU时长为新实际CPU stage累计墙钟，不与GPU时间重复计算，GPU stage中的CPU/SSD另实测。SSD按模型/optimizer/checkpoint/缓存/原始输出和中间导出真实峰值、执行前/过程/后实测；不得低于#27>=12GiB硬floor，15%可用空间为既有管理目标，缺空间HOLD；仅批准的白名单清理，保留模型/证据。不以aliyun-sg /tmp持久保存证据。

|Task|CPU min cap|GPU min cap|New free-generation request cap|
|---|---:|---:|---:|
|D01|30|0|0|
|N01|30|0|0|
|L01|30|0|0|
|D02|30|0|0|
|D03|120|240|0|
|D04|30|60|294|
|A01|30|0|0|
|L02|120|90|392|
|N02|120|90|490|
|C01|120|90|392|
|Q01|30|60|606|
|Z01|30|0|0|

Aggregate excluding separate Q02: CPU 720 min, GPU 630 min, new free-generation requests 2174. 独立#13合约另行冻结全部reference/candidate/重复请求数、训练0、实际CPU/GPU/SSD总上界与共享租约，非本设计预算授权；没有独立合同则BLOCKED_RESUMABLE。

C01最多4个新实际评价臂，memory removal证据若无已有兼容收据且增加第5臂则不做；N02同理。D03 preflight<=8实际短forward/backward/witness，不算自由生成质量，计入GPU/CPU时间；如需额外free-generation witness，必须从D04总数/时间预算提前冻结分配且不削减规定面板。L02/N02/C01的非生成preflight各<=8实际witness/Task；Q01只必要identity/resource preflight<=8，计入同一时间。

### Terminal and selection fixtures

- 18 named cases including direct-only, both eligible deterministic selection, blocked-resumable vs authorized blocked-terminal, candidate-free A01 skip closure, L/N hard/gain-negative exclusion, Q02 unresolved or terminal unqualified; two deterministic selection-key checks. Original topology and all hard gates unchanged. These are design fixtures, not actual task states or formal qualification. P1-03 interaction-only exception deliberately disabled; both independent PASS required for composition. No new DAG nodes, experiments, model weights, GPU, teacher calls or data preparation.
