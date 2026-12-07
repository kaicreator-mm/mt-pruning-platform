# R36 — 端到端质量恢复与训练驱动压缩

状态：**DESIGN_DELTA_FROZEN_PENDING_INDEPENDENT_REVIEW_AND_ADS_ADMISSION**（冻结供审核，不授权实施）。主 Issue #30，R35终态 commit 1cd369f34b184a25eefff522c6ca9ca9c5fc3ab5，receipt 20ae654a4fcb19b99da27c2c7b1e37faf7042028，EXP-001–294继承；基准 122d5cb1752bd9716774369e394e26e016a338c5。机器DAG `r36-task-dag.json` 为同一合同。

## Product / L1

先验证固定K64端到端恢复是否能取得双向真实质量收益；再条件式探索训练驱动压缩。允许零候选，不重复历史失败。 当前Fusion 37.110449/19.432519，距离硬门槛分别1.958551/1.702481。R35 L02 donor .688252/.704126 vs zero .528026/.515321；W02 decode .393337/.500340；N01 held matches 0/0；M01改善7.805%/5.377%未达10%。R34 Gate小样本正向未复制。R32 I36、I64/I65及R33 D03等历史恢复负证据优先继承；不宣称完整模型理解或序列目标一定成功。

R36核心改变：固定物理K64先用端到端任务结果判定恢复路线，不以局部重建误差作为唯一晋级依据；序列偏好是**待验证假设**（完整正确/错误译文、冻结reference margin），A01必须证明与历史不同，否则停止。保留Loop/Engram/FFN宽度及专家合并作为有条件结构研究，不做配置扫参。结构压缩是条件后继而非质量恢复硬依赖；不得修改#1/#13/#27硬约束。固定K64恢复阶段只要求不扩大净持久字节；压缩阶段要求真实净节省。

## L2 / 机器DAG

12节点/23依赖；ID唯一、依赖存在、拓扑无环已程序检查；各任务细节在JSON内。所有任务 WAIT_DESIGN_REVIEW，不是READY。失败或阻断后继明确skip，Z01为terminal-only收敛，H02默认deferred。C02/H02另行授权；不把闭环记录变成新增GPU任务。

|ID|优先级|依赖|工作|资源|
|---|---|---|---|---|
|A01|P0|—|历史反证与新机制准入|CPU_LOCAL|
|A02|P0|A01|训练源、教师与独立评价面板|CPU_LOCAL|
|A03|P0|A01|CPU训练部署桥准备与历史证据复用|CPU_LOCAL|
|B01|P0|A02,A03|端到端序列目标匹配训练合同|CPU_LOCAL|
|B02|P0|B01|一次真实匹配训练与精确导出|GPU_SHARED_LEASE|
|B03|P0|B02|真实自由生成与机制/质量判定|GPU_SHARED_LEASE|
|B04|P0|B03|native200完整匹配评价|GPU_SHARED_LEASE|
|H01|P0|B04|独立正式K64资格|CPU_LOCAL_OR_SEPARATELY_AUTHORIZED_GPU_SHARED_LEASE|
|C01|P1|A01|训练驱动结构压缩可行性设计|CPU_LOCAL|
|C02|P1|C01,H01|独立结构压缩准入与一次候选|CPU_LOCAL_THEN_GPU_SHARED_LEASE|
|H02|P2|H01|K48条件后继|CPU_LOCAL|
|Z01|P0|A01,A02,A03,B01,B02,B03,B04,H01,C01,C02,H02|终态、经验与方法论|CPU_LOCAL|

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

## 独立审核定向整改（优先于前述简述）

原独立裁决 [#30/7482839421](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7482839421) CHANGES_REQUESTED，0 P0 / 4 P1 / 2 P2。保留原架构及质量、容量、资源硬门槛。仅两设计文档变化；以下为设计者整改，非独立通过。机器JSON与下列具体合同共同冻结，任何冲突以本节及机器JSON的更新约束为准。

|问题|节点|整改|
|---|---|---|
|R36-P1-01|A01|历史公式/证据crosswalk，实际完整序列反证与旧目标区分、等价反例和可证伪预测；无新区别NO_GO。|
|R36-P1-02|A02|全历史角色/曝光/近重复、私密custody overlap收据、逐源完整正负翻译语义及盲化fresh/retention固定人数与事实类别。|
|R36-P1-03|A03/B01/B02|A03 CPU-only；B01冻结真实合约；B02阶段0 exact GPU预检收据→阶段1，冻结reference与表示、方向权重、累积、token/时间/磁盘/VRAM预算。|
|R36-P1-04|B03/B04/H01|fresh及独立保护/retention硬配对，corpus指标与CI、HOLD失败；#13私密控制资格与实际formal inference分离，缺证据BLOCKED。|
|R36-P2-01|Z01|所有11节点终态屏障，BLOCKED可恢复/终态区分，C01/A01负向和H02默认DEFERRED明确。|
|R36-P2-02|B03/B04/C01/C02|每臂EXP-125 exact reuse guard，合格K64/无压缩等预算对照及净bytes/完整运行成本，严格Loop/Engram/宽度/合并重开条件。|

### A01 历史反证与新机制准入

依赖：无；资源：CPU_LOCAL。

交付：复用EXP001–294、R34 synthesis及R35 terminal；对照既有CE、KD、首决策/学生前缀、源对比、局部状态恢复及所有序列级训练。输出recipe差异、先验负结果、可证伪假设和训练成本。。冻结历史配方crosswalk：ledger blob 9837b0f583890b0495dd06fa622eeb84cd00ea2c、R34 A02 synthesis、EXP-014/099/102/106/108/112/124/155/167/181/185/210/223/231/233/257/262/283；逐项原始公式及代码/收据身份、source-conditioned vs target-conditioned、response/suffix normalization、reference项、EOS、negative来源、replay、优化器及实际成本。列出完整序列目标相对旧suffix softplus与源对比等的数学差别及等长/同前缀反例；仅公式名/常数/长度或样本权重变化不足。

准入/验收：只有可证明未重复且有真实失败/教师证据的序列偏好目标才准入；选择一个机制，不凭推测判定全局机制。。必须在合法train-only实际自由生成错误上找到经源文核验的正确/错误完整译文，且whole-path相对分数暴露旧目标未解释的明确失败（记录至少一个可复查正例与一个等价/反例，固定方向、对照、预测）；预先声明相对同CE与冻结reference的可证伪增量预测，包括在独立fresh自由生成上的改善而非仅teacher forcing。无此证据NO_GO，不将偏好目标提前判正。A01只读复用证据，不重跑历史或GPU；A02需再验证实际配对。

停止：同机制同数据预算已失败且无新依据，或无法提出新假设→R36主路线NO_GO，不另扫参。

### A02 训练源、教师与独立评价面板

依赖：A01；资源：CPU_LOCAL。

交付：现有许可明确的数据及已缓存K128/Fusion同源候选；源组去重并排除历史dev、native200、#13保护；冻结训练候选、fresh dev、保护面板和原始源事实、EOS、来源/许可。。版本化source-group role/exposure manifest记录历史fit/replay/calibration/dev/held/outcome/retention/diagnostic/protected和逆向、改写、双语变体；所有历史曝光排除fresh，优化仅原合法train-only且明确理由，历史held/保护不得转角色。精确/规范化/近重复跨source、target及互逆组，继承库存并记录未知覆盖；未知来源不准入。#13 custodian以不泄露内容的overlap承诺/收据核定，优化者与scorer不得取得保护内容。单对同合法source+context，完整正译文经独立于生成的双语源事实审核，负译文确有重大错误，记录生成/标签/模型/上下文/EOS/长度/许可及全部旁支事实。

准入/验收：训练64–128源组/方向以内（不少于32个可验证正确/错误配对/方向，否则NO_GO）；fresh dev至少32源组/方向；正确译文须经源文事实核查，教师不自动等于真值；固定评审规则、盲化、明确历史暴露。。固定每方向64–128训练源组上限范围，其中至少32个不同源组的已验证配对（每组最多一对）；不足32则NO_GO。fresh每方向至少32从未曝光源组，另独立冻结retention/protection每方向至少16个源组（不得与train/fresh重叠，历史retention允许仅评价并标注暴露；#13另行私密正式面板），预定事实类别、非空覆盖与盲化身份。两种合法译法不作为偏好负例；HOLD/不确定正例排除；截断负例仅在确认重大事实遗漏且单列截断混杂、非仅长度差异时可用，禁止通过裁切制造错误；正例必须完整EOS。记录真实方向计数、去重、排除原因、review provenance与hash，未证实合法/角色/源事实则排除；面板及隐含控制答案不参与训练、A01选择或参数选择。

停止：没有合法、无泄漏的真实偏好配对或独立fresh panel不启动训练；不可临时使用评价数据。

### A03 CPU训练部署桥准备与历史证据复用

依赖：A01；资源：CPU_LOCAL。

交付：仅CPU准备：复用EXP-226/228/281已验证stored/overlay量化桥及NF4相关限制，核对Fusion/K128身份、运行时/tokenizer、reference representation候选、现有工具和单测；规划缓存、数据长度、SSD、VRAM、时间。禁止在B01冻结前GPU前向/反向或生成实际reference cache。

准入/验收：明确拟采用的初始表示及已有效桥接的适用范围；CPU语法/单测/历史证据合格，实际合约特定GPU预检留B02首阶段。禁止把历史桥证据等同新合约资格。

停止：无可信训练/导出路径则BLOCKED；不换硬件或扩预算；CPU-only。

### B01 端到端序列目标匹配训练合同

依赖：A02, A03；资源：CPU_LOCAL。

交付：固定K64 Fusion结构、Top8和容量。由完整真实正确/错误译文构造response-token平均logprob偏好margin（冻结Fusion reference）；比较未训练Fusion、匹配CE、CE+序列偏好三臂；同源、正目标、初始化、rank/更新数及顺序；偏好目标须不同于历史首决策/源对比，记录额外负序列计算；另以实际tokens/耗时报告不冒充等FLOPs。。冻结精确训练manifest、正负response ID与prompt ID、mask/EOS、dtype、长度归一化denominator、reference全序列分数及cache identity、student初始表示；优先同一表示，若刻意不同，需先桥接并明确不等价边界。冻结方向等权、方向内source等权，固定相同正例/回放、顺序、seed、累积、microbatch、更新数和实际token schedule；选64–128源组/方向、每方向至少32不同配对，以实际样本数分配≤64次更新且每对至少一次消费（可用每步串行微批累积），两臂正例/回放完全一致；超预算则不准入。

准入/验收：固定CE归一化、reference差值、loss权重、长度/EOS、最大更新≤64/臂、预算、单一评估和提前停止；每方向至少32对；预先检查事实错误类型和长度偏好混杂；不训练错误译文为正标签。。硬上限：完整prompt+response≤512 tokens/序列、response≤384 tokens（超长完整源组排除，禁止截断训练）；训练源组总≤256，每臂≤64更新、≤1024实际序列前向/反向消费（含正/负/replay重复）、≤524288序列token，microbatch=1，累积≤16序列/更新，固定方向配额/权重；冻结offline reference评分token/时间/磁盘上限，reference与学生不得同时驻留；B02总GPU墙钟≤4小时（含预检、reference、两臂训练；按#27 lease实际合法上限取小，分段必须有可恢复checkpoint并记录累计时间）；导出CPU另冻结时间≤2小时；实际磁盘峰值预测含两臂export/cache/checkpoint及临时文件，保留≥15%可用空间管理目标，不低于#27硬限制，不足则不准入。B01实际预算可更严不可放大。冻结参考score重算一致性容差与零更新等价、最坏长度预检、VRAM/系统RAM/磁盘/lease停止阈值；对比仅匹配更新下新增目标效果，额外负序列算力显式报告，不主张等FLOP优势。

停止：独立设计准入未完成或数据/预算无法匹配则BLOCKED；不根据held结果选择loss/参数。

### B02 一次真实匹配训练与精确导出

依赖：B01；资源：GPU_SHARED_LEASE。

交付：阶段0：仅在B01精确合同及ADS Task授权后获取#27共享lease，实际参考缓存与学生初始表示按冻结token/mask/denominator/dtype验完整正负score与零更新等价；不同表示须通过预先固定桥接并披露。实际最大可接受长度/累积配置包含负序列的梯度、峰值VRAM/RAM、cache/SSD与时间实测，实际量化导出桥。阶段0精确PASS收据是阶段1唯一准入。阶段1：两训练臂顺序运行，冻结底座，只变预定adapter；检查真实更新、finite、源组/梯度/损失、peak、checkpoint；实际量化合并/导出，两臂均校验未改张量及参数来源。

准入/验收：每臂≤64更新，≤16GiB，固定上下文和训练预算；实际模型可加载，量化桥及物理hash通过，净持久文件≤Fusion（若需额外字节则停止并另行Owner批准）。。预检、两臂累计实际序列/token/update/time与磁盘峰值均符合B01冻结预算及#27；实际GPU resident/reserved峰值≤16GiB且无OOM/nonfinite，完整参考缓存身份、冻结schedule实际消费和零更新对照复核；桥不合格或预检无PASS严禁optimizer正式训练。

停止：不得盲目扩样、扩rank或反复调参；失效臂保留证据，不把其失败当成另一臂获胜。。阶段0失败仅一次原预算内技术修复；不得更改目标/样本/预算，否则新合同另审。

### B03 真实自由生成与机制/质量判定

依赖：B02；资源：GPU_SHARED_LEASE。

交付：Fusion、CE、偏好臂同prompt/greedy/ctx2048 fresh双向自由生成，配对chrF++/原始译文/盲化事实检查/截断/EOS/PP/TG/峰值/物理字节。。必须同时消费A02冻结fresh和独立retention/protection面板（每方向分别≥32/16源组且实际非空类别覆盖），所有臂精确模型/运行时/请求/seed/重复身份、输出完整性及盲化源事实审查。采用EXP-125 exact reuse guard逐臂检查物理hash+runtime+panel+request及完整raw receipts；完全匹配才复用，缺失仅运行缺失臂。

准入/验收：每个候选相对Fusion双向非降且至少一向+1 chrF++，无实质严重事实回退/新截断；偏好机制额外要求相对CE双向非降且至少一向+1；报告配对区间、最差方向、同源错误迁移，CE可成为质量候选但不证明机制。decode≥95%、prefill耗时≤110%、峰值≤16GiB。。冻结chrF++实现/version/tokenization及corpus-level估计（配对source-group bootstrap corpus chrF++差的95% CI，不用句分均值代替）；fresh与retention分开报告，不用平均抵消。源事实rubric含主体/关系/否定/数量单位日期/实体/完整性，逐源paired严重错误：baseline正确而候选新增重大错误、额外截断/丢EOS任一即失败，原严重错误不得恶化，未决HOLD/缺失审查阻断；按两方向各自实际计数及全覆盖核验。候选需fresh双向不降至少一向+1，retention双向不降且事实硬门槛；偏好相对CE未过机制门槛但相对Fusion通过可作为任务候选，明确机制未证实；CE亦可作为任务候选，最多一臂晋级，预定tie规则不变。

停止：未过则NO_GO；局部loss或训练集改善不是晋级；只选最多一个候选，tie先较差方向收益再净成本，未达不能放宽。

### B04 native200完整匹配评价

依赖：B03；资源：GPU_SHARED_LEASE。

交付：仅B03准入候选，固定原native200 200源、K128/Fusion历史原始请求身份，实际完整自由生成与配对、语义保护及资源。。绑定与B03同一exact候选及incumbent；完整native200匹配请求，同时验证B03独立retention/protection原始配对收据完整及相同候选/运行时/面板，若缺失或身份变化则重新依法准入运行缺失臂，不借用不同候选。EXP-125 exact reuse guard逐臂同B03。

准入/验收：zh→my≥39.069、my→zh≥21.135，各自独立，严重事实无实质回退、无新截断，资源继承。。原两方向绝对门槛与B03独立保护事实/EOS/截断/HOLD规则同时满足；native200为已曝光研究集，不替代#13；同一corpus metric及配对CI。

停止：未过保留研究结果/现任Fusion，不继续扫参。

### H01 独立正式K64资格

依赖：B04；资源：CPU_LOCAL_OR_SEPARATELY_AUTHORIZED_GPU_SHARED_LEASE。

交付：先核对#13私密control及custody/overlap承诺、两个合格盲化双语reviewer与独立adjudicator的逐方向资格及精确收据；#13准备合格不等于候选正式资格。再消费单独Owner/ADS/#27授权的protected matched-source实际候选与冻结K128正式自由生成及盲化双语裁决（若已有完整exact receipts则CPU核验，无需重复），绑定model/runtime/prompt/panel/repeats身份；scorer/优化者不得访问私密控制答案。

准入/验收：两方向相对冻结K128各自corpus chrF++下降≤1.0绝对分，无实质严重语义/数字实体/否定关系/截断回退，原#1/#13正式合同全通过，独立资格/私密custody/实际formal evidence完整，P0/P1=0；Owner/ADS许可才更换正式候选。native200不能替代。

停止：缺任一custody、控制、资格、独立裁决或实际formal inference receipt则BLOCKED（可恢复须独立授权新尝试）；保留Fusion未正式合格，不开始C02/H02。

### C01 训练驱动结构压缩可行性设计

依赖：A01；资源：CPU_LOCAL。

交付：仅CPU设计：从R35 prefill/decode差距、L/W/M/N负证据分析训练前/中适配而非先固定结构再补偿；最多选一个不同假设（例如按decode任务梯度选择通道后共同恢复）；预算和原始权重/量化对齐、净bytes、可证伪对照。Loop/Engram保留重开条件：可学习跨轮状态相对单次控制实益/有可迁移语义覆盖与净节省，不重跑R35。

准入/验收：给出至少一个不同于R35固定宽度/共享/对齐的实证依据及端到端训练可行性，允许零；不自动批准结构变更。。Loop须有跨轮可学习状态相对匹配单次控制实际增量和物理节省依据，额外访问不算节省；Engram须有语义覆盖、消歧/拒绝及可归因移除功能，不以外部纠错代替；宽度/合并须不同于R35且能真实部署。A01 NO_GO时本轮C01明确SKIPPED，不单独重启旧路线。

停止：只有旧负证据或几何/代理收益则NO_GO；不扩展研究平台。

### C02 独立结构压缩准入与一次候选

依赖：C01, H01；资源：CPU_LOCAL_THEN_GPU_SHARED_LEASE。

交付：仅H01合格及C01正向；另冻精确合同与Owner/ADS批准后生成最多一个保持48逻辑层、每层≤64、Top8参考的物理候选，匹配等预算无压缩训练控制。。精确命名H01 qualified K64 baseline和同训练预算不压缩控制，实际净bytes包含sidecar/adapter/index/runtime资产，PP/TG/峰值/KV/逻辑物理层/访问次数，Top8参考与变更执行分开；任何超原结构或Top8范围需额外Owner授权。

准入/验收：实际净bytes低于合格K64；fresh自由生成双向不降、无严重退化、资源通过；再native200原绝对门槛与独立#13，不继承资格。。相对合格K64及等预算未压缩控制两方向真实自由生成分别验证，净持久bytes确减，完整成本及原绝对质量/独立资格均通过；不继承资格、不以局部代理判部署。

停止：本R36冻结不直接授权C02实施；不得提前K48或扩充专家，无收益即关。

### H02 K48条件后继

依赖：H01；资源：CPU_LOCAL。

交付：仅正式K64达标后另冻K48计划，K32再依赖K48。

准入/验收：原#1/#13及独立Owner/ADS准入。

停止：本轮不自动执行。

### Z01 终态、经验与方法论

依赖：A01, A02, A03, B01, B02, B03, B04, H01, C01, C02, H02；资源：CPU_LOCAL。

交付：所有分支以COMPLETE/NO_GO/BLOCKED/SKIPPED/DEFERRED终态汇总；同步经验ledger、实际证据链接、未解决假设、可复用工具及产物生命周期；结果可零候选。

准入/验收：保留EXP001–294不改；新证据编号从EXP-295起按实际发生分配；设计记录不冒充实验；无遗留running或伪造资格。。所有其他节点（含C01）均实际终态且无RUNNING/READY/可恢复BLOCKED；可恢复BLOCKED不是终态，只有明确记录本轮终止的BLOCKED_TERMINAL方可收敛；条件skip/defer需所有相关前驱终态且原因明确；H02默认DEFERRED，A01 NO_GO关闭全部本轮分支并逐节点终态。

停止：只对已有证据结案，不强行启动可选任务。

本轮不执行任何训练、GPU、候选晋级或ADS实施授权；六项仅需一次定向独立增量审核。设计新数值上限（512/384 tokens、每方向保护16、训练累计token/时间）为保守初始边界而非已验证资源能力；不足即阻断，独立审查可提出调整但不自动扩大。
