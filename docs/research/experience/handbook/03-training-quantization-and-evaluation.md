# 03 数据、受控训练、量化桥与真实任务评价

本章区分已测实践和未来实验建议。来源 HIST-007/011/012/015–017、EXP-005–007/010/014–018，以及 [R30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/28#issuecomment-7335894995)、[R31](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29)、[R32](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30)。

## 1. 数据与目标分离

原始能力恢复、真实任务纠错、领域增强是三类不同目标。原始模型输出有助于保持行为，却可能有事实错误；人类参考或多外部教师一致也不保证源文正确。用同一源文比较教师来源时，应固定数据、筛查、模型起点、优化器、训练预算和导出。若同时改变这些因素，只能报告混合结果。

最小记录：sample/group/article ID，source/target哈希及许可，来源teacher/revision，prompt token IDs、response_start、EOS，真实生成协议，split、资格状态及源文审核理由。对训练、校准、开发、独立测试按来源分组，尽量防止规范化文本和近重复；不把开发集译文直接变成训练目标。识别数字、单位、日期、实体、否定、主体、遗漏、语言/字符、重复循环。HOLD不当正例；NO_CLEAR_TARGET_ERROR不是人工金标。R31 18条风险候选5 PASS_SCOPED/9 HOLD/4 REJECT，不能用此比例估计整个池。

## 2. 小规模匹配训练合同

优先一次真实forward/backward检验硬件可行性；同起点对照：
- 相同目标序列、样本顺序、随机种子、batch、step、优化器状态、LR、梯度裁剪、训练精度与导出精度。
- 如比较教师来源，则保持source匹配但允许target token数不同，显式记录差异；如比较loss机制，目标序列必须完全相同。
- 训练/冻结参数清单，zero_grad每步清理，finite grad、preclip norm、实际参数增量、显存 allocated/reserved、检查点重载。
- 记录真实方向token数，不以样本数平衡代表token权重平衡。方向均值损失的token系数与梯度大小不同，不混淆。

R31 s250：500/500行实际中译缅输出80259 tokens、缅译中10773 tokens，equal direction token mean使短方向平均每token系数约7.45倍（不是实测梯度比），全部250 preclip>1。native200原K64 31.393/17.438，s250 30.920/19.519。不能归因于外部教师或单一方向权重；历史s214更好，训练器旧缺zero_grad、LR、更新幅度和数据不同，不复刻缺陷。停自动step251。[R31分析](https://github.com/kaicreator-mm/mt-pruning-platform/issues/29#issuecomment-7419315903)。

## 3. 训练与量化部署桥

非标准MoE packed 3D权重不能假设常规Linear4bit会覆盖。先查真实专家权重、构建量化模块、inventory与梯度，硬件支持（sm70 FP16）实测；K96历史实际13536 routed NF4、10076160 adapter参数、12步peak reserved15728MiB，说明特定训练可行但余量有限。K64后来反传、检查点和MP部署已跑通。不能用名义4bit估算真实占用。

R30 8-step低LR的关键失败：训练增量relative RMS约.018%，全Q4重新量化相对对照差.99–1.04%，约55倍RMS、更新方向cos .02。说明微小更新可能被量化差异淹没。比较时要分离：
    Δ_train = W_tuned_FP - W_base_FP
    Δ_deploy = dequant(Q(W_tuned_FP)) - dequant(Q(W_base_FP))
检查范数、方向cos、实际target codes及非目标tensor不变；保留适配目标为更高精度时，用同一MP base作对照。不要凭checkpoint NLL或合并成功认定部署有效。[R30 quantization](https://github.com/kaicreator-mm/mt-pruning-platform/issues/28#issuecomment-7317732173)。

历史s214采用Attention与Shared FFN LoRA、425 ALT原教师序列、混合精度；wide dev600原始Q4→s214 MP中→缅31.531→36.787、缅→中16.652→18.508，六方向截断18→3。Q4/MP不同，不能当作严格单因素训练效应。R31/R32另有MP对照。R30普通router LoRA、继续增加epoch、K96迁移没有明确额外收益。保留历史模型、数据和实际精度指纹，不能把历史最佳checkpoint默认当任意新实验起点。[R30收官](https://github.com/kaicreator-mm/mt-pruning-platform/issues/28#issuecomment-7335894995)。

## 4. 实际生成轨迹与语义边界训练

常规teacher-forcing观察的是给定历史正确前缀时的预测，部署学生使用自己的前缀。需要真实rollout，定位确实错误而非所有不同token。
1. 选独立训练来源（不使用开发/正式保护集），学生自由生成，记录 raw token和finish。
2. 教师/学生沿相同学生前缀重新推理，先核对 replay argmax一致性。R32实际323位置，311学生生成token中308一致，3不一致（运行配置差异保留）。
3. 查源文确定首个目标事实错误，定位实际 tokenizer token边界；byte-level token可能不是完整Unicode字符，不能硬切UTF8。
4. 教师分别在错误前、后接管续写，按完整prefix+suffix判断，不只检查新生成suffix；含已提交错误的前缀不能直接作正确目标。
5. 若前缀本身语义正确、续写完整且源文支持，才作为候选恢复序列。否则HOLD或用clean-prompt对照。保留不含错误的回放样本，控制遗忘。

R32第一波12训练源，zh-my首次历史token偏离前/后KL .041024/.437193，my-zh 2.757677/2.318308；不证明因果。6条已知错误（数字、日期、实体）错误片段前接管6/6目标事实恢复，后0/6；追加式生成不能擦除已发token，这是结构约束，不是普适纠错率。部分更早错误仍存在。第二波24条新来源，26真实请求23EOS/1真实循环，筛7目标错误、1clean control、6无明确目标错误、10HOLD。实际续写8条，7目标事实恢复，1循环对照EOS；其中2条为空prefix、6条非空。两例较早地名表达问题不纳入候选，不能据此泛化整体质量。

当前新实验（优化器阶段已完成，部署评价进行中，不是有效性结论）：在同一8条经builder核定的纠正目标、4回放、4留出上，比较uniform CE与语义span三倍权重CE，保持相同12步、seed、base及MP部署。权重仅对应目标正确片段，按方向实际加权token分母归一化：

    L = 1/2 * Σ_d [ Σ_{i∈d} w_i CE_i / Σ_{i∈d} w_i ]
    uniform: w_i=1
    focused: w_i=3 for verified target span, otherwise 1

权重3、rank8、LR5e-5、12步是Hy-MT3本次试验选择，不是普适推荐；不把低NLL当晋级，完成同native200配对评价才判断是否扩大。新候选的builder筛查不是独立人工金标。

实际优化器终态（EXP-020）：两臂均12/12步、672 adapter tensor更新，峰值reserved 12920/12922MiB；同4条历史留出，base NLL zh-my/my-zh .2328882/1.2138574，uniform CE .2323473/1.1091935，span-weighted CE .2306786/1.1108536，差异很小且方向不同。检查点已重载，冻结参数检查通过。已进入CPU合并/混合精度导出，尚无native200翻译质量终态。保持对照、实际语义和资源评价，不据此提高训练预算。


### 4.1 恢复目标、有限迁移与整体能力必须分别评价

对于错误驱动训练，仅有整体 chrF++ 或 teacher-forced NLL 不能确定模型是否学会了目标能力。建议分别保留三类实际自由生成结果：

| 范围 | 回答的问题 | 限制 |
|---|---|---|
| 训练目标原样本 | 已明确错误能否被修复，训练目标是否可学 | 拟合证据，不是泛化 |
| 本轮训练/留出均未使用的同类错误来源（按文章/会话等组隔离） | 修复能否迁移到未拟合输入 | 历史研究来源仍可能参与过以前的选择，不能称正式独立测试 |
| 冻结整体开发集与后续正式保护集 | 目标恢复是否损伤其他能力、总体资源和语义门槛 | 开发集反复使用不能代替最终独立测试 |

以真实源文确定目标事实（数值、单位、主体、日期、否定、实体、完整性等），不能只匹配译文字符串；同义表达可能正确，正确数字出现在错误语境也可能错误。完整生成评价应检查目标事实、其他事实退化及 finish/repetition。复用同模型/同输入/同协议的历史原始输出，不为加入新评价组重跑原始基线。若协议不一致则不作严格单因素归因。

另外，语义片段权重的影响取决于实际 Token 数及每批归一化，而非名义倍数。对某方向某批的 N 个目标 token，其中 f 个被赋权 w，原始目标片段系数总量 f/N，加权后 w*f/(N+(w-1)*f)。应报告实际逐步系数占比及其平均，另报全局 pooled token exposure fraction（两者不一定相同）；系数占比不是测得的梯度贡献。对各组相同 batch/order 的 pre-update loss、focus CE、梯度裁剪与真实部署分别解释。

R32 本轮新增 [boundary-fact-probe.py](https://github.com/kaicreator-mm/mt-pruning-platform/blob/32eebc0840e0ea88e77ab0eb1f9bca7a3318be2d/scripts/r32-recovery/boundary-fact-probe.py)：计划 8 已训练目标、6 fit-disjoint 历史错误样本，复用两批原 K64 自由生成 journal，对两新模型各14个唯一请求及2个重复（合计32），另行输出训练日志对齐和真实系数占比分析。2026-12-05 已实际准备14条诊断样本，核对两组12步完整日志和训练计划，得到 EXP-021。两组混合精度模型均已导出（11294002976 bytes、430 unchanged、336 F16 targets；普通CE LoRA RMS .000472235，加权CE .000470019），native200实际开始05:06:26Z。32次补充自由生成任务已条件式提交，在native200完成且释放共享GPU后执行；尚无任务质量终态。

实际系数与训练损失分析（两方向各自归一化，最后一轮pre-update数据）：

| 指标 | zh-my CE | zh-my weighted | my-zh CE | my-zh weighted |
|---|---:|---:|---:|---:|
| 全部token暴露次数（两组相同） |3152|3152|464|464|
| focus token暴露次数 |348|348|32|32|
| 每步归一化focus系数占比均值 |.115895|.276157|.072213|.186660|
| 最后一轮focus CE |.601470|.562507|4.456311|3.718510|
| 最后一轮全响应CE |.211426|.213556|1.074510|1.034566|

两组preclip梯度范数中位数1.170367/1.790661，12/12步均触发clip=1；因此权重不是实际更新幅度的等比例乘数。全局pooled占比（普通/加权）zh-my .110406/.271310、my-zh .068966/.181818，与每步平均不同。记录实际系数、训练loss和clip可以诊断目标是否被优化，但仍需真实生成及语义验证。新实验日志摘要 aee42dfa6e99be870a38c345bf46f898103484134a430043dc0dd57d78424e18；诊断计划400612806bbc76ca6a3e469a4c9a8f7903d62cd4922f41b383f64b8df8d5729a。原Gateway任务槽阻塞已经解除（不取消其他任务），不重复原训练或基线。

### 4.2 实际负结果：先确认目标可学性，再讨论迁移（EXP-022）

2026-12-05，两组相同纠正数据、12步、同MP精度的实际任务评价已经完成。404 native200 请求、32目标事实诊断请求，原始模型身份、唯一样本及重复token一致性已核对。

| 指标 | uniform CE | span-weighted CE |
|---|---:|---:|
| zh-my chrF++ |31.896266|31.930816|
| my-zh chrF++ |17.364871|17.100492|
| 截断总数 |11|11|
| 已训练目标事实完整恢复 |0/8|0/8|
| fit-disjoint非循环指定错误恢复 |1/5|1/5|
| fit-disjoint真实循环控制恢复核心事实且EOS |1/1|1/1|

按方向配对逐句均值差+.081029/+.167054，bootstrap95%区间[-.620396,.868340]/[-.314458,.655265]，不是corpus差值置信区间；未证明定向加权提高整体质量。截断交换2修复2新增，需逐例检查，不能只看总数。真实输出中的104500→1000000、铅仍为钢铁且新增微克→毫克、189→61、66→60、360仍为320、18世纪仍为19世纪，说明loss下降未转化为目标事实完整恢复。两组共同恢复未拟合的星期四（仍遗漏刀伤信息）和真实循环控制，不能归因于加权或当作全文正确。8/8训练目标未恢复，先停当前权重/步数扩大，不宣称所有定向CE无效。

下一步由实际失败反推关键决策位置，而非先增加样本/预算。已提交三模型corrected-path margin probe（base/CE/weighted，同MP、同固定prefix、no-hook），8目标95位置，核对正确token的logp、rank和target minus top logit；在自由生成首次token分歧时另外记录实际竞争token，避免将后续给定正确前缀的高概率误认为学生已走到该位置。若正确目标仍显著落后，应根据实际证据区分更新幅度、目标位置、上游错误及训练部署桥。first divergence可能是正常改写，不等同语义错误；probe使用共同partial-offload与分块设置，区别于native all-GPU free generation，不能宣称直接因果。不得仅凭局部概率提高就部署。该probe已实际启动，尚无结果，不开展额外优化器步骤。

证据：native200 3f9e5b9d1418413cff167f60e7ddefdab54c1853e5530085ebcff9b755516f1a；配对分析 8d6db827b2f041dacde68fb01e620f06c39493cb58881697691ee69532ea8f94；14样本诊断 d8a6810322c34ef243ca7f317c4dabc0bc7c81d4b936b7f78cfa13e50dad30d9；新margin plan98506c50b00d52bdea261408ff2c51678216fc77a475a84803a103cc1ed6b6c3。原始记录见[R32 #30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30)。

### 4.3 目标路径决策差距与多分词路径（EXP-023）

实际三K64 MP模型无hook fixed-prefix probe完成，8训练目标、24原始trace文件、95个位置。逐样本原始自由生成与确切目标token对齐，采用同一partial-offload探针；不是直接复现all-GPU native部署计算图。目标token margin = logit(target) - max_j logit(j)，rank=1+高于target的logit数量；NLL取相同给定正确prefix的目标概率。对于free-generation首次token分歧，同时记录当时实际竞争token及其与probe argmax是否一致。切勿从corrected-prefix的后续高概率推出学生实际能走到这些位置。

|方向|focus positions|base NLL/rank1数|CE NLL/rank1数|weighted NLL/rank1数|
|---|---:|---:|---:|---:|
|zh-my|87|.671634/70|.611519/71|.602135/73|
|my-zh|8|4.717678/2|4.223157/2|3.759787/2|

三模型的八条首次分歧位置完全一致，正确目标token均未成为top1。首次分歧margin均值 -5.334153/-4.899588/-4.561745。实际竞争token复现8/8、7/8、7/8，明确保留两个运行时replay不一致。189的rank392→289→262、margin -10.2327→-8.2248→-7.5660；单token360 rank590→428→312、margin -9.7084→-9.0774→-8.3627；66 margin -2.6652→-2.0831→-1.8104；18与19的margin -1.0726→-1.2722→-1.3412反而变差。当前更新确实改善若干目标概率，但不能说已恢复正确生成决策。

真正的语义错误不是某一个token的不同。实际360目标使用单token，错误输出320由3/2/0三个token组成，首个3也是合法360路径前缀；缅语首差异还可能落在未完整解码的UTF8字节片段。用源文确定完整语义，允许多种合法分词或同义改写。对于数字，可枚举ASCII数字串的所有存在于词表的数字only切分，在相同前缀、相同非数字后缀token下计算每条路径sum(logp)，再对明确互异的候选路径logsumexp。此结果只是所枚举路径的部分概率质量，不能称数字语义的全概率：跨数字边界合并token、空格、其他数字形式或合法改写仍可能存在。

已实际准备4例(189 vs 1/61,66 vs 6/60,360 vs 320,18 vs 19)共24条显式路径并提交K128 Q4和三K64 MP探针。需检验共享prefix计算一致性、每条路径完整性及对照结果后再决定是否需要更强更新或语义路径级目标，不预先认定新方法有效。教师与学生精度混杂仍须保留。14样本逐项builder源文评价已保存，非正式人工金标。

证据：margin result 6fa8aa8b45245d262dbe62f84189b0765b61a0ddfb02c8de5c4feb9cd2865f9b；source fact review 7e782b9a9881d37eac2b5d5f57e90617b214949c52101b872ac901264f46f4ca；numeric-path plan 9e14407870c9d0c00bcc17e5e77a6597a8da663c393d8b2710dc6b77d2893b5d。

## 5. 真实质量、指标与解码

每项报告实际自由生成，固定原始模型/精度/协议/manifest。原始metric较高为好时 delta=candidate−baseline，允许下降g则delta≥−g，且必须完整覆盖所有方向/ID。历史错误符号接受任意下降、all()在空集合返回真，必须先验证完整性（HIST-002）。避免平均分掩盖最重要任务。

并列报告：逐任务corpus metric、严重语义错误、真实截断/循环、配对逐句差、置信区间、实际PP/TG、p50/p95、模型字节/内存。配对逐句平均和corpus差值不是同一个统计量；bootstrap按独立样本/组重采样，预先固定种子与方法；反复开发集选择不算独立最终评价。

R26旧unique-token ratio<.5在21/21缅语人工参考上也触发，41非缅目标0；用语言感知实际重复span及源文语义核实，不自动降门槛。R31同s250改RP1.1/64使中→缅30.920→32.770、截断12→4，但缅→中19.519→19.078，仍有事实错误；decode优化单独报告。多参数同时改时必须另设控制，不把随机采样或数字flags等同语义。
