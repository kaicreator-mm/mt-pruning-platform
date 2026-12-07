# R36-A01 历史目标反证与继续投入判定

执行结论：NO_GO_SCOPED_NO_DISTINCT_WITNESS（提交独立审核；非最终接受）。本任务不评判偏好学习整体有效性，只核对当前 R36 假设是否具备独立的实际证据。未训练、未启动 V100、未新增标签或模型。

## 证据范围

固定 294 条有序历史记录（ledger blob 9837b0f583890b0495dd06fa622eeb84cd00ea2c），逐项关联设计要求的 18 条 EXP、13 处历史代码、R34 综合及 I23 归档回执。机器可读 crosswalk.json 保存原记录、源码 blob、历史目标、结果、限制及反证。复核 I23 归档 SHA256、16 个唯一源组、32 个模型臂的首 token/余后缀/EOS/总和/均值/差值及共同前缀 hash 一致性。仅复算已归档数据，不重新运行推理、原始捕获文件或重新批准历史标签。I23 历史 TRAIN-dev 不自动构成 R36 新准入训练数据。

## 历史交叉验证

|历史机制|关键结果|与 R36 的关系|
|---|---|---|
|teacher-prefix KD / EXP-014|native CE 32.817904/17.841233; KD 31.629962/17.677835; truncation 9->11; held NLL lower only|teacher distributions on prefix, not relative sequence preference|
|target contrast / EXP-099,EXP-102,EXP-106,EXP-108|595.84s, peak reserved 13902 MiB; native Fusion 37.110449/19.432519, CE 36.812182/19.315331, contrast 36.893757/19.237243; local margins 3/4 improve vs CE, two remain negative; new truncation|already implements target sequence suffix preference, negative is wrong fact continuation; reference subtraction and whole response length are not themselves evidence of a new signal|
|delta isolation / EXP-112|37.008124/19.217265; failed|parameter update isolation, not independent evidence for whole-path preference|
|retention reference / EXP-124|36.667525/19.402286 with fact regressions|reference anchoring and preservation already evaluated; not pairwise reference-relative sequence objective|
|actual decision-path scores / EXP-155|16 historical TRAIN-dev rows; 10 recovery, 5 historical preservation, 1 diagnostic; 6/10 sum suffix prefer wrong, 4/10 prefer correct despite free-generation error|prior complete decision-path score is not whole response including common prefix; exact full-response scores not recorded|
|first decision / EXP-167|fit 5/7 vs CE 2/7, held 0/4 each; native 36.441186/19.464189, new loops|first-only vs suffix is real distinction but old target contrast already includes suffix|
|source contrast / EXP-181,EXP-185|held 1/4 unchanged; no new held recovery; no broad eval|source conditioning vs target conditioning; not a novel whole-response margin witness|
|matched CE composition / EXP-210,EXP-223,EXP-231,EXP-233|I54 held 0/8 each with collateral; I59/I64 held 1/4 zh,0/6 my; I64 cosine .8628 does not establish causality|changes data composition/bridge/update, not pairwise target novelty; delta geometry not causal|
|fact-local CE and replay reference KL / EXP-257,EXP-262|dev CE 45.6239/31.0358, fact 45.4323/31.6429, Fusion 46.9901/31.6694; both negative|localized weighting/retention not evidence for whole-response distinct signal|
|teacher cache inventory / EXP-283|prior KD negative; no new model run|no new preference evidence or training|

## 实际判别与等价反例

I23 所谓完整判别路径是从第一个不同 token 到 EOS，而非整个响应。原 I05 已直接对正负路径后缀平均 logp 做 softplus 对比。设共享前缀 logp 总和 P、长度 m，正负后缀总和 C、W，长度 n+、n-（含 EOS）：

- 旧后缀差 D_s = C/n+ - W/n-。
- 整体均值差 D_w = (P+C)/(m+n+) - (P+W)/(m+n-)。
- 相同后缀长度 n 时，D_w = n/(m+n) * D_s，同号；固定长度和相同确定性前向下梯度仅乘正比例系数。若同初始冻结参考，参考差在起点抵消，示例 logistic 的梯度权重发生变化，但没有新增语义观测。不能据此断言所有不等长样本、不同参考或整个训练轨迹完全等价。
- 不等长时共享前缀项无法抵消，可能只是长度归一化带来的符号变化。

|归档 source ID 后缀|正/负 token|首 token 差|后缀总差|后缀均值差|判读|
|---|---:|---:|---:|---:|---|
|000202|8/7|+0.46334|-1.62308|-0.07935|first/suffix sign disagreement: previously observable by suffix contrast; not R36-specific|
|001643|41/41|+3.46852|+0.25663|+0.00626|equal-length suffix prefers correct despite free error; same whole-response sign for shared prefix|
|000552|6/6|-1.49135|-2.06325|-0.34387|equal-length negative margin; old suffix detects error|
|000807|37/37|-1.32003|-3.63361|-0.09821|equal-length negative margin; old suffix detects error|
|000398|14/14|-2.89093|-7.20317|-0.51451|equal-length negative margin; old suffix detects error|
|000851|13/14|+0.28479|+0.56311|-0.08343|sum/mean sign difference from denominators; not proof of novel signal|

000202 是实际历史错误与 first-only 的正向区别见证，却不是与旧 suffix objective 的区别见证；001643 是等长反例：旧后缀已偏好正确路径，但自由生成仍错，加入共同前缀不能改变均值差符号。000552/000807/000398 旧目标已检测负差；000851 显示长度分母影响。10 个 recovery 中 6 个总后缀差为负、4 个为正。历史错误事实来自原有 source manifest/eligibility/route/readback，而不是本轮新标注。归档缺共享前缀总 logp 与长度，缺经独立核验的完整实际正负生成序列的整体分数；不能伪造 D_w 或证明新的训练信号。

## 决策

当前没有满足 A01 的 R36 专属、合法训练源、真实自由生成错误见证。若未来出现能区别旧后缀和源对比的新证据，预测是同预算参考相对偏好臂须超过 CE、同时满足冻结的双向质量与保留门槛。前提未满足，本次 NO_GO，不分派 A02/A03/B 等后继，不申请 GPU，不降低门槛。仅请求针对 A01 产物的独立审核；通过后按 DAG 原条件执行关闭/跳过，不重复架构审核。保留所有历史和 Fusion，未宣称偏好学习普遍失败。

## 经验

新损失函数先验证新增观测/可判别预测，而非只改归一化、参考平移或样本权重；历史反例优先于重复训练；实际源文本、生成输出、标注来源、完整路径分数应分开存证。缺失事实明确记录为 UNKNOWN，不通过扩大试验替代准入。
