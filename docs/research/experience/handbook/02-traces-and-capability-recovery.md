# 02 计算轨迹、功能定位及最小能力恢复

首要原则：从真实任务失败出发，沿模型计算轨迹找到可干预的功能损失；局部诊断是提案和定位，不是最终收益。对应 EXP-008–014、HIST-013。来源 [R32 #30](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30)。

## 1. 观测和因果证据的层次

同一原文/prompt，同 tokenizer、同 prefix、同 token position，记录原始 logits（采样前）、选定层的输入/归一化状态、routed/shared 输出、专家原始ID、选择权重。prefill内部、末个prompt token、首输出预测、后续decode分别处理，必要时记录loop iteration。输入序列和 position 是对齐依据，不按字符偏移或采样次数猜测。

逐位置定义 teacher 状态 h_T、student 状态 h_S、原始计算 F_T、压缩计算 F_S：

    Δ_local(h_S) = F_T(h_S) - F_S(h_S)
    Δ_cross = F_T(h_T) - F_S(h_S)
    Δ_cross = [F_T(h_T) - F_T(h_S)] + Δ_local(h_S)

第一项代表不同上游状态下原组件输出差异；第二项是在相同学生状态下的局部功能损失。该代数分解只在同一计算定义/精度下成立；实际 GGUF Q4/MP 观察与 HF FP32 重算的差别还含精度、图分割和运行时混杂。不要把后层最大的 Δ_cross 直接当作根因。

实测观察器开关：44/44最高概率token一致，但0/44完整logits逐位一致；同模式重复88/88逐位一致。说明观察器或图形态会改变数值路径，不能误判为随机性。概率蒸馏使用无hook证据，内部trace用于诊断。先用少量真实输入校准开关/重复/资源，不采集全部层全部token的大张量。[观察证据](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7430458331)；EXP-008。

R32首批48个校准样本、608对齐位置：zh-my prefill/decode KL .143509/.233869；my-zh 1.748879/.600846。第9层局部突出，第18层传播误差高而同hidden首输出接近零，需区分根因。实际Q4/MP不同，不能称纯剪枝因果。[定位](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7430936444)；EXP-009。

## 2. Router 和保留专家能否承担缺失功能

在同hidden下，用原始权重重算教师MoE聚合。先固定学生top-k支持，用非负权重拟合目标，约束权重总量为原运行时语义；再在保留集合内搜索其他top-k支持并重拟合。对照：

    e = ||y_teacher - Σ w_i E_i(h)||₂ / max(||y_teacher||₂, ε)

此为相对L2误差，不是历史Fit NMSE或最终logit KL。已知teacher目标的oracle可说明找到的可达误差；有限greedy+swap搜索不证明全局最优，更不是可在线部署的router。保留集合中重建残差仍大，则普通路由训练未必有足够表达能力。

实际第9/18层、16个历史位置：
| 层 | 原始restricted | 固定top8重权 | 保留64中重新选8 |
|---|---:|---:|---:|
| L9 | .641547 | .610995 | .594035 |
| L18 | .185830 | .165716 | .160650 |

L9平均替换2.5个激活专家，残差仍约59%；L18平均.9375个。均使用同输入HF FP32专家及原始ID/权重语义。停扩大普通router-only，转向表示功能补偿。不能把误差下降解释为实际翻译通过。[组合oracle](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7431083373)；EXP-011。

## 3. 低秩补偿实验的正确验证

先评估残差的可预测性而非直接在全模型上训练。固定fit/holdout按原始样本分组；使用学生实际hidden或实际Shared FFN gate×up特征 z。以fit残差的SVD选rank-r输出基，岭回归拟合输入侧低秩矩阵，固定正则，不在holdout调参。建议保留 constant residual、student-state、teacher transfer对照，按生成阶段分别评价。

    Δy = B(Az), rank r
    A: r × feature_width, B: hidden_width × r

实际L9，46历史校准，24 fit、22 holdout；rank8、ridge ratio .1，Shared FFN feature width768、hidden2048。学生状态的同输入局部相对误差：

| 方向/阶段 | 原始 | shared rank8 |
|---|---:|---:|
| zh-my 首预测 | .862580 | .224493 |
| my-zh 首预测 | .859108 | .173864 |
| zh-my decode4 | .381011 | .423850 |
| my-zh decode4 | .416436 | .437817 |

强局部收益只在首预测，后续位置反而变差。层选择见过整个校准集，fit-disjoint不是独立任务验证。只考虑末个prompt token条件式补偿；不能全token合并。[学生状态](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7431294528)；EXP-012。

### 真实运行时介入

将A/B导出 GGUF adapter 两tensor、rank8 alpha8，22528 FP32参数、90528 bytes。在现有运行时复用动态adapter开关，使用相同split prefill：
1. no adapter；
2. explicit scale0；
3. 仅末个prompt token scale1，随后同步、clear；核对KV位置，沿固定prefix继续8步。
4. 采原始logits，对比零路径与实际变化；与教师比较首token和后续分布。

4个fit-disjoint历史prompt、12 raw files、36/36 zero路径完全一致；首token 4/4原本与teacher argmax一致，介入后仍4/4；3/4 KL下降，后续方向混合。局部改善没有证明实际生成收益，停扩展复杂runtime或全token合并。不能说在完整翻译上无效（未测），也不能宣称有用。[Adapter](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7431390261)、[实机结果](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7431544570)；EXP-013。

## 4. 稀疏知识蒸馏缓存

在已对齐的 teacher 分布 p 和 student q 中选teacher top-K集合 T，保存logp及补集：

    p_other = Σ_{j not in T} p_j
    q_other = Σ_{j not in T} q_j
    KL_coarse = Σ_{i in T} p_i(log p_i - log q_i)
                + p_other(log p_other - log q_other)

用准确logsumexp保存补集，不用1减近似截断后重新归一化。对应的粗粒度KL损失未区分补集内部，相比full KL丢失信息。温度、tokenizer、位置、前缀及EOS固定，不能用teacher自身另一个前缀的logits训练student当前前缀。用少量真实full-logit样本验证tail、loss、梯度方向与额外内存，再决定缓存K；不对每模型固定64。

Hy-MT3真实teacher cache32完整响应、2471响应位置、Top64平均tail .000197061，13位置>1%；my-zh prompt interior最大tail .739661，不能推广响应K到所有prompt。初始22位置梯度cosine约.999995–.999999，真实batch4 KD backward额外reserved约376MiB；首次收据故障保留，后继实测见记录。缓存可行不等于训练收益。[缓存与反传](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7430936444)；EXP-010。

12 train、4 holdout，fresh K64、rank8、相同schedule、12步，CE vs .5CE+.5KD。留出my-zh NLL CE1.15175/KD1.08222，实际native200 chrF++ CE32.817904/17.841233，KD31.629962/17.677835；截断9→11，zh-my配对逐句均值−.904326 CI[−1.900745,−.030397]。停止该KD权重和数据组合，不推导所有KD无效。[实机对照](https://github.com/kaicreator-mm/mt-pruning-platform/issues/30#issuecomment-7431544570)；EXP-014。

## 5. 如何选择后续干预

只在实际失败可追溯的组件/位置选择一种新增因素。若同hidden重建无法降低残差，检查原始保留集合或表示容量；若局部下降但最终预测不动，改变目标位置而非盲目增rank；若正确前缀损失改善但free-generation变差，转向真实学生前缀和语义错误边界。若模型允许回滚/编辑/工具纠错，另建与自回归追加模式不同的对照。可复用脚本为当前模型专属，不先把它们重构为统一SDK。
