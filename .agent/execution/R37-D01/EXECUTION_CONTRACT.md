# D01 exact execution contract
Base 95040263cefc973cb6a2cb2d0bc3a40e0247e862; authority #30/7485613218, #30/7486018802, #30/7486083738.

- 仅比较I40/I41/I47/I59/I64、EXP044/248/272/277/293/295实际公式/状态来源/供体/目标/训练参数，证明训练期实时供体撤除与旧静态/永久/普通CE/KD不同；不能只凭改名。固定最多一个受证据支持层/窗口，避免层扫描。
- 同一学生输入经K128和K64各自原始router/选择偏置/Top8/归一化尺度，T=完整冻结K128 routed函数，S=真实学生routed函数，D=原教师Top8中被删专家加权输出，R=T−S−D。teacher选择/权重不重新归一化；不得把T−S都称D。冻结原ID映射、量化桥与teacher precision；记录真实非零D和R、语义/方向/phase证据。仅可用真实合法训练来源；若只缓存旧状态，明确近似且不得冒充实时供体。
- 计算CPU/chunked detached donor路径的资源上界，真实16GiB前向/反向留D03；若超训练期Top8/64执行边界（同token额外供体计算）必须在D02合同中明确申请独立授权，部署恒Top8/64。K128不训练、不新K80/K96。
- Aggregate task cap: {"cpu_min": 30, "gpu_min": 0, "new_free_generation_requests": 0}; all stages and controls under shared budget units.
- 无不同机制、非零真实供体支持或可行路线→NO_GO；资源未知→BLOCKED_RESUMABLE，不用旧训练替代。

Allowed writes: docs/research/r37/d01/. CPU local only; source-host heavy CPU only after #27 lease. No new model, GPU/training/teacher calls or protected contents. No claims of quality from historical archives.
