# N01 exact execution contract
Base 95040263cefc973cb6a2cb2d0bc3a40e0247e862; authority #30/7485613218, #30/7486018802, #30/7486083738.

- 复用EXP238/241/294词表与负结果，只检验完整词义/搭配、数字单位角色、实体等新上下文候选；按方向记录普通源组覆盖、正确义项、歧义、错误命中与拒绝；不能用目标参考检索。合法train-only建立索引、同一源组不跨角色，fresh/dev及保护仅评价。授权前不得读取#13控制内容。
- 在此前未曝光的独立源组每方向>=32，至少8个经独立源义核验的可用非重复源组/方向（覆盖率>=25%），每方向至少8个歧义/无关反例，核验所有命中、错误候选拒绝率>=90%、严重错误接受0；阈值是设计建议的研究筛选，非人口准确率。若不够合法真实源或未能验证上下文，不得补造标签。冻结完整单元、Unicode/规范化、来源、许可、碰撞及源组hash。
- P1-01：N01资格筛选源组及语义标签仅用于预冻结候选的eligibility判定，标记已曝光，禁止训练门控/记忆、纳入共同fresh/retention或称为最终独立泛化。独立fit/calibration与eligibility分组，按共同合同数据/因果边界，所有源组和排除收据可追溯。
- Aggregate task cap: {"cpu_min": 30, "gpu_min": 0, "new_free_generation_requests": 0}; all stages and controls under shared budget units.
- 不足即NO_GO_COVERAGE；不降阈值、扩大原表或重试旧typed grammar。

Allowed writes: docs/research/r37/n01/, scripts/r37/memory_coverage.py, tests/r37/test_memory_coverage.py. CPU local only; source-host heavy CPU only after #27 lease. No new model, GPU/training/teacher calls or protected contents. No claims of quality from historical archives.
