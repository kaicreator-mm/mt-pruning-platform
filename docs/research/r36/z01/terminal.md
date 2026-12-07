# R36 研究收尾（Z01 待独立验收）

A01 已独立验收并合并；当前 R36 主线 NO_GO，零候选。11 个前置节点实际已关闭，全部23条原生边保持；Z01 自身仍待独立验收。不是产品或模型资格通过。

|Task|Issue|终态|收据|
|---|---|---|---|
|A01|#31|NO_GO|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/31#issuecomment-7483819581)|
|A02|#32|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/32#issuecomment-7483822370)|
|A03|#33|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/33#issuecomment-7483825270)|
|B01|#34|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/34#issuecomment-7483828838)|
|B02|#35|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/35#issuecomment-7483831653)|
|B03|#36|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/36#issuecomment-7483835145)|
|B04|#37|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/37#issuecomment-7483838231)|
|H01|#38|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/38#issuecomment-7483841600)|
|C01|#39|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/39#issuecomment-7483844868)|
|C02|#40|SKIPPED_NOT_ADMITTED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/40#issuecomment-7483848305)|
|H02|#41|DEFERRED|[receipt](https://github.com/kaicreator-mm/mt-pruning-platform/issues/41#issuecomment-7483851318)|

## 经验及方法论

- A01 历史交叉证据优先：完整响应均值在等长共享前缀条件下与既有后缀对比同号；参考平移/权重变化不等于新增观测，不等长仍需真实反证。旧失败不证明整个方法族无效。
- 实际源文事实、自由生成译文、完整序列概率、历史角色/许可与保留评价分开记录；缺失为 UNKNOWN，不能把 teacher forcing 或训练 loss 当作质量提升。
- R35 已有局部学习负证据；重启 Loop/Engram/宽度合并需实际可归因功能和匹配控制、净物理节省与真实翻译。不得重新扫旧参数或仅用 GPU 忙碌代替有效研究。
- 原 EXP-001–294 字节完整保留；EXP-295 为归档反证与研究终态经验，不是新训练/推理实验。独立验收确认 A01 实际18/18条，JIT旧文字17计数不影响结果。

Fusion 仍为未正式合格的 incumbent（native200 zh-my 37.110449 / my-zh 19.432519；门槛 39.069 / 21.135），差距1.958551 / 1.702481。#13 未运行，K48延期，K32不准入。未执行新的 GPU、训练、推理、模型清理或资格晋级。新方案需另行设计和授权，不属于R36。
