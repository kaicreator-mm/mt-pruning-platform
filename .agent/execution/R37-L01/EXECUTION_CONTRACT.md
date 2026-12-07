# L01 exact execution contract
Base 95040263cefc973cb6a2cb2d0bc3a40e0247e862; authority #30/7485613218, #30/7486018802, #30/7486083738.

- 复用EXP279/282/293、原生off/identity和独立KV工具。只提出一个有实际训练源支持的共享routed FFN bank/逻辑位置组合；需明确与R35直接donor/局部适配负结果的机制区别，基于同学生状态下功能重构及相应的非共享控制、零donor控制；相关/相似不足。
- 冻结逐逻辑层Attention/norm/router/独立KV、original-ID到共享bank的双向映射及量化布局；验证alias/删除可行性和真实物理净字节估算，48逻辑访问、47×8、不得偷增重复计算。共享的物理slot与每层原ID语义须明确；不能把新映射当原ID不变。
- P1-01/02：L01训练fit与机制screen分组、标记曝光，禁止screen反馈拟合或纳入共同fresh/retention；只在合法fit上确定一组bank和映射，预注册判定，不通过硬门槛不得复用。
- Aggregate task cap: {"cpu_min": 30, "gpu_min": 0, "new_free_generation_requests": 0}; all stages and controls under shared budget units.
- 缺少新功能替代依据、同输入证据或真实删除可行性即NO_GO；不做旧相邻层/重复L15–18/rank sweep。

Allowed writes: docs/research/r37/l01/. CPU local only; source-host heavy CPU only after #27 lease. No new model, GPU/training/teacher calls or protected contents. No claims of quality from historical archives.
