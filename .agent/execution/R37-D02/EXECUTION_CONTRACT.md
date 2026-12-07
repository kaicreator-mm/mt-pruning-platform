# D02 exact R37.1 execution contract

Base cbaf85b504d3e5d18e3389bda1e9fe5fe73aa16b; previous packs R37-D02-165b52d3e8b3 and R37-D02-069307e3abc3 and all previous branches remain immutable history. Authority #30/7487716303, #30/7490948577, #30/7491088136, #30/7491409853, #48/7491933493, #30/7491943191, N01 integration #46/7494474978; generation-3 base-drift supersession #48/7494561054.

Frozen common instance: R37.1-COMMON-RESEARCH-CONTRACT-v1 at commit 8607ef9656896fbd065412fbeb4a3ec37d86c224, path docs/research/r37/d02/common-research-contract.json, SHA256 8357f5cd71dc7397fc0b06976fc5b47d832b0f9a720eecd00274d9c954deae91. It binds the exact fit110/panel96/request settings, model/tokenizer/runtime identities, optimizer/seed/alpha schedule, preflight tolerances/stop conditions, physical export and all original quality/resource gates.

- 固定K64 Fusion exact SHA、K128及原权重身份、同一初始表示/桥、同一trainable参数、种子、训练源、正目标、optimizer、更新、源权重及方向预算。直接K64 α=0对照和训练期供体退火臂；可选共同local supervision必须两臂完全一致。仅alpha路径不同；D(h) stopgrad，严禁用教师自身轨迹代替当前学生状态。训练至少最后25%更新纯K64（α=0），含纯学生端点/zero-donor检查，提前冻结schedule；同时记录额外供体计算，不称等FLOPs。
- 合法训练每方向>=32、<=128独立源组；fresh>=32/dir，另retention>=16/dir；角色、许可、近重复/反向/变体、历史曝光、#13独立custodian不泄漏overlap承诺，native200/#13禁止训练。优先已有合法数据，不生成新批次；DeepSeek/Gemini须先核定具体许可及事实。每个方向源均权且报告实际token/梯度分布；完整prompt+response<=512、response<=384，不截断制造标签。每臂<=64更新、<=1024序列、<=524288 token、microbatch1、累积<=16；仅一次预算内技术修复。D03总GPU<=4h且每个租约以#27更严格限制、CPU重算/导出<=2h，实际磁盘峰值与>=15%管理目标及#27硬限。事前冻结容差/停止条件。
- R37.1 scoped amendment only: actual independent LLM research evidence #48/7491933493 admits the existing110 fit and final96 panel at research tier. The #13 private seal/nonoverlap commitment is deferred to Q02, not waived; no formal human-gold or product qualification is claimed. Use final panel SHA daa1595d7ccea6ea2ba548aafcf09d702d1ae59c6a5cd10982b9e679b7294119, never interim SHA 2cf1ef9297fd0978e1c0077c355d42add390d967a2fa4200569c63f930c527ca.
- P1-01：以R37.1-COMMON-RESEARCH-CONTRACT-v1固定完整共同合同，固定32 fresh+16 retention/dir及2固定重复/arm；同时预先固定未来L/N组合可使用的共同fit/schedule/控制兼容条件，无权利不足不生成。D04、A01/L02/N02/C01严格继承。
- JIT exact immutable instance/hash is frozen at the commit/path/SHA above; no prospective placeholder PASS. Any later change requires a new pre-output authority/amendment and invalidates downstream claims.
- Aggregate task cap: {"cpu_min": 30, "gpu_min": 0, "new_free_generation_requests": 0}; all stages and controls under shared budget units.
- 数据/权利/同状态资源不合格或训练额外供体范围未独立授权则HOLD，不偷改原K64约束。Owner bounded L15 donor authorization #30/7490948577 is present, but D03 still requires normal D02 acceptance/native dependency readback and actual preflight.

Allowed writes: docs/research/r37/d02/. CPU local only; source-host heavy CPU only after #27 lease. No new model, GPU/training/teacher calls or protected contents. No claims of quality from historical archives. D03 is not dispatched by this contract alone.
