# R38-R2 Research Task DAG

**设计候选冻结，未激活。** Product、L2研究边界与独立审核同一 exact subject；最终 L2 架构在 F01 才冻结。

23 nodes / 53 edges; POSITIVE default, terminal-only edges marked (T).

| Task | Dependencies | Phase | Priority | Task |
|---|---|---|---|---|
| R00 | — | INTAKE | P0 | 历史承接与执行切换 |
| A01 | R00 | L2_RESEARCH | P0 | 48层功能与剪枝损失地图 |
| A02 | R00 | L2_RESEARCH | P0 | 缅语语料、分组及评价合同 |
| T01 | R00 | L2_RESEARCH | P0 | L47数值偏差与限定修复 |
| L01 | A01, A02 | L2_RESEARCH | P0 | Loop窗口与结构筛选 |
| L02 | L01 | L2_RESEARCH | P0 | Loop状态、Rank及深度 |
| N01 | A02 | L2_RESEARCH | P0 | 缅语语义单元和索引 |
| N02 | N01, A01 | L2_RESEARCH | P0 | 缅语专用知识与蒸馏数据 |
| N03 | N02 | L2_RESEARCH | P0 | Engram容量单轴实验 |
| N04 | N03, A01 | L2_RESEARCH | P0 | Engram注入层和多层组织 |
| N05 | N04 | L2_RESEARCH | P0 | 缅语知识恢复训练与局部部署桥接 |
| M01 | A01, A02 | L2_RESEARCH | P0 | Adaptive MoE计算分配分析 |
| C01 | L02, N05, T01 | L2_RESEARCH | P0 | 独立候选原生技术资格 |
| C02 | C01, A02 | L2_RESEARCH | P0 | 联合干预和最小训练预检 |
| C03 | C02 | L2_RESEARCH | P0 | 联合四臂训练与消融 |
| C04 | C03 | L2_RESEARCH | P0 | 联合原生集成与独立双向质量 |
| M02 | C04, M01 | L2_RESEARCH | P0 | 动态专家和循环联合调度 |
| P01 | C04 | L2_RESEARCH | P0 | 真实容量替代与压缩 |
| J01 | C04, M02 (T), P01 (T) | L2_RESEARCH | P0 | Pareto架构选择 |
| F01 | J01 | ARCHITECTURE_FREEZE | P0 | 最终架构冻结 |
| Q01 | F01 | QUALIFICATION | P0 | 独立K128对照及原native200质量 |
| Q02 | Q01 | QUALIFICATION | P0 | 独立正式私密人类资格 |
| Z01 | R00 (T), A01 (T), A02 (T), T01 (T), L01 (T), L02 (T), N01 (T), N02 (T), N03 (T), N04 (T), N05 (T), M01 (T), C01 (T), C02 (T), C03 (T), C04 (T), M02 (T), P01 (T), J01 (T), F01 (T), Q01 (T), Q02 (T) | CLOSEOUT | P0 | 经验、资产与终态收敛 |

Machine DAG is normative prospective task contract. Finite ceilings for optimizer steps and new free-generation requests are proposed maxima (not approval), sum 19400 / 9358. No aggregate time ceiling, shared lease unchanged. JIT freezes actual arm/panel/token/update budgets; #13 and teacher/data rights separate.

Parallel lanes after R00: A01 layer evidence, A02 data, T01 L47 runtime. L01/L02 and N01–N05 may progress independently of T01 in packed research. Native C01 joins qualified branches; M01 analysis parallel. Joint C04 required before M02/P01; J01 waits optional branches terminal and C04 positive. F01 final architecture freeze, Q01/Q02 actual qualification, Z01 learning.

No new Task claims/native DAG before authorized activation; R1 remains active. Historical evidence and branches preserved.

### Pre-dispatch and budget controls
R00 is controller transition preparation and intake, not self-authorized dispatch. Reconcile/park R1 actual claims and materialize/read back native R2 dependencies only after independent review and authority. All R2 actual model tasks wait for lawful activation. R1 remains live before that point.
Screen caps and final-panel arithmetic are in JSON; proposed Q01 1806 = original 606 + 3×400 final groups (200 per direction). Freeze power, group roles, exact arm counts, update/token/seed limits, all control and evaluation counts before first output; insufficient => HOLD. Training <=2048 sequence tokens and <=4096 nonpadding tokens/update; actual budget selected at JIT. The proposed caps do not authorize extra teacher calls, corpus use or reruns. Packed research during T01 HOLD is provisional only, not native qualification.
FULL_TARGET needs qualified Loop + Myanmar Engram + actual adaptive conditional compute; M02 optional negative allows a PARTIAL_RESEARCH decision, never R2 product qualification. All deployment bytes/quality gates remain strict.


## Targeted review delta #30/7530307041 (pending focused independent acceptance)

- N04/N05: provisional packed/local operator PASS only; whole-native NOT_ESTABLISHED/HOLD until T01 positive and C01 actual independent acceptance.
- C02: 6 recipes +2 fit intervention variants +4 pilot configurations =12. 4×16=64 pilot requests, <=16 separate fit diagnostics, within unchanged outer 256. C03 six equal-dose trained arms, <=6000 updates total, zero generation.
- C04: B/H/F00/F10/F01/F11/MC/LC on exactly 96 common source groups (32 fresh +16 retention per direction), 768 main. Four separate fit-only groups ×4=16 diagnostic requests, <=16 retry/failure requests, max800 effective and 1152 outer. 8 main plus 3 named diagnostic configurations =11 slots. K128 mandatory Q01 only, not an alternate hint/control.
- N03–N05 full-asset feasibility before escalation; 45MiB X01 projection not actual savings, no automatic extra pruning.
- M02 original D02 quantitative gate; F01 partial terminal leads Q01/Q02 NOT_RUN, not silent HOLD or product PASS. Z01 consumes actual terminal-only receipts.

No change to 23 nodes/53 edges, aggregate 19400 optimizer-step and 9358 request outer ceilings, source roles, prior gates or evidence. See `review-delta.json` and the focused decision fixtures. R1 stays active; no activation on a HOLD review.
