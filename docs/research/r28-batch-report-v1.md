# R28 批次报告 — T01 基准 / T05 量化部署 / T02 第一轮 / T03 固定激活 / T04.1–4.2 动态激活

OUTPUT_LABEL=MT_PRUNING_R27_PHYSICAL_AND_DYNAMIC_EXPERT_OPTIMIZATION
REPO=kaicreator-mm/mt-pruning-platform　BASE=issue #1（#25 DEV156，#26 K64 DEV78）
BRANCH=prep/r28-batch-opt-k3（基于 prep/r27-dynamic-active-experts-v1 d7f51f8e）
ROLE=LOCAL_AGENT_IMPLEMENTER_AND_EXPERIMENT_CONTROLLER　MODE=BATCH_EXECUTION_DELIVERY_FIRST
服务器时间 2026-12-01 05:56–06:55 CST；V100 = CC-LAN200（Tesla V100-SXM2-16GB）。

所有 chrF++ 数字均为 12 组 FLORES dev × 6 方向的探索性数值（每方向 12 句），**不是正式质量验收**；#13 独立语义评价仍是正式验收阻塞项。
Δ = 相对 128 专家 F16 教师在同一面板的 chrF++ 差值。"中缅" = (zh-my, my-zh) 均值。

## 0. 任务 DAG 状态

| 任务 | 状态 | 证据目录 |
|---|---|---|
| T01 128/96/64 基准 + 配对分析 | DONE | `r28-receipts-v1/dev156`, `k64-dev78` |
| T05a Q4_K_M 全 GPU 驻留 + 质量 + 速度 | DONE | `r28-receipts-v1/q4-fullgpu`, `probes/` |
| T02 r1 候选掩码（swap8-96, robust64） | DONE | `r28-receipts-v1/t02-round1`, `mask-design` |
| T03 运行时固定 k 覆盖（7/6） | DONE | `r28-receipts-v1/act-k96` |
| T04.1/T04.2 adaptive-k 算法 + 权重屏蔽质量验证 | DONE | `r28-receipts-v1/act-k96`, `r28-flex-runtime-v1` |
| T04.3 稀疏执行真实加速（CUDA -1） | TODO | — |
| T05b 长上下文 / 稳定性 | TODO | — |
| T06 综合矩阵 / T07 工程化 | 进行中 | 本文 |

## 1. T01：物理 128/96/64 基准（F16，`--n-cpu-moe 40`，钉死运行时）

| 方向 | 128 | 96 (guarded) | Δ96 | 64 (R19 original) | Δ64 |
|---|---:|---:|---:|---:|---:|
| zh-my | 35.85 | 34.46 | −1.39 | 28.40 | −7.44 |
| my-zh | 20.58 | 20.21 | −0.37 | 19.17 | −1.41 |
| zh-en | 57.20 | 59.48 | +2.28 | 50.90 | −6.30 |
| en-zh | 32.71 | 32.19 | −0.53 | 30.28 | −2.44 |
| en-my | 43.06 | 43.09 | +0.03 | 36.47 | −6.59 |
| my-en | 64.79 | 60.08 | −4.70 | 50.35 | −14.44 |
| **均值** | | | **−0.78** | | **−6.44** |
| 中缅 | | | −0.88 | | −4.43 |

解码 ms/tok：128=152.5，96=136.5，64=115.6（CPU-offload）。峰值显存 13001 / 10593 / 8179 MiB。
配对诊断（`paired-dev-analysis.json`）：K96 只有 my-en 为复发性损失（6/12 句 ≥5）；`my-en:331`（1995→1452 数字幻觉，−15.9）和 `my-zh:331`（−20.0）是单句崩塌。K64 六方向全部复发，`zh-my` 2 次 + `en-my` 1 次截断（退化循环撞 640 上限）。
`en-my`/`zh-my` 在 128/96/64 上全部 12 句带 `degenerate_repetition`——是贪心解码基线特性，不区分剪枝。

## 2. T05a：Q4_K_M 全 GPU（V100 16GB）

| 配置 | 解码 tok/s | prefill ms/tok | 峰值显存 | zh-my | my-zh | 均值 Δ128 | Δ vs 同掩码 F16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 96 Q4 全 GPU（guarded96） | **117** | 0.82 | 13841 MiB | +0.33 | −0.27 | −1.18 | −0.41 |
| 64 Q4 全 GPU（original64） | **137** | 0.72 | 9735 MiB | −8.55 | −0.50 | −6.41 | +0.28 |

- 两个 Q4 模型**均完全驻留 GPU**（ctx 2048，加载 9.5 s）；相比 F16 CPU-offload 解码快 16–19×。
- **Q4_K_M 量化几乎零代价**（K96 −0.41，K64 +0.28）。zh-my 的 Q4 版本（36.17）高于 128-F16（35.85）。
- 瓶颈是掩码质量而非量化。

## 3. T02 第一轮：候选掩码（Q4 全 GPU，同运行时对比）

设计器 `r28-mask-design-v1/r28-mask-design.py`（R19 路由质量聚合 144 样本，SHA 钉死）。
关键观察：original64 最弱的两格 decode 单元（my-en 0.675，zh-en 0.670）正是 DEV156 损失最大的两个方向——路由质量代理能预测灾难性损失。k=64 下 MILP（guarded64/guarded64b）相对 original 提升极小（最弱组 0.670→0.672）；K96 的 swap8 校准代理中性（zh-my/my-zh 方向质量 +1e-5）。

| 模型 | zh-my | my-zh | zh-en | en-zh | en-my | my-en | 均值 | 中缅 | 截断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 96 Q4 guarded | +0.33 | −0.27 | +0.79 | −1.01 | −1.18 | −5.77 | −1.18 | +0.03 | 0 |
| **96 Q4 swap8** | **+0.47** | **−0.07** | +0.39 | −1.86 | −0.83 | **−4.12** | **−1.00** | **+0.20** | 0 |
| 64 Q4 original | −8.55 | −0.50 | −3.92 | −4.45 | −5.66 | −15.38 | −6.41 | −4.53 | 2 |
| 64 Q4 robust64 | −5.44 | −2.41 | −3.48 | −3.66 | −6.89 | −14.30 | −6.03 | −3.93 | 2 |

- **swap8-96（guarded96 + 8 个归因定向交换，mask 276edf4f）为明确改善**：zh-my +0.14、my-zh +0.20、my-en +1.65（7/12 句变好），zh-en −0.40、en-zh −0.85。6 行归因信号携带校准聚合缺失的信息。
- **robust64 喜忧参半**：zh-my +3.11（703 截断修复）但 my-zh −1.91、en-my 新增 1 次截断。K64 整体 −6 未变——20% 路由质量丢失是本质限制，掩码重排只是重新分配失败。
- 构建配方 `r28-build-and-quantize.sh`：钉死切片器 7ad4ad50 从 k128-f16 切片（K96 216 s / K64 173 s），`llama-quantize Q4_K_M`。

## 4. T03：运行时固定激活数（不改 GGUF）

补丁 `r28-flex-runtime-v1/apply-flex-patches.py`，独立构建 `r28-flex/build`（对象复用增量编译，94 步）。
`LLAMA_EXPERT_USED_OVERRIDE=N` 在 `load_hparams` 后封顶 `n_expert_used_arr`。
**等价性**：flex 构建无覆盖时 12/12 行与钉死构建逐字节一致（`probes/flex-equivalence-k96q4-r2-probe.json`）。
**实际专家数改变确认**：服务端日志 `expert_used_count capped to 6 by LLAMA_EXPERT_USED_OVERRIDE (max now 6)`；8/12 行输出改变；解码时间改变。

swap8-96 Q4 全 GPU，78 请求面板：

| 激活 | zh-my | my-zh | zh-en | en-zh | en-my | my-en | 均值 | 中缅 | tok/s | 新增硬标志 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| top-8 | +0.47 | −0.07 | +0.39 | −1.86 | −0.83 | −4.12 | −1.00 | +0.20 | 112 | 0 |
| **top-7** | +0.29 | −0.30 | +1.67 | −1.28 | +0.21 | −4.77 | **−0.70** | −0.00 | **119** | 0 |
| **top-6** | −0.15 | +0.51 | +0.93 | −1.43 | −1.04 | −3.68 | −0.81 | +0.18 | **122** | 0 |

**结论**：8→7/6 在本面板不损害质量（均值在噪声内略好），零截断/空输出，解码快 6–9%。第 8 个专家基本是噪声。

## 5. T04.1 / T04.2：动态激活算法 + 权重屏蔽质量验证

算法（`llama-graph.cpp build_moe_ffn`，归一化后）：保持带偏置 argsort 槽序；`cumsum` 归一化权重；保留使累计质量达到阈值的最少前导槽（`step(thr − prev_cumsum)`），`min_k/max_k` 用 `arange` 广播夹逼；按原语义重新归一化；共享专家与缩放不变。环境变量 `LLAMA_MOE_MASS_THRESHOLD` / `MIN_K` / `MAX_K` / `SPARSE_IDS`，默认完全保持原图（等价性已验）。
日志证据：`MoE adaptive-k enabled: mass_threshold=0.900 min_k=4 max_k=8 sparse_ids=0` + `adaptive-k graph: n_expert=96 n_expert_used=8 ...`。

| 配置（权重屏蔽模式） | zh-my | my-zh | zh-en | en-zh | en-my | my-en | 均值 | 中缅 | tok/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| adaptive 0.90 | +0.24 | **+0.93** | +1.33 | −2.54 | −1.73 | −4.94 | −1.12 | **+0.58** | 93 |
| adaptive 0.85 | −0.08 | +0.73 | +0.93 | −3.06 | −0.89 | −5.83 | −1.37 | +0.32 | 94 |

- 0.90 阈值下中缅双向是所有配置里最好的（my-zh +0.93），但 en-zh/en-my 下降拉低均值。
- 此模式仍计算全部 8 个专家（只置零权重），**没有任何加速**（额外算子使解码 8.9→10.7 ms/tok）；真实加速需 T04.3 稀疏 ids 路径。

## 6. 限制与未完成

- 12 句/方向的面板噪声约 ±0.3（均值）/±1（单方向）；所有结论为探索性，需独立评价数据做正式结论。
- T02 候选仅以 Q4 全 GPU 评价（与部署形态一致），未跑 F16 CPU-offload。
- CUDA `mul_mat_id` 尚未处理 id −1；稀疏加速目前只在 CPU 路径可用（`ggml-cpu.c` 已原生跳过 −1）。
- K64 现有掩码（original/robust）均 −6 左右且含截断，应标记为研究候选并明确限制。
