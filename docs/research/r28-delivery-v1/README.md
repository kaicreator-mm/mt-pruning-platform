# R28 交付：Hy-MT3 专家剪枝 + 动态激活 + V100 部署（研究版本）

OUTPUT_LABEL=MT_PRUNING_R27_PHYSICAL_AND_DYNAMIC_EXPERT_OPTIMIZATION
REPO=kaicreator-mm/mt-pruning-platform　BRANCH=prep/r27-batch-opt-k3
**所有 chrF++ 数字为 12 组 FLORES dev × 6 方向的探索性数值，不是正式质量验收**（#13 独立语义评价仍是正式验收阻塞）。

## 1. 推荐配置（V100 16GB）

| 目标 | profile | 模型 | 激活 | tok/s | 峰值显存 | 六方向均值 Δ128 | zh-my / my-zh |
|---|---|---|---:|---:|---:|---|
| **质量优先（推荐部署）** | `k96-quality` | swap8-96 Q4_K_M | top-8 | 112 | 13841 MiB | −1.00 | +0.47 / −0.07 |
| **均衡** | `k96-fast` | swap8-96 Q4_K_M | top-7 | 119 | ~13.8 GB | −0.70 | +0.29 / −0.30 |
| 性能优先 | `k96-fastest` | swap8-96 Q4_K_M | top-6 | 122 | ~13.8 GB | −0.81 | −0.15 / +0.51 |
| 中缅优先（验证模式） | `k96-priority-adaptive` | swap8-96 Q4_K_M | adaptive 0.90 | 93* | ~13.8 GB | −1.12 | +0.24 / **+0.93** |
| 64 专家（研究候选） | `k64-research` | robust64 Q4_K_M | top-8 | 135 | 9735 MiB | **−6.03** | −5.44 / −2.41 |

\* adaptive 当前为权重屏蔽模式（计算全部 8 个专家，无加速；见 §5 T04.3）。

**结论**：量化 Q4_K_M 几乎零代价（K96 −0.41，K64 +0.28 vs 同掩码 F16），比 F16 CPU-offload 快 16–19×。**减少激活专家数 8→7/6 在本面板不损害质量**（均值在噪声内略好），零截断/空输出，解码快 6–9%。K64 现有掩码均值 −6 且含 1–2 次退化截断，仅作研究候选。

启动：`bash deploy-v100.sh k96-quality 8080`（校验 SHA256 → 选运行时 → 设置激活环境变量 → 启动 llama-server）。`deploy-v100.sh list` 列出 profile。模型清单与 SHA256 见 `MODEL_MANIFEST.json`。

## 2. 复现链路

```
stats.npz (teacher routing mass, 144 calib samples, 6 dirs x prefill/decode)
  └─ r28-mask-design-v1/r28-mask-design.py      掩码设计：MILP 全局守卫 + 归因定向交换 (scipy milp)
       └─ mask-*.json  {"1":[...].."47":[...]}  每层保留的原始专家 ID（均匀 k）
            └─ r28-mask-design-v1/r28-build-and-quantize.sh <mask> <label> <workdir>
                 ├─ 钉死切片器 r20-p13-direct-gguf-slice.py 从 k128-f16 物理切片（逐张量 SHA 校验）
                 └─ llama-quantize Q4_K_M
                      └─ r28-flex-eval-v1/r28-plan-builder.py <spec> <plan> <wave>   哈希候选 + 固定 78 请求面板
                           └─ r28-flex-eval-v1/r28-flex-wave.py --execute <plan> <sha>  同钉死协议/评分器评价
```

全部步骤的收据（plan / complete / result / build receipt / probe）在 `docs/research/r28-receipts-v1/`。

## 3. 工具一览（与 Hy-MT3 解耦的部分）

| 工具 | 位置 | 通用性 |
|---|---|---|
| 物理专家切片器 | `docs/research/r20-p13-direct-gguf-slice.py`（钉死 SHA 7ad4ad50） | 任何 `*.ffn_*_exps` 3D 专家张量的 GGUF v3 F16/F32；元数据只改 `<arch>.expert_count`；均匀 k |
| 掩码设计器 | `r28-mask-design-v1/r28-mask-design.py` | 任何 MoE：输入路由质量聚合 [D,L,E] + 可选逐层候选计划，输出 MILP 守卫掩码与归因交换；约束：primary 组/方向零损失、secondary ≤0.5pp、总均值/最弱单元不降 |
| 构建+量化 | `r28-mask-design-v1/r28-build-and-quantize.sh` | 任何 GGUF；切片 → 任意 llama-quantize 格式 |
| 评价 wave | `r28-flex-eval-v1/r28-flex-wave.py` + `r28-plan-builder.py` | 任何 llama-server 可加载的模型与任意 server 配置 / 环境变量；固定面板、钉死贪心协议、原始请求/响应/日志逐字节校验 |
| 运行时补丁 | `r28-flex-runtime-v1/apply-flex-patches.py` | 任何 sigmoid+偏置 top-k MoE 路由（llama.cpp `build_moe_ffn` norm_w 路径）；11 个补丁，环境变量门控，默认逐字节保持原图 |
| 对象复用增量构建 | `r28-flex-runtime-v1/ninja-reuse-rewrite.py` | 把 CMake/Ninja 构建树迁到新源码根后复用旧 .o（只重编补丁子树） |
| 驻留/等价性探针 | `r28-flex-eval-v1/q4-residency-probe.py`、`r28-flex-runtime-v1/flex-equivalence-probe.py`、`cpu-sparse-probe.py` | 任意模型/运行时 |

Hy-MT3 专有：面板（`panel.json` SHA 116041fc）、钉死运行时哈希、R19 路由统计、`hy_v3` 图结构（sigmoid 门控、合并 gate_up、共享专家）。

## 4. 动态激活运行时（flex 构建）

环境变量（默认全部关闭，等价性 12/12 行逐字节一致）：
- `LLAMA_EXPERT_USED_OVERRIDE=N`：加载时封顶逐层激活数（T03）。**不改 GGUF**。证据：日志 `expert_used_count capped to 6 … (max now 6)`、输出改变、解码时间改变。
- `LLAMA_MOE_MASS_THRESHOLD=t`：adaptive-k。保持带偏置 argsort 槽序；`cumsum` 归一化权重；保留达到 t 的最少前导槽；`LLAMA_MOE_MIN_K`/`MAX_K`（默认 4/8）夹逼；按原语义重新归一化；共享专家/缩放不变。
- `LLAMA_MOE_SPARSE_IDS=1`：丢弃槽位输出专家 id −1。**CPU `mul_mat_id`/`add_id` 原生跳过 −1**（真实减少专家矩阵乘）；CUDA 路径已打补丁但 prefill MMQ 仍有越界（§5）。

构建：复制钉死源码 → `apply-flex-patches.py <src>` → CMake 同配置 → 复制旧 .o + `.ninja_deps/.ninja_log` → `ninja-reuse-rewrite.py` 把未补丁子树的边指回旧根（命令行哈希一致）→ `ninja`。全程 ~4 分钟（CUDA 零重编或只重编补丁的 .cu）。

## 5. T04.3 稀疏加速状态

- **CPU 路径**：原生支持，实测见 `r28-batch-report-v1.md` §T04.3a。
- **CUDA 路径**（V100 Q4 全 GPU 的部署路径）：已修 5 处真实问题——MMVQ MoE kernel −1 写零（mmvq.cu）、`add_id` −1 直通（add-id.cu）、mmid 配对计数把负 id 当 `INT_MAX`（mmid.cu）、逆映射/tile_spec 零初始化 + scatter 跳过负行（mmq.cu / quantize.cu）、融合 MMQ 的 GLU 节点零初始化（ggml-cuda.cu）。**prefill MMQ 的 scatter 量化 kernel 仍触发 illegal memory access**，未定位（`compute-sanitizer` 不可用）。decode MMVQ 路径因 prefill 先行而无法单独验证。标志统一挂在 ids 张量 `op_params[1]`。全 GPU profile 请保持 `sparse_ids=0`。

## 6. 已知限制

- 12 句/方向，单方向噪声约 ±1 chrF++、六方向均值约 ±0.3；swap8 的 +0.17 中缅改善与 top-7 的 +0.30 均值改善都在噪声边缘，需独立数据确认。
- K64 所有掩码（original / robust / MILP guarded / guarded64b）均值 −6 左右：20% 路由质量丢失是本质限制。建议 K64 仅用于必须 64 专家的场景。
- T02 候选只以 Q4 全 GPU 评价（与部署形态一致），未跑 F16 CPU-offload。
- 独立语义评价未做；所有"最优"均为本面板相对最优。
