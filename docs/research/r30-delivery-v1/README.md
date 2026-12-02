# R30 交付：K64/K96 恢复性蒸馏 + V100 部署（研究版本）

OUTPUT_LABEL=MT_PRUNING_R30_REMAINING_DISTILLATION_AND_CAPABILITY_VALIDATION_LOCAL_EXECUTION
REPO=kaicreator-mm/mt-pruning-platform　BRANCH=prep/r29-k64-alt-pilot-v1（研究分支，未开独立 PR）　MASTER=#1　TASK=#28

**所有 chrF++ 数字来自已暴露的研究面板（公开 FLORES dev 600 行、ALT 官方 dev、FLORES panel78），钉死贪心解码；不是正式质量验收**（#13 独立语义评价仍是正式验收门槛，正式保留测试集从未读取）。V100 = CC-LAN200（Tesla V100-SXM2-16GB）。

## 1. 推荐配置（V100 16GB）

| 目标 | profile | 模型 | tok/s | 峰值显存 | 600 行均值 ΔK128 | zh↔my 均值 ΔK128 | 640 截断 |
|---|---|---|---:|---:|---:|---:|---:|
| **质量优先（推荐部署）** | `k96-quality` | swap8-96 Q4_K_M | 123 | 13,843 MiB | −0.87（噪声内） | −1.05 | 0 |
| **64 专家最佳（本轮优化）** | `k64-distill` | robust64 + K128 蒸馏 LoRA，混合精度 | 111 | 11,297 MiB | **−3.93**（原 K64 −6.62） | **−3.46**（原 −7.02） | 3（原 18） |
| 64 专家原候选（对照） | `k64-base-q4` | robust64 Q4_K_M | 142 | 9,737 MiB | −6.62 | −7.02 | 18 |
| 原始 128 专家快速档 | `k128-fast` | k128 Q4_K_M，`--n-cpu-moe 14` | 50 | 13,543 MiB | 0（作为参照） | 0 | 0 |

K128 的参照为 **K128 Q4 代理**（原始模型 Q4_K_M + 部分 CPU MoE，与钉死的 K128 F16 在 panel78 上质量水平相当、逐句一致性 chrF++ 约 80.5）；K128 F16（8.76 tok/s）仍是 ALT dev42 / panel78 的正式参照。

启动：`bash deploy-v100.sh k64-distill 8080`（校验全文件 SHA256 → 选择运行时 → 启动 llama-server；`deploy-v100.sh list` 列出 profile）。默认贪心；`SAMPLING_JSON` 可覆盖，但低温采样未在钉死协议下验证（§9）。

## 2. 质量证据（600 行公开 FLORES dev，100 句/方向）

| 模型 | en-my | en-zh | my-en | my-zh | zh-en | zh-my | 均值 | zh↔my |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| K128 Q4 代理 | 43.10 | 32.39 | 58.00 | 22.14 | 59.90 | 40.07 | 42.60 | 31.11 |
| K96 swap8 Q4 | 43.18 | 31.70 | 56.09 | 20.84 | 59.26 | 39.28 | **41.73** | **30.06** |
| K64 原 Q4（robust64） | 36.08 | 27.65 | 47.69 | 16.65 | 56.29 | 31.53 | 35.98 | 24.09 |
| **K64 蒸馏 s214 MP** | 40.69 | 28.69 | 50.40 | 18.51 | 56.94 | 36.79 | **38.67** | **27.65** |
| K64 路由 LoRA s54 MP | 39.32 | 28.95 | 50.37 | 19.01 | 57.01 | 35.24 | 38.32 | 27.13 |
| K64 路由 LoRA s107 MP | 38.57 | 29.08 | 51.08 | 17.93 | 57.45 | 35.14 | 38.21 | 26.53 |

配对自助法（2000 次，seed 42）：**s214 − 原 K64 Q4** zh-my **+4.73 [+3.2, +6.4]（77 胜 23 负）**、en-my **+4.75 [+3.1, +6.5]**、my-en +2.55 [+1.3, +3.8]、my-zh +1.79 [+0.6, +3.1]、en-zh +1.59 [+0.2, +2.8]、zh-en +0.88 [−0.1, +1.9]（噪声边缘）。路由 LoRA 两个 checkpoint 六方向也全为正（+1.8～+3.7），但与 s214 的差异在噪声内且截断更多（9–10 vs 3）。

域外（三教师源文面板，zh-my/my-zh 各 60 条口语句子，无参考，仅与 K128 代理的一致性）：原 K64 48.1/45.0 → 蒸馏 s214 54.2/47.9，K96 69.4/64.7。

## 3. 有效与无效的优化方法

**有效**
- **序列级蒸馏**：K128 Q4 快速教师（n_cpu_moe 14，48 tok/s，F16 档的 5.5 倍）翻译 480 条 ALT 训练候选，自动准入 425 条（EOS/长度/文字系统/数字一致性/无循环/无 dev 交叉）；LoRA r8 α16 只挂在注意力与共享专家上（路由专家 NF4 冻结），长度分桶 4 行/步（9.6 s/步，原 9 s/行），LR 1e-4 warmup+cosine，**2 个 epoch**。1 个 epoch 偏弱，3–4 个 epoch 过拟合（训练 NLL 0.259→0.029，留出 ALT 参考 NLL 回升）。
- **混合精度导出**：路由专家保持钉死的 Q4_K_M 混合，被适配的注意力/dense/共享专家张量保持 F16（`llama-quantize --tensor-type-file mp-rules.txt`，钉死量化器）。11.29 GB，111 tok/s。
- **宽面板 + 配对自助法**作为选择依据：7/12 句的面板无法区分候选（见下）。

**无效或被证伪**
- **低学习率 QLoRA + 全 Q4 再量化**（接手的 84 次翻译任务）：LR 2e-5 × 8 步的 LoRA 增量相对 RMS 0.018%，低于 Q4_K_M 量化步长；再量化后模型与对照的差异是 55 倍于学习信号的量化噪声、方向正交（cos 0.02）。两组 arm 的 chrF++ 变化是噪声效应，不是蒸馏。任何 QLoRA 改进必须用混合精度导出。
- **路由器 LoRA**（保留专家 logits 上的 r8 适配）：同步数留出 NLL 改善与普通 LoRA 几乎相同，自由生成无额外收益，更多截断。未采用。（本会话中"路由引导远比普通 LoRA 有效"的中间结论已对照第 107 步同步数比较撤回。）
- **把配方迁移到 K96**（`stage3-k96-transfer.md`）：batch 1、1 个 epoch；600 行宽面板上蒸馏后的 K96 与原 K96 swap8 Q4 六方向的 95% CI 全部包含 0（均值 41.81 vs 41.73），且混合精度版 15.6GB / 101 tok/s 比原版慢。K96 对教师分布的基线 NLL 已很低（zh-my 0.063），余量小。未采用。
- **小面板评价**：K64 贪心解码在 F16 最低位级别就是混沌的——仅把注意力/共享专家从 Q4 换成 F16 就改变 76–82% 的输出，精确的 0.018% 增量改变约一半输出；640 截断循环随机落在同一批脆弱句子上。小面板上 ±2–5 的分差没有意义。

## 4. 复现链路

```
r30-k64-distill-v2/mp-rules.txt                 336 个 LoRA 目标张量 → F16（其余保持 Q4_K_M 混合）
  └─ r30-fast-teacher-v1/k128-q4_k_m.gguf      原始 k128-f16 → Q4_K_M（钉死 llama-quantize）
        └─ evaluate-models.py（panel alt-train480）  K128 Q4 n14 教师生成 486 次请求
              └─ prepare-v3.py                 自动准入 425 行 + dev-alt / dev-teacher
                    └─ train-v3.py --variant k64   批处理 NF4 QLoRA，周期 checkpoint（receipt.json / step-NNNN.pt）
                          └─ merge-v3.py        F16 精确合并进 robust64-f16.gguf（HF 源字节逐张量核对）
                                └─ llama-quantize --tensor-type-file mp-rules.txt   → k64-q4mp.gguf
                                      └─ verify-mp.py              非目标张量与对照逐字节一致
                                            └─ make-eval-plan.py / evaluate-models.py / paired.py   面板评价
```

全部脚本在 `docs/research/r30-capability-validation-v1/reviewed-v2/`，结果 JSON（含 600 行面板的逐请求日志）在 `results/`，逐步收据与说明在 `native84-and-q4-delta.md`、`stage1-mixed-precision-and-fast-teacher.md`、`stage2b-distillation.md`、`stage2e-attribution-and-wide-panel.md`、`stage3-k96-transfer.md`、`stage2d-decoding-parameters.md`、`knowledge-map.md`（均在 `docs/research/r30-capability-validation-v1/`）。

## 5. 模型清单（全文件 SHA256 由 `make-delivery.py` 在交付时重算）

| 名称 | SHA256 | 字节 | 位置（V100 宿主 `/home/cc/.cache/mt-pruning/`） |
|---|---|---:|---|
| k64-distill-s214-q4mp | `e91e7a14c92647b2d05e0c36c4f334988487cfcc7bd5121265ea177236c13956` | 11,294,002,976 | `r30-distill-v3/delivery/r30-distill-v3-lr1e4-s214/k64-q4mp.gguf` |
| k96-swap8-q4_k_m | `adfbede85ca07d13646a5abd835c8974e73a12e23ad07287bec3d3bcc053290d` | 13,933,995,680 | `r28-candidates/swap8-96-q4_k_m.gguf` |
| k64-robust64-q4_k_m | `b0bcd20f43f76cf4a7a54cc55148413f4962c001508d2209e6d4968409ac4731` | 9,631,289,120 | `r28-candidates/robust64-q4_k_m.gguf` |
| k128-q4_k_m（快速档） | `5c19d11ce19148439b3dc2eb09569e006e93db633c7f1e9e95c0fb38f1fab619` | 18,236,702,240 | `r30-fast-teacher-v1/k128-q4_k_m.gguf` |

模型只保存在 V100 宿主 `cc@192.168.100.200` 的上述路径（未上传到任何外部存储）；`MODEL_MANIFEST.json` 中的 SHA256 由 `reviewed-v2/make-delivery.py` 在宿主上对实际文件重新计算，`deploy-v100.json` 与 `MODEL_MANIFEST.json` 放在本目录即可配合 `deploy-v100.sh` 使用。

## 6. 权重来源、掩码与训练配置

- 基座：`tencent/Hy-MT3-30B-A3B` revision `08ae9acea91abe265c6236e757e49d8851e1ce06`，robust64 掩码（SHA `b215a0d2c00c75416999dbaf61d3dfb1af5a85bebd01d534c3ec550e3f2188c3`），切片 F16 `b6e7a898…`（R28）。
- 教师：K128 F16 `c0f31f92…` → Q4_K_M `5c19d11c…`，在 480 条 ALT 训练候选上贪心生成（486 请求全部 EOS），准入收据 `results/v3-data-receipt.json`（425 行，29,323 目标 token，train.jsonl SHA `4c4662bf…`）。
- 训练：`r30-distill-v3-lr1e4`，428 步（4 epoch），71.7 分钟；最终候选取第 214 步 checkpoint `step-0214.pt`（SHA `19c615be1866bd3581cf2a303b3d23277eb0885788be1c055f8626cf92feffc0`），LoRA 相对 RMS 0.94%；种子 127，batch 4，accum 1，LR 1e-4，warmup 10，cosine 到 0.1×；峰值 reserved 13.6 GB。
- 导出：合并 F16 SHA `501c78ef…` → 混合精度 q4mp `e91e7a14…`；来源校验 PASS（430 个非目标张量与对照逐字节一致，336 个目标张量与合并后 F16 逐字节相等）。

## 7. 推理运行参数

`deploy-v100.sh` 默认：`--n-gpu-layers 99 --ctx-size 2048 --batch-size 512 --threads 16 --parallel 1 --cache-type-k f16 --cache-type-v f16`，贪心（temp 0 / top-k 1 / top-p 1），`n_predict 640`。k64-distill 与 k64-base 全 GPU 驻留；k128-fast 需 `--n-cpu-moe 14`。
600 行实测表明重复惩罚 1.1 会降低 chrF++ 且不减少截断（§9），因此不附加任何惩罚；低温采样需要单独的校验协议，未纳入本轮。

## 8. 选择依据

- **K96 swap8 Q4 继续作为 V100 推荐部署**：与 K128 Q4 代理在噪声内（均值 −0.87，六方向仅 zh-my −0.86 [−1.5, −0.3] 显著），123 tok/s、13.8 GB、零截断，明显领先蒸馏后的 K64（−3.06）。
- **K64 候选 = 普通 LoRA 第 2 个 epoch（s214）**：六方向全正、五个方向 CI 不含 0、截断最少；路由 LoRA 不优于它；epoch 1 偏弱，epoch 4 过拟合。
- K64→K96 差距从 −5.75 缩小到 −3.06（均值，挽回 47%），zh↔my 从 −5.97 到 −2.41（挽回 60%）。

## 9. K96 迁移与解码参数

- **K96 迁移**：无收益，见 §3 与 `stage3-k96-transfer.md`；最佳 K96 仍是现有 `swap8-96-q4_k_m`。
- **解码参数**（600 行宽面板，请求级覆盖，钉死贪心服务器，`stage2d-decoding-parameters.md`）：

| 模型 / 解码 | en-my | en-zh | my-en | my-zh | zh-en | zh-my | 均值 | zh↔my | 640 截断 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| K64 蒸馏 s214 MP，贪心 | 40.69 | 28.69 | 50.40 | 18.51 | 56.94 | 36.79 | **38.67** | **27.65** | 3 |
| K64 蒸馏 s214 MP，重复惩罚 1.1 | 39.26 | 28.08 | 50.27 | 17.97 | 54.74 | 35.44 | 37.63 | 26.71 | 3 |
| K96 swap8 Q4，贪心 | 43.18 | 31.70 | 56.09 | 20.84 | 59.26 | 39.28 | **41.73** | **30.06** | 0 |
| K96 swap8 Q4，重复惩罚 1.1 | 42.25 | 31.49 | 56.09 | 20.77 | 59.19 | 38.57 | 41.39 | 29.67 | 0 |

  重复惩罚在六方向上都略伤（缅甸语目标方向最明显：K64 zh-my −1.52 [−2.33, −0.80]、K96 en-my −0.96 [−1.70, −0.22]），且截断数不变——**两个推荐配置都保持纯贪心**。低温采样（0.2）被钉死的贪心校验协议按设计拒绝，未测。

## 10. 仍存在的差距与限制

- K96 的剩余差距（对 K128 Q4 代理 my-en −1.9、my-zh −1.2）蒸馏无法弥合；要进一步缩小需要不同的手段（logits 级蒸馏或更多数据+正则），本轮未做。
- 蒸馏后的 K64 在六方向仍显著落后 K96 swap8（−1.4～−5.8），尤其 my-en（−5.8）与 zh-my（−2.3）；要达到 K96 水平仍需保留更多专家。
- 评价全部是自动 chrF++ + 启发式标志，面板为已暴露的研究集；没有独立人工语义评价，未触碰正式测试集。
- 教师为 K128 的 Q4 代理而非钉死 F16（两者逐句一致性约 80.5 chrF++，质量水平相当）；ALT 训练域为新闻，域外一致性仍低（K64 与 K128 输出一致性 54/48）。
- 贪心解码对扰动高度敏感（F16 最低位级别即可改变约一半输出），单次输出有随机性；蒸馏后的 K64 在 600 行上仍有 3 次 640 截断（原 18 次），重复惩罚无济于事。低温采样未在钉死协议下验证。
- 知识地图（`knowledge-map.md`）是相关统计，不是专家功能的因果证明；未做受控专家干预。
