# R39-R2 1.8B 数据准入与训练准备

本目录处理已冻结的 Gemini 部分审核快照。代码不包含双语原文、模型权重或训练数据。所有命令默认离线使用本地模型。训练需要显式传入 `--execute`，默认只检查计划。

## 流程

1. `admit.py` 校验交付清单、逐文件和逐行散列、原始文本及用途，继承原分组。只保留未改动且获 ACCEPT 的 fit 原译文。修订、争议和不确定项单独保存。
2. `link_pilot.py` 将教师判断绑定到实际 1.8B 输出。模型错误和参考译文的正确性分别判断。
3. `resolve_conflicts.py` 隔离语料审核与学生纠错对同一参考译文有分歧的样本。即使只是表达差异，也先隔离供复核。
4. `prepare.py` 复核分组与机械规则，使用本地 tokenizer 生成响应标签，并比对已有 token。仅训练 fit，最大长度 1024。
5. `plan.py` 生成 reviewed_base 和 reviewed_augmented 两个计划。两臂匹配步数和双向抽样数，按译文长度为每次基线抽样匹配扩充样本。找不到接近长度的扩充样本时复用基线行。实际监督 token 数可能略有不同。默认每步每向 8 行，共 120 步。
6. `train.py` 默认进行干运行。显式执行时在 CUDA 上用 FP16 基座、LoRA 和按方向等权的 token 平均损失训练。训练前验证计划、数据、模型和脚本散列。输出适配器与逐步日志。
7. `mine.py` 只从 fit 生成真实模型输出，支持按批续跑。可用 `--exclude-partial` 排除之前中断采集的已生成样本。默认 CPU，可显式指定 CUDA。输出供语义审核，不能直接当作正确译文。
8. `review_pack.py` 把真实输出打包为按方向分组的审核文件，修订建议需再次核验。
9. `triage.py` 用机械信号和字符相似度排序待审核样本。排序不能代替语义判断。
10. `hard_pool.py` 将已有 fit 中的教师评估错误与助手疑似错误分别导出。默认训练计划不会重复加入这些行。

## 命令

```bash
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
D=/path/to/r39-r2-data-catalog-v1
M=/path/to/hy-mt3-1.8b
S=scripts/r39_r2_admission
T=scripts/r39_preflight

python "$S/admit.py" --root "$D" --manifest "$D/gemini-review-snapshot-final-v1/review_manifest_final.json" --output "$D/admission-final-v1"
python "$S/link_pilot.py" --root "$D" --admission "$D/admission-final-v1" --output "$D/real-error-ledger-final-v1"
python "$S/resolve_conflicts.py" --admission "$D/admission-final-v1" --ledger "$D/real-error-ledger-final-v1" --output "$D/admission-final-v2"
python "$S/prepare.py" --root "$D" --admission "$D/admission-final-v2" --model "$M" --tool "$T" --output "$D/prepared-final-v1"
python "$S/plan.py" --prepared "$D/prepared-final-v1" --model "$M" --output "$D/trial-plan-volume320-final-v1" --steps 320
python "$S/train.py" --prepared "$D/prepared-final-v1" --plan "$D/trial-plan-volume320-final-v1" --model "$M" --output "$D/trial-base" --arm reviewed_base
python "$S/train.py" --prepared "$D/prepared-final-v1" --plan "$D/trial-plan-volume320-final-v1" --model "$M" --output "$D/trial-augmented" --arm reviewed_augmented
python "$S/mine.py" --prepared "$D/prepared-final-v1" --model "$M" --output "$D/student-mining-new-v1" --exclude "$D" --exclude-partial "$D/student-mining-b5-v1" --exclude-partial "$D/student-mining-b5-cuda-v2" --per-direction 32 --batch-size 8 --threads 4 --device cuda --budget 768
python "$S/review_pack.py" --mining "$D/student-mining-new-v1" --output "$D/real-review-pack-new-v1"
python "$S/triage.py" --mining "$D/student-mining-new-v1" --tool "$T" --output "$D/triage-new-v1"
python "$S/hard_pool.py" --prepared "$D/prepared-final-v1" --ledger "$D/real-error-ledger-final-v1" --mining "$D/student-mining-b5-cuda-v2" --notes "$D/assistant-review-notes-b5-v1" --output "$D/hard-pool-final-v1"
```

新任务的输出目录必须是新目录。续跑需保留原脚本和原计划。模型文件与预处理工具来自现有 R39 环境。完整训练需在资源可用时明确添加 `--execute`，并使用新的输出目录。

## 边界

- 使用冻结的部分审核快照，后续批次需另建版本并校验。
- 旧训练集和新扩充集的方向分布、独立样本数及 token 数不同。配对计划控制步数、每向抽样数并近似匹配译文长度，仍无法单凭该对照归因于数据量。
- 参考译文、教师修订和教师对学生输出的判断仍可能有误。候选修订不会自动合并。
- 历史受保护评测文本未参与比较。训练前需检查评价集资格，正式结论需使用冻结门槛和盲读。
- 干运行只验证计划和数据，不证明 CUDA 训练、翻译质量或发布资格。

