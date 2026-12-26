# MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1

Gemini 交付 `MT_CORPUS_EXISTING_DATA_ADMISSION_V1`（33,416 条）的本地独立验证与正式训练准入。原件未改动；V100 训练队列、配置和调度未触碰；未启动任何 GPU 训练。

## 结论

- 独立校验后正式准入 **32,294 条唯一记录**（三语 20,311，中缅双语 11,983）。
- 1.8B 可用 32,294 条，7B 可用 20,311 条，手机离线池 11,983 条（按方向展开的训练行数见 manifest.json 的 pools）。
- 判定分布：{'ADMITTED': 32294, 'QUARANTINED': 109, 'PENDING_VERIFICATION': 34, 'DUPLICATE_EXCLUDED': 979}。
- 历史暴露：候选对 V2.5 主训练池（24,525 条）在文本和 token 两个层面均 0 命中，基本是全新数据。

## Gemini 声明 vs 本地复核

| 项目 | Gemini 声明 | 本地独立结果 |
|---|---|---|
| 字节完整性 | SHA256SUMS 已回读 | 22/22 在场文件哈希一致；`manifest.json` 在两份 SHA256SUMS 里哈希不同（实际文件匹配 .docx 版） |
| 近重复 | 0 | 跨数据集为 0；数据集内部有 1921 对（婚恋/电商/通用的前缀拼接变体），按簇去重 |
| 评测隔离 | 待本地验证 | 发现 Dev/Test 重叠 109 条记录、12 个语义族，已整族排除 |
| 历史暴露 | 待本地验证 | 已对照 59 个已完成训练回执绑定的 fit 池完成 |
| 待修复 40 条 | 待处理 | 27 条已修复并验证，13 条审读通过无需改动 |
| 可追溯性 | 已登记来源 | 40 条待修复与 12 条隔离记录在交付中只有哈希无正文；31,370/33,364 条 READY 正文与真实上游逐条一致 |

## 目录

| 文件 | 内容 |
|---|---|
| `approval.json` | 受控本地签发的准入决定：快照哈希、逐方向白名单、各池 fit 哈希 |
| `manifest.json` / `SHA256SUMS.sha256` | 清单与校验和 |
| `admission_matrix.jsonl.gz` | 33,416 条逐记录判定与证据引用 |
| `training_exposure_registry.jsonl.gz` | NEW / SEEN / NEAR_SEEN / UNKNOWN 及证据 |
| `semantic_family_registry.jsonl.gz` | 族级状态、超量模板族、跨族近重复 |
| `isolation_report.json` / `dedup_report.json` / `quality_report.json` / `tokenizer_report.json` | 四项验证的完整结果 |
| `repair_ledger.jsonl` / `quarantine.jsonl.gz` | 修复前后文本与哈希 / 隔离清单 |
| `dataset_inventory.csv` / `reuse_and_incremental_plan.md` | 资产盘点与增量建议 |
| `pools/*.jsonl.gz` | 训练池（gzip 的 fit.jsonl，训练侧直接消费的字段） |
| `pools/*.admission.json` / `*.review.md` | 训练侧准入契约（六个标志 + 哈希绑定） |
| `pools/direction_expansion_manifest.json` | 三语记录的六方向展开规则（不设等权） |
| `tools/` | 可重复执行的全部脚本 |
| `evidence_l01_delivery_verification.json` | L01 逐项检查结果 |

## 重要边界

- **所有语义审读都是模型辅助的，不是缅语母语人工审核。** 分层抽查 83 条：严重错误 0、轻微 4。大规模使用前建议补一次母语抽审。
- 本准入是训练数据准入，不是发布授权（`release_ready=false`）。
- 阻塞项：34 条记录带数字编码线索或 Unicode 异常待复核；hard_v2 的 1,994 条源文件当前不在 Drive，未做字节复核；英语补全未做。
- 通用集 16,453 条历史隔离数据未恢复。
