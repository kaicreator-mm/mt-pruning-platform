# MT_CORPUS_LOCAL_ADMISSION_V1_1_FOCUSED_DELTA

对冻结的 `MT_CORPUS_EXISTING_DATA_LOCAL_ADMISSION_V1` 做限定增量整改后的正式准入资产。V1 原交付未改动；未启动 GPU 训练；V100 训练队列、配置未触碰。

## 结论

- 正式准入 **32,326 条**（三语 20,335，中缅双语 11,991）；相对 V1：{'NEWLY_ADMITTED': 32, 'REPAIRED': 35, 'UNCHANGED': 33349}。
- 本轮修复 42 条；仍有 2 条待复核、未准入。
- 全部语义审读是模型辅助，**不是缅语母语人工审核**。

## 统计口径（均由 admission_matrix 重新计算，见 counts_reconciliation.json）

| 口径 | 数值 | 说明 |
|---|---|---|
| 记录总数 | 33,416 | 有正文 33,404 + 上游隔离无正文 12 |
| 近重复 | 原始命中 980，最终排除 979 | 其中 1 条同时命中 Dev/Test 重叠，归入隔离；V1 报的 992 = 980 + 12 条无正文记录 |
| 隔离 | 109 | Dev/Test 重叠 97 条 / 12 族；上游隔离 12 条，不计入评测泄漏 |
| 历史暴露 | {'NEAR_SEEN': 3, 'NEW': 33398, 'NOT_EVALUATED_UPSTREAM_QUARANTINED': 12, 'UNKNOWN': 3} | 上游隔离记录无正文，从未扫描，不再计入 NEW |

## 训练接入

- `pools/train_zhmy_1p8b`、`pools/train_zhmy_7b`：只含 zh-my / my-zh，是当前真实训练器接受的全部方向。
- 其余池沿用 V1 划分，六方向池里的 en-* 方向当前训练器不接受，使用前需要改训练器。
- 每个池目录含 `fit.jsonl`、`admission.json`（六个标志 + fit 哈希 + `review_sha256`）、`review.md`，即 `plan.admitted()` 读取的布局。
- 真实加载器 dry-run 结果见 `actual_loader_validation.json`。

## 目录

| 文件 | 内容 |
|---|---|
| `approval.json` / `approval_summary.json` | 本轮准入决定、快照哈希、逐方向白名单 |
| `admission_matrix.jsonl.gz` | 33,416 条逐记录判定 |
| `admission_delta.jsonl.gz` | V1 → V1.1 变更账本（UNCHANGED / REPAIRED / NEWLY_ADMITTED / ADMISSION_REVOKED / QUARANTINED / PENDING） |
| `admitted_snapshot.jsonl.gz` | 准入记录正文与哈希 |
| `bilingual_upgrade_contract.jsonl.gz` | 11,991 条双语记录的三语合并契约 |
| `repair_ledger.jsonl` | V1 台账（继承）+ 本轮修复 |
| `quality_review_delta.jsonl` | 逐条审读记录 |
| `source_provenance_report.json` | hard_v2 来源链字节核验 |
| `actual_loader_validation.json` | 真实训练加载器 dry-run 与负向测试 |
| `counts_reconciliation.json` / `dataset_inventory.csv` | 口径对账与盘点 |
