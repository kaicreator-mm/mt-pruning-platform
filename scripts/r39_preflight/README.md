# R39-R2 中缅 1.8B 数据预检

本工具从 R39 资产目录产生可追溯的 SFT 候选、实际分词和语义复核队列。所有输出均为候选，尚未取得训练发布资格。原始文本和 token 文件保留在受控机器。

## 执行

在独立的新目录中执行以下步骤。环境变量分别指向目录、历史分词文件和本地 1.8B tokenizer。每次输出路径必须不存在。

```bash
python3 screen.py --catalog "$CATALOG" --output "$SCREEN"
python3 review_queue.py --catalog "$CATALOG" --screen "$SCREEN" --output "$QUEUE"
python3 audit_splits.py --catalog "$CATALOG" --screen "$SCREEN" --queue "$QUEUE" --output "$AUDIT"
HF_HUB_OFFLINE=1 python3 tokenize_candidates.py --screen "$SCREEN" --tokenizer "$TOKENIZER" --legacy-tokens "$LEGACY_TOKENS" --output "$TOKENS"
python3 verify.py --screen "$SCREEN" --tokens "$TOKENS" --audit "$AUDIT"
python3 -m unittest discover -s . -v
```

分词需要带 transformers 的环境。分词比较历史样本的提示、回答和模板尾部。训练时仅回答及结束符计算损失，模板尾部不参与。

## 筛选规则

历史候选仅取 D03 fit 的 FT、B2、B6。新增候选仅取已有 ACCEPT 记录的 A1。脚本检查文字系统、数字、长度和编码，按来源、文本及分组去重。它无法判断译文是否忠实。

新增分区按组固定哈希分配。历史 fit 保持训练用途。分区审计比较已选及拟选样本和历史 fit 参考译文，检查精确匹配和长度至少 12 的字符三元组相似度。历史 cal、dev 和正式 holdout 正文没有参与比较，仍需在原隔离环境核验。新 cal 和 dev 仅供开发，规模和领域覆盖有限。

## 语义复核

复核队列按来源和方向分成小批次。审核应核对信息完整性、数字、实体、否定、条件关系和目标语自然度。记录真实审核者及证据。保留原始版本，修订译文须再次复核。

决策 JSONL 每行含 `id`、`source_sha256`、`target_sha256`、`verdict`、`reviewer` 和 `evidence`。允许的结论为 `ACCEPT`、`REVISE`、`REJECT`、`UNCERTAIN`。

```bash
python3 apply_reviews.py --queue "$QUEUE" --audit "$AUDIT" --decisions "$DECISIONS" --output "$REVIEWED"
```

导入只接收匹配原文和译文散列的 ACCEPT 记录。其余记录进入复核后续列表。导入不会自动授予训练资格。

## 学生真实输出

可在模型本地生成 fit 分区的小样本译文。脚本按方向和原文长度取样，采用贪心生成。生成预算达到上限的结果单独保留，不能据此判定翻译错误。

```bash
python3 mine_student_outputs.py --screen "$SCREEN" --tokens "$TOKENS" --model "$MODEL" --output "$PILOT" --per-direction 2 --threads 4
python3 student_review.py --pilot "$PILOT" --notes "$NOTES" --output "$CORRECTIONS"
```

后续批次可用 `--exclude-pilot` 排除已生成样本。人工记录须绑定原文、参考译文和学生输出的散列。修订候选需要重新核验，不能直接作为训练标签。

## 训练前核对

先完成语义抽查和隔离核验，再以相同评估集和训练预算比较历史候选与增量候选。按方向记录监督 token、语义错误和指标。对比等 token 预算与更多数据覆盖的效果时分别记录预算。新增教师译文须先复核。
