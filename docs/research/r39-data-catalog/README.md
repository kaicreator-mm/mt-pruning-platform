# R39 中缅数据资产目录

本目录提供可重建的本地资产索引，供后续 1.8B 翻译训练选取数据。原始语料、候选译文和模型输出保留在受控存储中，仓库只保存工具与汇总。

## 构建

使用 Python 3.10 或更新版本。准备既有 D03 v2 快照、Wave01–03 与质量复核分片，以及本轮 K01 教师结果目录。

```bash
python3 scripts/r39_data_catalog/build_catalog.py \
  --legacy "$LEGACY_ROOT" --stage "$STAGE_ROOT" \
  --teacher-root "$TEACHER_ROOT" --output "$NEW_OUTPUT"
python3 scripts/r39_data_catalog/verify_catalog.py "$NEW_OUTPUT"
python3 -m unittest discover -s scripts/r39_data_catalog -v
```

分片目录使用 wave01、wave02、wave03、quality 四个子目录。输出目录必须不存在。构建器检查 D03 快照散列，并按历史身份保留 fit 分区。历史 cal、dev_probe 身份只作隔离检查。新增数据仍需跨分区核验。正式 holdout 不作为输入。

## 输出

- records.jsonl 保存样本、候选译文、来源、核验记录及分组。
- terms.jsonl 保存历史术语字典候选，保留原字段。
- views/ 保存指向样本的用途视图。各视图可能重叠。
- inventory.jsonl 记录输入文件路径、大小及 SHA256。
- exceptions.jsonl 记录无法匹配或校验失败的项目。
- manifest.json 绑定输出文件、构建器和历史快照散列。
- summary.json 汇总记录数、分区与限制。

## 使用边界

历史 fit 标签继承原分区，仍须检查对应的语义准入证据。新增样本默认 unassigned。跨方向的精确文本和同方向字符三元组相似度用于辅助分组，短句与跨语言改写仍需人工核验。分组混有不同用途时保留原标签并标记风险。任何记录的 release_ready 均为 false。

复核修订与教师候选保留出处及判定。构造负译文只用于偏好候选。学生模型实际错误需要从已准入的训练原文另行生成和核验。历史冻结教师集、正式 holdout 及未核验的校准集不得纳入训练。

## 已执行的检查

本轮构建通过 5 项单元测试和目录完整性校验。记录数包含文档和门控样本，不能直接视作独立平行句数。教师候选的既有判断由原读者产生，仍保留其原有审核范围。
