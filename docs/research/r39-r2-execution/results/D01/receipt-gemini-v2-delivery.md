# D01 · Gemini v2 扩充交付接收回执(2026-12-22)

交付:Drive `R39/R39-R2-Gemini-Data-Expansion-v1/outputs/generation/`(任务 MT_PRUNING_R39_R2_GEMINI_BILINGUAL_EXPANSION,origin gemini-r39-r2-generation-v1,generated 2026-12-21T19:56:35Z)

## 接收核验(本侧独立,不信自审)

- 80 个数据文件全部在盘,`manifest.json` 中逐文件 SHA256 与行数**全部一致**(8,000 行,无坏块)。
- 独立机械扫描:ID 全唯一(8,000);方向均衡(my-zh 4,000 / zh-my 4,000);无空字段;无坏 JSON 行;(source,target) 精确重复 0;仅 source 重复 0;800 个场景族,每族最多 10 行。
- 全部行 `self_review_status=SELF_CHECKED` → 按边界**仍需本侧实际准入审核**,本轮不直接入训练。

## 与交付自审的分歧(发现)

- 交付自审称 `zawgyi_hits: 0`;本侧独立扫描以 Myanmar Extended-A 专有码点(U+1050/1051/105A–109F、U+104E)检出 **34 行疑似 Zawgyi 编码**(zh-my 27 / my-zh 7)。清单:`/home/cc/.cache/mt-pruning/r39-r2-gemini-v2-raw/zawgyi-flagged.json`(SHA256 `dfaeca530f5d087fccc321c5f75fc087f9bf192432c67652cbcaf82829db849c`)。处理:进 QUARANTINE,待规范化核验,不入审核通过集。

## 谱系缺口(沿 #152 批次 2026-12-21-F 继续记录)

- 交付仍**未指明生成模型名**;行内 `origin` 仅有批次代号 `gemini-r39-r2-generation-v1`。请 Gemini 侧在 v2 审核清单中补齐型号,否则每一行的生成模型谱系保持缺失记号。

## 语义审核状态

- 新 8,000 行**尚无语义审核**:交付目录内 `outputs/review/` 的 `review_manifest_final.json` 属**旧池**(5,698 行,100%,即 v1 冻结审核快照),不覆盖本交付。
- 下一步:本侧对新池按准入要求执行(schema/规范化/去重/隔离/一致性/语义审核/分流记录),产出 v2 审核批次;新数据独立成池,不动态替换正在运行的 volume320 计划。

## 与本轮训练的关系

- 本接收为纯 CPU 数据线工作,与 T01/T02(E01 评价随后)并行,不占用 #27 租约;8,000 行不进入本轮 M1/M2。
