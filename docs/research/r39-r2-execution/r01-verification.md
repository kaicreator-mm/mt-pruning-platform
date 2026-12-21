# R39-R2 R01 执行前核验记录(2026-12-22,V100 CC-LAN200 实测)

核验人:zcode:builder-i154 · 分支 `task/mt-pruning-platform-i154-zcode` @ `057386f5`(= `research/r39-r2-admission-v1` 冻结基准)

## 哈希核验(全部一致)

| 项 | 期望 | 实测 | 结果 |
| --- | --- | --- | --- |
| plan.json | f935f5aa…df015 | f935f5aa…df015 | 一致 |
| fit_tokens.jsonl | 452786ef…fa79c7 | 452786ef…fa79c7 | 一致 |
| model.safetensors | 60f9eeed…2bf9f6 | 60f9eeed…2bf9f6 | 一致 |
| config.json(计划 model_config_sha256) | 478ada4b…8f0f6 | 478ada4b…8f0f6 | 一致 |
| prepared summary.json(计划绑定) | a1b9b776…fcb713 | a1b9b776…fcb713 | 一致 |
| trainer(计划 trainer_sha256 自检) | 3b32f065…ff8e | 3b32f065…ff8e | 一致 |

- 训练器身份:仓库 `scripts/r39_r2_admission/train.py` 与数据目录 `admission-code-v3/train.py` SHA 相同;`train.py` 自身再对 plan 的 `trainer_sha256`/`tokens_sha256`/schedule 做运行前校验。
- 单元测试:`test_preparation.py` 7/7 通过(2026-12-22,V100,venv mt-r39-dense-r1)。

## 环境核验

- GPU:Tesla V100-SXM2 16GB,显存占用 0 MiB,利用率 0%,无既有训练进程(2026-12-22T04:47Z)。
- #27 共享租约:空闲(上一持有者释放于 2026-12-21T09:50Z);本次经 `scripts/r39_specialization/leased.sh` 以 systemd transient unit 排队。
- 磁盘:`/home/cc` 剩余 262G(81% 已用)。
- 主机 2026-12-22T02:52Z 重启;重启后以上路径与资产均完好。

## 既有结果检查(避免重复执行)

- 全盘无 `trial-volume320-final-v1-*` 训练运行目录;数据目录 `r39-r2-data-catalog-v1` 内仅有冒烟证据(`run-smoke-v2.*`,一步适配器,无质量结论)。
- 既有历史(K02 系列、L02、F01 等)属 R39-R1 线,与本次 M1/M2 计划无重叠身份。

## 评价与门槛(冻结,沿用)

- 基线记录:`/home/cc/.cache/mt-pruning/r39-r1-p01-hf18-fp16-vv1/records.json`(P01 hf18-fp16,dev192,greedy,登记预算)。
- 机械门(screen64 → dev192):每集、每方向 chrF++ 逐句均值差 ≥ 0 且语料差 ≥ 0,预算触顶数不增;通过者方读语义与盲读。
- holdout:封存,不读取、不入训练、不用于模型选择。
- 训练完成状态记 `COMPLETE_UNEVALUATED`,与质量通过分开;候选未过验收不替换任何可用模型。

## 追踪

- 本轮独立 Issue:#154;R39-R1 主 Issue #152(续作 Z01 BLOCKED 待 K03 决定,本轮任务定义已按 Owner 指示暂缓 7B 蒸馏,路由重读记录随后提交)。
