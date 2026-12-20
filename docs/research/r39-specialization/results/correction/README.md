# R39-DENSE-R1 · #152 补跑交接

本更正承接 [#153 的独立审核](https://github.com/kaicreator-mm/mt-pruning-platform/pull/153#pullrequestreview-6432002966)，仅更正状态解释，原始回执、采样及其 SHA 保持原样。适用范围为研究。修复提交的实现者不得自行宣告该提交的独立审核通过。

## 更正后的执行状态

| 环节 | 本轮证据能支持的结论 | 后续动作 |
|---|---|---|
| D01/D02/D03 | 结构、来源及快照可追溯。D02 语义核验、D03 可训练子集的证明不足 | 按用途、原始行、语义组补证。未核实、未决、孤项均不得计为可训练 |
| P01/P02 | 基座开发读数、技术更新及重载过程可追溯 | 保留两种原模型。历史训练步不授予数据资格 |
| F01/F02/E01/E02 | 实测保留为探索性证据。八个负结果不构成正式训练质量裁决 | 没有新候选，未证明记忆收益，停止相同配置的重复训练 |
| K01 | 历史集受 #95 限制，新教师生成被本批主动推迟 | 只选本地原始 7B，核验 fit 源后分批生成。K02/K03 等新教师数据 |
| L01/L02 | L01 未执行，L02 原跳过记录不能作为已完成的依赖 | L01 独立准备，L01 通过且 K01 已终态时可按有教师或 CE 对照分流 |
| X01/Q01/Q02/Z01 | 未晋级，Q 未执行。Z01 原报告已交付，完整执行仍有未处置项 | 重新汇总时 L01 仍缺则报告 BLOCKED。禁止从旧跳过记录推导本轮终态 |

审核指出过的 E02 早期 dev_probe 键匹配、空租约批次和配对规则变更继续留档。本修复不追认历史数据资格。后续重算必须使用新文件名或独立结果目录，旧 gate 和旧 marks 只作历史复算。新 marks 经 f01_read.py bind 绑定两个记录文件的摘要，拒绝只提供裸列表。SCREEN-64 合计最多一个新增 major，dev192 合计为零，两个方向均需完整。

## 供本地 agent 执行

先同步 PR 最新精确提交，保留原工作位及缓存。使用 V100 的真实 Python 环境。每次补跑使用新的 RUN 目录，重新进入会话时恢复同一路径。下列命令均在仓库根目录执行。

```bash
P="$HOME/venvs/mt-r39-dense-r1/bin/python"
S=scripts/r39_specialization
RUN="$HOME/.cache/mt-pruning/r39-i152-resume-$(git rev-parse --short=12 HEAD)"
umask 077
mkdir -p "$RUN"
"$P" -I -B docs/research/r39-specialization/check_dag.py
CUDA_VISIBLE_DEVICES='' "$P" -I -B -m unittest discover -s tests/r39_specialization
"$P" -I -B "$S/admission.py" --prepare "$RUN/queue"
```

已备好的队列在 $HOME/.cache/mt-pruning/r39-i152-review-564bc2b7c668，使用该队列可省略 --prepare。核对 summary.json 后继续使用，勿覆盖。只在 V100 依据 members 的 id 关联 r39-r1-data/d03-v2/rows.jsonl 中相应 IN_DATASET、fit、pair 的原始记录。每个用途取队列子集另存到 RUN。保留 snapshot_sha256、purpose 及每个 unit 原样。逐项记录实际 reviewer、evidence 和 checks，决定为 ACCEPT 或 REJECT。保留可复核的本地证据，禁止批量自签 PASS。未完成核验的项目留在原队列。对照两变体必须整体处置。按方向、轨道、能力分层，建议首批每方向核验 32 条 teacher_source 和 8 组 loop，按可核验量调整。数量是起步建议，未改变门槛。

```bash
export R39_TEACHER_SOURCE_REVIEW="$RUN/teacher_source.reviewed.json"
export R39_LOOP_REVIEW="$RUN/loop.reviewed.json"
export R39_TEACHER_SOURCE_REVIEW_SHA256="$(sha256sum "$R39_TEACHER_SOURCE_REVIEW" | cut -d' ' -f1)"
export R39_LOOP_REVIEW_SHA256="$(sha256sum "$R39_LOOP_REVIEW" | cut -d' ' -f1)"
"$P" -I -B "$S/admission.py" --check teacher_source
"$P" -I -B "$S/rerun.py" K01 --out "$RUN/K01"
"$P" -I -B "$S/admission.py" --check loop
"$P" -I -B "$S/rerun.py" L01 --out "$RUN/L01"
```

两路独立执行。将核验清单 SHA 固定在本批回执，恢复时读取已固定的值。SFT/索引分别读 R39_SFT_REVIEW 和 R39_INDEX_REVIEW 及对应 _SHA256。未经核验的原 E01 索引不得用于新训练。核验记录是可追溯依据，程序不能代替双语判断。

### K01

先完成上述 CPU 预检。仅在 #27 真实租约内执行下面的工作命令，外部运行器负责限时、释放和读回。每批最多 180 分钟，按实际耗时调整行数。未运行时不要占卡。以下命令一次最多追加 16 条，可在同一计划上恢复。

```bash
"$P" -I -B "$S/rerun.py" K01 --out "$RUN/K01" --generate 16
```

逐行输出仍是候选。核查 EOS、遗漏、数字单位、否定、实体、角色和流畅度。保留坏例与拒绝原因。基于同源参考和统一评分筛选双向子集，比较原参考与教师的语义表现，再决定是否扩大。通过后才能交给 K02，1.8B 对照需同源、同更新预算。不得自动把原版 7B 的输出当作更强教师回灌给自己。

### L01

本次交接覆盖输入和计划。由本地 Builder 在单独工作位实现、运行实际结构资格测试。使用原始 Hy-MT3-1.8B，按完整 fit 对照组的扰动信号选一个 2–4 层连续窗口，先做一次额外访问。先登记 OFF、直接 Adapter、等参数等计算非循环对照。核验零输出初始化、首次等价、按逻辑访问隔离 KV、完整前缀与增量解码、非零可学习梯度、重载、实际计算与显存。CPU 实现和样本复核可与 K01 并行，GPU 任务按 #27 串行。通过后才考虑 L02。

### 退出和证据

新节点回执绑定提交、数据与用途清单 SHA、实际命令、实验资源、原始证据位置、失败和恢复点。每次尝试写经验。仅在 #152 回写摘要、散列和下一入口，不上传原文、权重和 token。保持 #95、ALT110、holdout、受保护评测和 #13 的范围，不重复已否定的实验，不自动合并、发布或换模型。
