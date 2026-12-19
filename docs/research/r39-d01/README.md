# R39-D01 · K64 保留候选与 Hy-MT3 稠密模型的中缅互译原生对比

**MT_PRUNING_R39_D01_DENSE_REFERENCE_COMPARISON** · 计划 v1 · 2026-12-20（+0630）

Owner 方向（2026-12-19）：裁剪线完成 R38-R8 后停止；随后把裁剪后的 K64 保留候选与官方
Hy-MT3-1.8B、Hy-MT3-7B 在中缅双向互译上作对比。本文件和 [`dense_plan.py`](../../../scripts/r39_dense/dense_plan.py)
在任何稠密模型输出存在之前写定；代码身份以提交为准。

## 问题

同一批 zh-my / my-zh 行、同一条提示规则、贪心解码下，官方稠密 Hy-MT3-1.8B 与 Hy-MT3-7B 相对
K64 保留候选（N0）和原始 K128（T0）各处于什么位置。这是一次**描述性对比**：不采用任何模型，
不套用也不放宽裁剪线的任何门槛，也不是独立资格——两个面板都是已暴露的开发集。

## 臂

| 臂 | 模型 | 文件字节 | 来源 |
|---|---|---:|---|
| T0 | 原始 K128 Q4_K_M（参照，复用） | 18,236,702,240 | 既有原生输出 |
| N0 | K64 Fusion Q4MP，保留候选（复用） | 11,294,002,976 | 既有原生输出 |
| T1 | K96 swap8 Q4（背景，复用） | 13,933,995,680 | 既有原生输出 |
| D7Q8 | Hy-MT3-7B Q8_0 | 8,725,748,608 | `tencent/Hy-MT3-7B-GGUF`，固定 revision |
| D7Q4 | Hy-MT3-7B Q4_K_M | 5,145,531,232 | 同上 |
| D18Q8 | Hy-MT3-1.8B Q8_0 | 1,908,528,448 | `tencent/Hy-MT3-1.8B-GGUF`，固定 revision |

内容哈希、tokenizer 文件哈希、参照输出文件哈希、运行时与协议哈希都在 `dense_plan.py`。
N0 取未调优的 K64 Fusion：它是唯一能走原生路径的 K64 候选；B01@128 是 torch 侧适配器，
在 R7 的屏幕行和 F01 新行上都不优于 N0，且无法与原生输出配对。

## 面板与复用

| 面板 | 行 | 参照输出 | 用途 |
|---|---|---|---|
| native200（FLORES 200 句） | 100 zh-my + 100 my-zh（另 2 条重复请求） | K128：`r30-wide-fd600-v1`；N0：`r32-anchor-fusion-native200-v1` | 研究门槛面板 |
| dev192（R7 开发面板，含 SCREEN-64） | 96 + 96 | T0/N0/T1：R7 原生批次（N0 已覆盖全部 192 行） | 开发面板与语义正误标注 |

K128/K64 的输出一律复用，不重跑。分析前参照臂必须先复现已发表数字
（native200：40.069283 / 22.135310 与 37.11044949691679 / 19.43251940126127；dev192 见 `ANCHORS`），
且 native200 上存档的逐句分数必须与项目 chrF++ 实现在存档答案上的重算一致，否则分析拒绝读稠密臂。

## 规则（冻结）

- **提示**：模型卡 Default Translation 模板（`mtpruning.corpus.build_prompt`，中文源用中文提示、
  其余用英文提示，源文加反引号），用被测模型自己的对话模板渲染，以 token 数组发送；模板文本之外不加任何
  特殊符（三个模型的对话模板都自带起始符，官方 GGUF 文件头声明 `add_bos_token=false`，tokenizer 默认也
  不补），与 K128/K64 提示当初的渲染方式（`build_panels.py`）相同。每一行先用 K128/K64 tokenizer 复现
  面板里 K128/K64 的提示 token，复现一致才接受对应的稠密提示。
- **解码**：冻结的原生贪心协议（temperature 0、top-k 1、top-p 1、seed 0、关前缀缓存、无惩罚），
  词表上界与结束符换成被测模型的。词表上界取 GGUF 文件头的 token 数（7B 为 128167，HF tokenizer 只有
  128166 个 id），结束符为 GGUF 声明的 eos（1.8B：120020；7B：127960）；worker 在每批开始时读文件头核对
  架构、token 数、起始/结束符与 `add_bos_token=false`，不符则批次不启动。
- **上限**：native200 每臂 640，与此前各臂相同；dev192 不低于 K128/K64 在该行的上限，且不低于
  稠密 tokenizer 下参考译文 token 数加 48。
- **运行时**：K64 原生测量所用的钉死 flex llama.cpp 服务（T1、N0、native200 Fusion 同一运行时），
  全层在 GPU（worker 读服务日志里的 `offloaded n/n layers to GPU` 并要求两者相等，否则批次失败），
  每批一个服务，每臂一个不复放批次。
- **指标**：按面板与方向给出逐句 chrF++ 均值、结束方式与触顶数、数字多重集标志；每个稠密臂对
  N0 与 T0 的配对差值（改善/变差/相同计数、按家族 1000 次自助法 95% 区间）；解码速度、prefill
  耗时与显存。
- **语义**：SCREEN-64 上由一名作者按 R7 的类定义为稠密输出标注 correct / minor / major，与 T0、
  N0 已有类别对照。单人标注、64 行开发行，不是独立金标。

## 执行

```bash
# 1. 模型文件（仅网络与磁盘）：/home/cc/mt-ops/r39-d01/download_dense.sh，校验后写 manifest.json
# 2. 提示词（CPU，需 transformers）：python -I -B scripts/r39_dense/prepare_prompts.py --version 1
# 3. 冒烟（每面板每方向 1 行）与整批，排在 R8 屏幕队列之后，经共享租约；chain.sh 依次跑 D7Q8、D7Q4、
#    D18Q8，遇非预期结束即停；冒烟结果人工看过之后才发整批：
bash scripts/r39_dense/chain.sh SOURCE_DIR COMMIT smoke r8l01-screen3.service
bash scripts/r39_dense/chain.sh SOURCE_DIR COMMIT native ''
# （单臂：queue.sh SOURCE_DIR COMMIT PHASE ARM VERSION [WAIT_UNIT]）
# 4. 分析（CPU）：python3 -I -B scripts/r39_dense/analyze.py --version 1 --name v1 [--marks MARKS.txt]
python -m unittest discover -s tests/r39_dense -t .
```

队列单元名不得匹配 `^r[0-9]+-`（共享租约会把这种名字当作运行中的波次并拒绝别的批次）。
原始文本与 token 只留在 V100；仓库只保存哈希、计数和分数。

## 结果

待冒烟与整批结束后填写：`analysis.json` 的路径与哈希、各面板各方向的 chrF++ 表、配对差值、
SCREEN-64 类别、速度与显存。

## 不做与未证明

不训练、不微调、不引入新数据；不读受保护集（#13 FINAL_NEW、F01、holdout）；不改裁剪线的任何
模型文件。稠密模型只是官方发布的 GGUF，未做任何面向中缅的微调；本对比说明的是零样本位置。
