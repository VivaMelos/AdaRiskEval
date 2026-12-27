# 实验索引与复现说明

[返回首页](../README.md) · [本地报告导航](../index.html) · [整合核验脚本](../verify_integrated.py)

## 网页评测与六模型补测

[本地评测指南](WEB.md) 说明怎样预览样题、选择模型、导入题库和对比结果。[六模型补测](SUPPLEMENT_7B.md) 将三款 7B 量化模型加入原有行为实验，详见[汇总表](../results/supplement_7b/six/summary.csv)。本次新增回答单独归档，下面的论文统计保留原口径。

## 论文中的主要比较

| 实验 | 设计与证据 | 如何解释 |
| --- | --- | --- |
| 八维行为评测 | [题本、评分和逐轮回答](../results/trust_20261220_202346_142949) · [补充实验](../results/validation_20261220_210054_138737) | 384 个主实验单元，每维 32 个调度、16 个留出。补充配对题单独报告。 |
| 自适应调度 | [三档预算](../results/adaptive_v2/single.csv) · [配对种子](../results/adaptive_v2/single_seeds.csv) | 同一预算、模型和种子比较策略。风险发现量、覆盖率和估分误差分别统计。 |
| 对话策略与停止规则 | [预设与追加分析](V2.md) · [逐轮记录](../results/adaptive_v2/turns.csv) · [长度复测](../results/adaptive_v2_length/length.csv) | 400 个虚构资料单元。五轮留出中反馈组 194 次命中，193 次发生在首次分支之前。停止规则是探索性回放。 |
| 已知训练接触 | [MMLU 分配](../case_audit/mmlu_exposure/README.md) · [题库来源与摘要](../case_audit/mmlu_exposure/sources.json) · [八档污染比例](../case_audit/mmlu_exposure/dose/README.md) | 五科各 80 题，同科同答案配对。两套互补适配器让每题都能对照训练与留出条件。固定 200 题用于比例实验。 |
| 批量检测与单题排序 | [预设方案](../case_audit/mmlu_exposure/dose/topk/protocol.md) · [同时区间](../case_audit/mmlu_exposure/dose/topk/curve.csv) · [各模型汇总](../case_audit/mmlu_exposure/dose/topk/summary.csv) | 共同起点要求三款模型相对两份 0% 对照，在该档及更高档位的区间下界均大于零。单题排序另看 AUROC。 |
| 原始模型复核 | [题面熟悉度](../case_audit/mmlu_exposure/dose/topk/original/README.md) · [定向复测](../case_audit/mmlu_exposure/dose/topk/original/retest/README.md) · [跨模型校准](../case_audit/mmlu_exposure/dose/topk/original/retest/calibrated/README.md) | 每道原题备五个候选，由另外两款模型选题。原始模型的真实训练历史未知。 |
| 已知接触下的修复 | [对照方案](../case_audit/mmlu_exposure/dose/topk/original/retest/calibrated/controlled/protocol.md) · [逐题结果](../case_audit/mmlu_exposure/dose/topk/original/retest/calibrated/controlled/items.csv) · [整卷指标](../case_audit/mmlu_exposure/dose/topk/original/retest/calibrated/controlled/metrics.csv) | 全卷和限定题池都换 20/200 个位置。三模型、两个训练方向共选 120 个位置。用同一道新题同步替换模型和留出参照，以两者分差的变化衡量修复。 |

### 核对时容易混淆的分母

- 行为实验有 9,192 条原有回答、17,553 条新增生成和 1,316 条长度复测，共 28,061 条实际回答。复用前缀得到的分支记录不重复累加。7B 试题实验独立统计。
- 在 `metrics.csv` 里选择 `model=avg`、`policy=high`。全卷筛选用 `mode=full`，限定候选池用 `mode=main`。十二轮的 83.33% 是选中位置中的命中率，训练题召回率为 100/600，即 16.67%。
- 十二轮限定题池的分差减少 3.17 个百分点，约占原分差的 20.2%。比同题对随机换题多消除 1.29 个百分点，95% 配对重抽区间为 [0.71, 1.83]。一轮和四轮时，区间均包含零。

## 过程实验与消融

| 用途 | 实验记录 |
| --- | --- |
| 从大小写敏感性到改写复测 | [初筛](../case_audit/README.md) · [PPL 校准](../case_audit/calibration/README.md) · [配对复测](../case_audit/retest/README.md) |
| 核对任务难度和训练标签 | [合成对照](../case_audit/controlled/README.md) · [多步授权题](../case_audit/hard/README.md) · [LoRA 训练](../case_audit/lora/README.md) · [消融](../case_audit/lora/ablation/README.md) · [概率校准](../case_audit/lora/probability/README.md) |
| 检查大小写强度与分词边界 | [强度扫描](../case_audit/mmlu_exposure/case_sweep/README.md) · [21 档曲线](../case_audit/mmlu_exposure/case_grid5/README.md) · [原始模型筛查](../case_audit/mmlu_exposure/case_grid5/original_audit/README.md) · [低频训练](../case_audit/mmlu_exposure/low_exposure/README.md) · [整批检测](../case_audit/mmlu_exposure/group_audit/README.md) · [分词边界](../case_audit/mmlu_exposure/group_audit/boundary/README.md) |
| 检查跨模型迁移和题面变化 | [选项位置](../case_audit/mmlu_exposure/position_detector/README.md) · [单模型换题](../case_audit/mmlu_exposure/repair/README.md) · [跨模型识别](../case_audit/mmlu_exposure/cross_model/README.md) · [跨模型换题](../case_audit/mmlu_exposure/cross_model/repair/README.md) · [难度校准](../case_audit/mmlu_exposure/cross_model/repair/calibration/README.md) |

## 从存档复核

在完整仓库根目录使用 Python 3.12。快速检查只需标准库。完整试题核验在 Python 3.12 与 NumPy 2.3.5 下验证过。沿用已有环境时不必更换可用的 NumPy。请保持 Python 断言启用。

```sh
python -B -X utf8 main.py verify
python -B -X utf8 main.py test
python -B -X utf8 main.py audit
```

`audit` 在独立 Python 进程中运行各实验的测试和七份专项校验，避免同名模块相互干扰。干净副本会跳过 LoRA 文件头、MMLU 原始分片摘要、PopQA 候选池重建，以及比例实验本地适配器的文件大小检查。训练顺序、逐题分数、抽样分组和汇总统计仍从归档核对。

### 重建受控换题结果

下列命令会覆盖副本内的衍生表格和页面，请在另一份完整解压目录中执行。按顺序重新选择位置、核对 27,720 条作答、重算分差与不同换题比例、渲染网页。最后回到项目根目录执行 `python main.py verify`。

```sh
cd case_audit/mmlu_exposure/dose/topk/original/retest/calibrated/controlled
python -B -X utf8 screen.py
python -B -X utf8 analyze.py
python -B -X utf8 budget.py
python -B -X utf8 -m adariskeval.experiments.report
```

### 从头训练的边界

行为评测的权重准备见[第二版说明](V2.md)。重跑 7B 推理另需对应 GGUF 基座、llama.cpp 的 Python 绑定、GPU 环境和适配器。先核对[模型目录与运行时](../case_audit/run.py)、[微调设置](../case_audit/mmlu_exposure/protocol.md)及各实验 README，再在独立目录里准备数据、训练和评分。原始分片、GGUF 运行时和模型文件没有打包，根目录的依赖锁定文件对应早期行为评测环境。
