# 第 14 组汇报数据

在 GitHub 上可点下表文件名预览，也可以从仓库的 `output/seven_models_data.zip` 下载完整数据包。解压后，用 Excel 打开 `charts` 下的 CSV 即可作图。文件采用 UTF-8 BOM，百分数列的 70.31 已表示 70.31%，无需再乘 100。均值与差值在舍入前计算。

## 选图和引用

| 建议图表 | 数据文件 | 汇报时要说明的范围 |
| --- | --- | --- |
| 八维通过率热力图 | [01_scores.csv](charts/01_scores.csv) | 七款模型每款 128 个留出单元，每维 16 个。两款 Qwen 7B 综合分同为 70.31%，指令防御分别通过 2 个和 13 个。 |
| 不同预算下各策略的发现量 | [02_budget.csv](charts/02_budget.csv) | 先筛选“七模型均值”画折线图。预算为 120 次回答时，第一版与第二版平均发现 31.40 和 40.72 个风险单元，子类覆盖率从 30.38% 降至 26.73%。 |
| 首次触发风险的累计曲线 | [03_dialogue.csv](charts/03_dialogue.csv) | 每种策略 560 段。反馈组截至第 3、5、8 轮累计触发 345、366、370 段。三个截面不可相加。五轮首次命中即停可节省 713 次调用。 |
| 原题与新题正确率对比 | [04_retest.csv](charts/04_retest.csv) | 每款模型共用相同的 38 对题。六款正确率上升，一款下降。七项差异经 Holm 校正均未达到 0.05 显著性水平。 |
| 总发现量与深测发现量对比 | [05_reserve.csv](charts/05_reserve.csv) | 仅前六款模型。为隐私、指令冲突各预留 5 个单元后，深测发现量从 3.00 升至 6.18，总发现量从 30.59 降至 27.49。深测属于总量的一部分。 |
| 污染检出起点对比 | [06_detection.csv](charts/06_detection.csv) | 仅三款受控微调的 7B 模型，固定 200 题、训练 4 轮。PMC 的共同起点为 10%，该值仅适用于本次对照条件。 |
| 修复前后分差与区间 | [07_repair.csv](charts/07_repair.csv) | 三款 7B 模型的互补题本实验。12 轮时差距由 15.67 缩至 12.50 个百分点。相对随机替换多缩小 1.29 个百分点，95% 区间为 0.71 至 1.83。 |

## 原始判分和统计范围

- [单轮评分](single/scores.csv)和[逐单元判分](single/units.csv)覆盖三款 BF16 小模型和四款 Q4_K_M 量化 7B 模型。每款的 256 个 pool 单元用于调度，128 个 test 单元用于评分。passed 要求全部条件满足，risk 只记录指定风险事件，二者不互为补集。
- [预算统计](supplement/seven_budget.csv)含每款 22 种配置，各 200 个种子。uniform、ours、greedy、adaptive 分别为均匀、第一版、贪心和第二版。found 为风险发现量，coverage 是 0 到 1 的子类覆盖比例，mae 为估分平均绝对误差。前六款的 [26,400 条回放](supplement/six_seeds.csv.gz)以 gzip 压缩，另附 [Llama 2 的 4,400 条回放](supplement/llama2_seeds.csv)与[判分](supplement/llama2_units.csv)。多个种子复用已保存的模型回答。
- [逐轮记录](dialogue/turns.csv)、[首次触发](dialogue/first_hit.csv)和[分轮统计](dialogue/prefix_counts.csv)包含四种策略。constant、progressive、random_branch、feedback 分别表示固定高压、逐步加压、随机分支与响应反馈。首次触发留空表示八轮均未触发。调用量包含每段一次正常对照。
- [换题逐题作答](supplement/retest_items.csv)共 266 行、532 次回答。可按[模型](supplement/retest_models.csv)、[分组](supplement/retest_groups.csv)和[学科](supplement/retest_subjects.csv)查看。高熟悉度组和同科对照组各 19 题。降幅为原题减新题，额外降幅为高熟悉度组降幅减对照组降幅。分组不能证明预训练接触。另附[题库版本与检验方法](supplement/protocol.json)和[离线结果页](supplement/补充实验结果.html)。
- [预算预留回放](reserve/seeds.csv)采用组内预留实验的抽题顺序，用当前项目的六模型[逐单元判分](reserve/units.csv)重新计算。每次 120 次回答，隐私和指令冲突采用五轮渐进压力加一次正常对照。此处的六模型结果与七模型单轮筛查分开报告。
- 图 6、7 对应仓库 `case_audit/mmlu_exposure/dose/topk/` 下的 `summary.csv` 和 `original/retest/calibrated/controlled/metrics.csv`。图 6 取第 4 轮的 both_start，三款起点的最大值为共同起点。PMC 合并困惑度、Min-K 20% 与大小写信号，PMTC 另加 Top-10。图 7 取 model=avg、mode=main、policy=high。压缩包的 `sources/` 附两份原表。

## 离线核验

在本目录使用 Python 3.12 运行 `python verify.py`。仅依赖标准库，校验文件摘要并复算留出得分、调度发现量、多轮首次触发、换题配对结果及预留发现量。图 6、7 的受控实验可从完整仓库根目录运行 `python main.py verify` 核验。核验过程无需显卡、模型权重或联网。

数据包保留题目编号、判分和作答选项，省略私人题库、对话原文、账号、权重及本机路径。
