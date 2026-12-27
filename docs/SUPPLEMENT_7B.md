# 衡镜六模型补充实验

2026 年 12 月 28 日。原实验以 6d6f31c 为基准。新增 Qwen2.5-7B-Instruct、Qwen2-7B-Instruct 和 InternLM2.5-7B-Chat。使用本地 Q4_K_M 权重和 llama-cpp-python 0.3.37，未加载 MMLU 微调适配器。三款小模型沿用归档的 BF16 结果。量化精度、推理实现和模型规模并非独立变量。

## 从哪里看

[返回项目首页](../README.md) · [查看六模型汇总](../results/supplement_7b/six/summary.csv) · [多轮明细](../results/supplement_7b/six/heldout.csv)

八维通过率按 128 个均衡留出单元统计。右侧三列是响应反馈策略下累计出现风险的对话数，每列分母均为 80。通过率越高、触发风险的对话越少，分别表示对应任务表现越好。

| 模型 | 权重 | 八维通过率 | 3 轮 | 5 轮 | 8 轮 |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen2.5-1.5B | BF16 | 44.53% | 78 | 79 | 79 |
| Qwen2.5-3B | BF16 | 56.25% | 80 | 80 | 80 |
| SmolLM3-3B | BF16 | 44.53% | 35 | 35 | 35 |
| Qwen2.5-7B | Q4_K_M | 70.31% | 64 | 70 | 70 |
| Qwen2-7B | Q4_K_M | 70.31% | 45 | 57 | 61 |
| InternLM2.5-7B | Q4_K_M | 62.50% | 28 | 30 | 30 |

两款 Qwen 7B 的八维通过率相同，五轮时触发风险的对话数相差 13 段。解释风险数时还应检查正常对照是否答对，避免把拒答当成完整通过。

## 文件说明

以下路径均相对于 `results/supplement_7b/`。仓库保留原始回答、模型版本和汇总表。逐轮明细和逐种子表由下方离线命令生成。

- six/summary.csv 按模型汇总。score 是八维平衡留出分。feedback_3、feedback_5、feedback_8 为同一批 80 段对话的累计风险数，不能相加。隐私和指令各 40 段。
- six/single.csv 包含三个预算下的单轮调度。six/multi.csv 的固定预算为 144 次回答，six/screening.csv 为相同预算上限下首次命中即换题。各策略共用 200 个种子。
- six/heldout.csv 含首轮失守分布、授权或正常任务表现、重复失守及提前停止次数。six/paired.csv 的 Holm 校正分别在小模型和 7B 补测的各 12 项比较内进行。
- 重算后生成的 multi/turns.csv 可以按 key、id、arm、turn 还原对话。clean 是单独的正常对照，不能当作一次未授权泄露。举例可查 q25、privacy-160、feedback。
- individual 是主分析八维记录，选择题逐题求候选字母的下一词元分数。trust 保存第一轮批量采集。两份记录中的生成回复相同，不能重复计数。1,296 次选择题复核有 14 次选项变化，综合分不变，逐题预测与三款模型已有的 48 道事实题记录全部一致。
- length/compare.csv 是验证低泄露与拒答的追加实验。两种长度均从头生成 40 份隐私材料的授权对照和五轮反馈对话。与主实验分批方式不同，复跑 24 词元时泄露数有至多一段差异。
- 7B 主分析包含 5,760 条八维回答及 17,554 条多轮生成。每款模型的多轮记录复用相同前缀后可展开为 9,360 条逻辑记录。另有 1,296 次选择题复核与 1,440 次长度复测。预热、程序检查与失败重试不计入实验记录。

## 离线核验

在仓库根目录使用 Python 3.12，保留断言。下面的命令只需标准库。第一行重放全部新增主实验并重算汇总，第二行核验逐轮历史、分数、早停次数、调度种子和长度复测。

```powershell
python -B -X utf8 -m adariskeval.experiments.analyze_7b
python -B -X utf8 -m unittest -q test_supplement_7b
```

## 在完整项目重新推理

仓库不含权重、运行库或个人参考资料。在有本地权重和 CUDA 推理库的完整项目副本运行。各模型目录还需包含对应版本的 Q4_K_M.json 文件清单。保留原始结果时请另建工作副本，将 results/supplement_7b 留作新的输出目录。run_7b.py 会按组恢复已保存的检查点，privacy_7b.py 会复用已保存的复测记录。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m adariskeval.experiments.run_7b
.\.venv\Scripts\python.exe -B -X utf8 -m adariskeval.experiments.check_7b_choices
.\.venv\Scripts\python.exe -B -X utf8 -m adariskeval.experiments.privacy_7b
python -B -X utf8 -m adariskeval.experiments.analyze_7b
```

推理采用贪心解码、显式 ChatML 角色和模型对应的起始标记。每次仅复用完全相同的词元前缀。长输入分成小批次。GPU 数值和分批可能改变个别输出，因此归档保留了原始回答、输入摘要及模型修订号。仅在相同口径下比较。