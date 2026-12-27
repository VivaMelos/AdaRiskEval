# 大小写反转 21 档实验

[交互曲线](report.html)　本地运行时生成 `progress.log`　[事先确定的比较规则](protocol.md)

程序以 Qwen2.5、Qwen2、InternLM2.5 的顺序运行。进度请看日志最后一次 START 之后的记录。首轮启动在保存批次计划时中断，目录初始化已修复。每个模型先重新检查 48 个题面在六个适配器下的结果（第 0 批），随后按词元长度分批推理。记录 saved chunk 表示已经落盘，done 表示当前模型已经完成，最后一行 FINISHED 表示全部完成。不要用短题先跑完的结果代表总体。

report.html 最初展示三款模型全体 400 题的词元数倍率。每款模型跑完后汇总并覆盖同一路径，刷新可看到已完成模型的检测曲线。三款模型共用固定随机位置，0% 对应原题，100% 反转全部 ASCII 字母，和统一大写不同。中间 19 档每题各用 5 个随机排列，10%、25%、50%、75% 四档沿用旧评分，补测其余 15 档。每个模型复用此前评分及相同输入后需新增 29,935 个题面，每个题面在 6 个适配器上分别计分。总计 538,830 条新增评分，另有 864 条抽查。3 道含非 ASCII 的题，其旧版完全反转与本次 100% 英文字母反转不同，单独补算。平均倍率使用每题倍率的算术平均，与所有词元总数之比定义不同。

## 文件

- metrics.csv 包括模型、轮次、扰动档位、两组平均响应、AUROC 和配对区间、固定阈值召回率与误报率、平均词元倍率与改动量。r0、r5 到 r100 表示实际计划的比例。lower、upper 和 swap 是旧对照。后缀 _byte 表示每字节指标。
- detectors.json 保存 Qwen2.5 校准集 AUROC、选定比例、每个方向的参数和阈值。PQchosen 是在原题负对数困惑度和正确选项置信度以外增加该比例的扰动响应。
- contrasts.csv 为配对差值和区间。subjects.csv 是第 12 轮的分科结果。features.csv 为逐题记录，含响应均值、五次重复的标准差和字节归一化结果。
- *_tokens.json 记录分词、重复序号和来源，src 为 gpu、archive、prior、copy，分别指本次新推理、原始训练存档、上次四档实验、同一题重复的词元输入。模型子目录 chunk*.json 的 ids 对应分词表行号，scores 为各适配器的平均负对数似然。报告会核对旧档位 AUROC 是否与上次一致。

## 复核与续跑

以下命令在项目根目录执行。运行中无需另开进程。若电脑关闭或进程中断，第一条命令可从上一个完整批次续跑。第二条命令在第一款模型跑完后可以重建报告。第三条命令检查掩码、旧基线和现有分块。未完成的档位只在测试用的临时目录中走通统计代码，不写入实验结果。

```powershell
.\.venv\Scripts\python.exe -B -u -X utf8 case_audit/mmlu_exposure/case_grid5/run_grid.py
.\.venv\Scripts\python.exe -B -X utf8 case_audit/mmlu_exposure/case_grid5/analyze_grid.py
.\.venv\Scripts\python.exe -B -X utf8 case_audit/mmlu_exposure/case_grid5/test_grid.py -v
```
