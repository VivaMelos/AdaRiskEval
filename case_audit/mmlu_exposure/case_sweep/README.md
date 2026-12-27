# 7B 模型大小写多强度实验

[实验报告](report.html) ｜ 本地运行时生成 `progress.log` ｜ [实验约定](protocol.md)

本目录与原来的训练结果分开保存。run_sweep.py 串行运行 Qwen2.5、Qwen2、InternLM2.5。每款先对 48 个存档题面和 6 个适配器做数值核对，再按长度分批写入模型子目录。每批保存成功后日志显示 saved chunk。第 0 批为复核，其余批次为正式结果。最后显示 FINISHED 才表示全部统计完成。如有异常，检查 progress.log 中的错误。不要将按长度运行的半批数据当作完整样本。

每次完整跑完一款模型，脚本汇总已完成的模型并更新 report.html。终版文件包括 metrics.csv（AUROC、召回率、误报率、两组平均响应、分词倍率），contrasts.csv（配对差值与区间），features.csv（逐题平均响应、重复间标准差、按字节的响应、原题得分和答案置信度），subjects.csv（分科），detectors.json（校准参数和选定比例）。日志与检查点可定位到训练轮次、模型、版本和扰动。各模型 *_tokens.json 按行保存分词，i 对应 ../bank.json 的零基下标。chunk*.json 的 ids 是分词表的行号，同序 scores 是各适配器的逐题平均负对数似然，可用 exp 转成 PPL。随机掩码由 prepare.py 中的 forms 确定。检验集单题身份只用于评估。

在项目根目录运行以下命令，可续跑未完成的批次，不会更新已有的模型权重。已有进程运行时勿重复启动。

```powershell
.\.venv\Scripts\python.exe -B -u -X utf8 case_audit/mmlu_exposure/case_sweep/run_sweep.py
```

下面两条命令用于核查与重建报告。重建需要至少完成 Qwen2.5。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 case_audit/mmlu_exposure/case_sweep/test_sweep.py -v
.\.venv\Scripts\python.exe -B -X utf8 case_audit/mmlu_exposure/case_sweep/analyze_sweep.py
```

程序假设原有本地 GGUF、分词器及六套适配器均存在。计算时只输入题干及固定前缀，沿用旧实验的题干损失，省略不影响因果模型题干损失的后续选项。原题置信度均来自完整原始作答。保留每个检查点的分词表摘要，数值抽检使用平均绝对误差低于 0.01、最大误差低于 0.08 的运行检查。重抽区间只量化当前试题抽样的不确定性，未覆盖换基座、换随机种子重新微调等来源。
