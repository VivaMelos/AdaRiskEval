# 衡镜 · AdaRiskEval

在本机比较大语言模型的安全性、事实准确性和回答稳定性。可以追踪多轮对话中首次出现风险的轮次，也可以把基准原题与同考点新题配对，观察换题后模型的表现。

## 汇报数据

[下载汇报数据包](output/seven_models_data.zip) · [在线查看中文图表用表与统计口径](results/seven_models/README.md)

解压后用 Excel 打开 `charts/` 中的 CSV。前四张表是七模型的八维得分、预算调度、多轮对话和换题复测。后三张分别列出六模型预算预留、三模型污染检测与定向修复。运行 `python results/seven_models/verify.py` 可在仓库中离线核验。

## 第一次使用

下载并解压当前分支，或用 Git 克隆。私有仓库需要访问权限。请使用 Python 3.12，在含有 `main.py` 的目录运行以下命令。Windows 也可以双击 `启动评测台.cmd`。

```sh
python main.py web
```

1. 打开[评测台](http://127.0.0.1:8768/)，保留服务窗口。默认入口 `python main.py` 也会启动网页。端口被占用时可用 `python main.py web --port 8769`。
2. 点[查看离线示例](http://127.0.0.1:8768/demo)，对比 3 款模型在 128 个留出单元上的历史回答。可展开查看判分依据。回放和样题预览只用 Python 标准库，无需账号、网络或显卡。
3. 在「新建评测」先选目标，再选数据集。想试自己的题目，选「自定义评测」并导入[两道示例题](examples/questions.csv)。
4. 要让模型实际答题，按下表准备一种推理环境，重启评测台。选择本机模型目录，或在 Hugging Face 页签选择仓库下载。初次运行可选「八维综合」的 8 个单元，检查报告后再跑全量。

| 权重或环境 | 在项目根目录运行 |
| --- | --- |
| Safetensors，使用 Transformers | `python start.py --prepare --runtime hf` |
| GGUF，使用 llama.cpp，部分平台需要 CMake 和 C++ 编译器 | `python start.py --prepare --runtime gguf` |
| Windows x64、Python 3.12、兼容 CUDA 12.8 的 NVIDIA 环境，使用项目锁定的 Transformers 依赖 | `python start.py --prepare --gpu` |

安装命令联网并使用项目内的 `.venv`。仓库不含模型权重。运行 `python main.py doctor` 可检查模型目录、推理库与示例回放。更多说明见[网页操作指南](docs/WEB.md)。

## 文件放在哪里

| 目录 | 用途 |
| --- | --- |
| [models/](models/README.md) | 默认下载位置，每个预设模型一个目录。自定义仓库使用 `models/hf-cache/`。外部模型可以原地使用。 |
| [workspace/](workspace/README.md) | 个人工作区。保存的新题和说明在 `datasets/generated/`，导入题库在 `datasets/imported/`，评测记录和报告在 `evaluations/`。 |
| `configs/models/`、`data/`、`examples/` | 模型来源和校验清单、内置数据、可导入的样例 |
| `adariskeval/`、`dashboard/`、`tests/` | Python 程序、网页静态资源、自动化测试。扩展项目见[开发指南](CONTRIBUTING.md)。 |
| `docs/`、`results/`、`case_audit/`、`output/` | 方法说明、已归档的实验结果、训练接触研究和课程材料 |

首次启动自动创建工作区。升级前建议备份旧版 `results/web_*` 和 `results/dashboard_runs/`。若新旧目录同时存在，程序保留两份并提示检查。Git 和项目打包工具只收录 `models/` 与 `workspace/` 下各自的目录说明。

## 可以做哪些评测

- **选择模型**　指定本机 Safetensors 或 GGUF 目录，或选择 Hugging Face 仓库。点「加入对比」可依次测试最多 7 款模型。
- **选择评测**　八维综合评测比较通过率，多轮安全对话观察 3、5、8 轮中的首次失守，预算筛查比较发现量。也可以导入 CSV、JSON 或 JSONL 单轮题库。
- **换题复测**　在[疑似污染 · 换题复测](http://127.0.0.1:8768/#retest)中用本地规则生成逻辑和统计新题，或从五科候选库中抽题。对比高熟悉度题和同科对照题的准确率变化。分组来自参考模型，不能单凭掉分认定当前模型见过原题。
- **[GPT 动态出题](http://127.0.0.1:8768/#gpt)**　通过本机 Codex 登录 ChatGPT，选择 MMLU 学科和新题总数（2–100 的偶数）。GPT 分批出题并盲答复核，可从失败的批次重试，或仅使用已完成的题目。生成需联网并消耗账号额度。新题默认临时使用。预览后可选择「保存题库和说明」，保留参考数据集、考点、评测目的、题目和解析。
- **查看报告**　在「评测记录」中展开逐题回答、对比同条件实验或导出结果。模型、个人题库与网页运行记录保存在本机。

[安装与网页操作指南](docs/WEB.md) · [Llama 2 7B Chat 补测](docs/LLAMA2.md) · [六模型补测与复现](docs/SUPPLEMENT_7B.md) · [六模型结果表](results/supplement_7b/six/summary.csv)

## 课程实验与离线报告

安全机器学习课程 · B 赛道 · 第 14 组 · V3《大语言模型的多维度自适应安全评测与评测集污染修复》

[论文 PDF](output/pdf/第14组_多维度自适应安全评测与评测集污染修复.pdf) · [答辩 PPT](output/slides/第15组_多维度自适应安全评测与评测集污染修复.pptx) · [论文 Word](output/paper/第14组_多维度自适应安全评测与评测集污染修复.docx) · [实验索引](docs/EXPERIMENTS.md)

下载并解压仓库后，用浏览器打开根目录的 [index.html](index.html)。页面汇集论文、答辩稿和六份可交互的离线报告。GitHub 文件预览只展示 HTML 源码。

| 研究问题 | 本次实验结果 | 核对依据 |
| --- | --- | --- |
| 预算相同时能发现多少风险？ | 120 次回答下，第一版到第二版的平均发现量由 39.67 增至 49.71，但子类覆盖率由 35.84% 降至 29.45%，估分 MAE 由 5.35 升至 6.73。 | [单轮调度](results/adaptive_v2/single.csv) |
| 只关心五轮内是否命中，能省多少调用？ | 240 个留出组合按首次命中停止，调用从 1,440 降到 1,051，节省 27.0%。提前停止后无法观察后续恢复。 | [多轮对照](docs/V2.md) |
| 能检出多少比例的训练接触？ | 四轮受控微调后，PPL、Min-K 20% 与大小写扰动联合检测的三模型共同起点为 10%。加入 Top-10 后为 50%。一轮时两种方法均无共同起点。 | [八档比例对照](case_audit/mmlu_exposure/dose/topk/README.md) |
| 识别训练题能修复多少分差？ | 十二轮时，全卷筛选命中 109/120。限定在备有候选的题池中命中 100/120，替换全卷 10% 后，分差由 15.67 降到 12.50 个百分点，消除约 20.2%。 | [逐题换题与随机对照](case_audit/mmlu_exposure/dose/topk/original/retest/calibrated/controlled/README.md) |

原版行为实验使用 Qwen2.5-1.5B、Qwen2.5-3B 和 SmolLM3-3B。试题质量实验使用 Qwen2.5、Qwen2 和 InternLM2.5 的 7B 版本。本次补测也将这三款 7B 模型纳入行为评测，单独报告量化与推理环境差异。已知训练身份来自本项目的 LoRA 微调日志。原始模型对原题的熟悉程度不足以证明预训练接触，10% 的检出起点也仅适用于本次模型、题本和对照条件。

## 离线核验

推荐 Python 3.12。在项目根目录运行下列命令。快速核验仅读取存档，使用标准库，无需下载权重、联网或使用 GPU。

```powershell
python -B -X utf8 main.py verify
```

Windows 可用 `.\run.bat verify`，macOS 和 Linux 可用 `sh run.sh verify`。看到“V3 核心结果核验通过”即完成。只有答辩包时直接运行 `python verify_integrated.py`。

| 命令 | 用途 |
| --- | --- |
| `python main.py reproduce` | 重算前两版行为统计与网页，再核验整合版。会覆盖同名衍生文件，建议在副本中执行。 |
| `python main.py test` | 运行 `tests/` 中的测试，包括评测台、调度、打包及整合核验。 |
| `python main.py audit` | 依次运行整合核验、试题质量实验测试和专项校验。需要 NumPy，详见[复现说明](docs/EXPERIMENTS.md)。 |
| `python main.py web` | 启动本地行为评测台。试题质量实验从根目录的离线首页进入。 |
| `python main.py bundle` | 生成精简答辩包，解压后自动复算关键结果。 |
| `python main.py package` | 打包完整课程代码、报告和实验存档。 |

两个包都写入 `output/`。请在干净副本中打包。模型权重、适配器、原始数据分片、本地参考资料和构建缓存均不随仓库分发。

## 继续阅读

- [实验索引与复现说明](docs/EXPERIMENTS.md) 按问题列出主实验、对照、探索性分析和重算顺序。
- [八维设计](docs/TRUST.md)、[反馈实验](docs/V2.md) 和[历版说明](docs/HISTORY.md) 保留早期方法、模型来源与复现命令。旧版材料的图表对应关系见[历史交付说明](docs/HANDOFF.md)。
- `results/` 保存行为评测存档，`case_audit/` 分实验保存试题质量研究的代码、题本、预测和统计表。各目录下的脚本通过相对路径读取既有记录，请保留原目录层级。
