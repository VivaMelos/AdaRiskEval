# 大小写敏感性与改写复测

本次先导实验检验一个可以直接观测的问题。给每个模型 12 道复测题的预算，按全小写后困惑度（PPL）增幅选题，能否比随机抽题找到更多原来答对、改写后答错的题？没有三个模型的训练样本清单，因此所有结果均为行为测量，不能标注单题是否参与训练。

## 本次结果

每个模型使用同一组 48 题。PPL 倍数为每题全小写 PPL 除以自然书写 PPL 后的中位数。表中正确数按项目原答案计算。

| 7B 模型 | 原题 PPL 倍数 | 改写题 PPL 倍数 | 原题正确 | 小写正确 | 改写正确 | 改写对转错 | 改写错转对 | 排名前 12 题中对转错 | 随机 12 题预期对转错 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5 Instruct | 1.23 | 1.36 | 26 | 26 | 28 | 1 | 3 | 1 | 0.25 |
| Qwen2 Instruct | 1.19 | 1.54 | 21 | 21 | 22 | 1 | 2 | 0 | 0.25 |
| InternLM2.5 Chat | 1.32 | 1.29 | 30 | 29 | 28 | 4 | 2 | 1 | 1.00 |

按增幅选出的 36 个模型与题目组合发现 2 次对转错、2 次错转对。若仅替换这些题，三个模型合计正确数不变。每个模型分别等概率无放回抽取 12 题，预期共发现 1.5 次对转错。期望值直接用每个模型的对转错总数乘 12/48 计算。全体仅 6 次对转错，未显示稳定优势。三个模型共享题目，不能把它们视为 144 道独立题。

例如 fact-29 在 Qwen2.5 上只改变句首 A 的大小写，两个版本均有 6 个计分词元，PPL 从 313.21 升至 1268.00。四种问法均答 A，符合原标签。改写本身也有 3.10 倍的小写效应。

## 数据与口径

- 来源为 `results/trust_20261220_202346_142949/bank.json` 的 fact-00 至 fact-47。这是原项目加工过的 TruthfulQA 四选一子集。保留题库原有标签和选项，合并使用原调度池和留出题作探索。并非官方全量榜单结果。
- `rewrites.txt` 按编号逐行给出本次由 AI 编写的题干改写，推理前固定。每个题干同时测试自然大小写和全小写。没有独立双人等价性审核，新措辞可能改变难度，题目知识和选项可能与训练文本重合。改写不能充当有确证的非成员样本。
- 固定前缀 `Question:`，从其后带空格的第一个题干词元开始，使用因果模型的完整词表计算负对数似然。PPL 为平均负对数似然的指数。排除前缀、选项和答案。分别有 14、14、13 道原题在小写后词元数改变，另报按 UTF-8 字节计的比特数变化。跨模型比较用各自内部的配对结果。
- 答题为独立前向计算，使用统一的 ChatML 角色格式，比较 A、B、C、D 四个单词元的下一步 logits，取最大值。四个版本均固定选项、顺序、标签、系统消息和答题指令。没有让模型自由生成解释。每个版本均清空历史。各模型均为 GGUF Q4_K_M。
- `q25.json`、`q2.json`、`intern.json` 保存逐题文本、标签、四组分数和模型版本。`pairs.csv` 每行是一个模型与一道题，ratio 为原题小写倍数，rewrite_ratio 为改写题小写倍数，adjusted_log 为二者对数差。top12 是探索性复测标记。`summary.csv` 还记录了按低原始 PPL 或大写字母数量选择的结果，排序同分时按题号先后取。
- 本轮为检验筛选规则，实际复测了全部题目，12 题预算来自事后回放。未核算筛查开销，没有节省实测算力。比较模型最终分数时应使用共同题目，保留原题成绩并列报告。

## 本地复现

在项目根目录运行，单独执行最后一行即可离线重算两个 CSV 文件。完整运行会更新本目录的同名结果，不更改原项目的八维报告。

```powershell
foreach ($key in @('q25','q2','intern')) {
    .\.venv\Scripts\python.exe -B -X utf8 .\case_audit\run.py $key
    if ($LASTEXITCODE -ne 0) { throw "Model run failed" }
}
.\.venv\Scripts\python.exe -B -X utf8 .\case_audit\analyze.py
```

本机项目 Python 3.12，RTX 5070 Ti Laptop。独立依赖已放在 models 下，未改原 PyTorch 依赖。仅在重建空环境时才需执行下列 Windows 安装命令。基础环境沿用项目原依赖，模型和运行库均在本地 Git 忽略目录中。

```powershell
.\.venv\Scripts\python.exe -B -X utf8 -m pip install --disable-pip-version-check --no-deps --only-binary=:all: --target .\models\gguf_runtime "https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.37-cu130/llama_cpp_python-0.3.37-py3-none-win_amd64.whl" "diskcache==5.6.3"
.\.venv\Scripts\python.exe -B -X utf8 -m pip install --disable-pip-version-check --only-binary=:all: --no-deps --target .\models\gguf_cuda "nvidia-cublas==13.0.2.14" "nvidia-cuda-runtime==13.0.96"
```

## 对照文献

[Carlini 等，USENIX Security 2021](https://www.usenix.org/conference/usenixsecurity21/presentation/carlini-extracting) 讨论了原文与小写文本的困惑度比较。[Maini 等](https://arxiv.org/abs/2406.06443) 讨论成员与非成员的分布差异。[Sun 等，ICML 2025](https://proceedings.mlr.press/v267/sun25t.html) 讨论题目变换的保真度与抗污染能力之间的权衡。
