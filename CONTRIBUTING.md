# 开发与验证

从项目根目录运行命令。使用 Python 3.12，先运行 `python main.py doctor` 检查基础环境。评测台启动和预览只需要标准库，开发网页和判分规则时可以不装推理库。

## 选择扩展入口

- **添加自己的题目**　复制 [examples/questions.csv](examples/questions.csv)，修改题目和答案，在网页的「自定义评测」中导入。个人数据请留在工作区。
- **添加内置评测**　先定义评测目标、计分单元、参考答案和通过条件。在 `adariskeval/web/studio.py` 注册数据集和参数范围，在 `studio_examples.py` 和 `studio_worker.py` 里让样题与执行使用相同的取样规则。在 `dashboard/studio.js` 中映射目标，在 `dashboard/studio.html` 补充说明。给出至少一个通过和失败样例，在 `tests/` 中检查预览、判分和报告。
- **添加模型预设**　模型版本和校验信息放入 `configs/models/`。GGUF 预设见 `gguf.json`，Safetensors 预设还需更新 `adariskeval/core/model_config.py` 与网页模型列表。核对授权、固定版本、文件大小和哈希。请勿提交权重或访问令牌。
- **修改实验或工具**　核心数据和判分逻辑在 `adariskeval/core/`，研究脚本在 `adariskeval/experiments/`，打包和数据准备在 `adariskeval/tools/`。独立模块从根目录用 `python -m` 运行，命令见[实验索引](docs/EXPERIMENTS.md)。

## 提交前验证

```sh
python main.py doctor
python main.py test
python main.py verify
git diff --cached --check
git diff --cached --stat
```

在不含本机权重和工作区数据的副本里运行 `python main.py web`，打开离线示例，检查样题、单项和多轮评测设置。涉及推理流程的改动还应使用一个真实模型试跑，写明运行环境和样本数。提交说明中区分历史回放、模拟测试与模型实测。

检查暂存清单。`models/` 和 `workspace/` 仅跟踪目录说明。不要提交个人题库、临时报告、凭据、第三方课件或从其他机器复制的绝对路径。
