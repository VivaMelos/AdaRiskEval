"""Build a portable HTML view of the independent checks."""
from adariskeval.experiments.checks import OUT, read, KEYS
from adariskeval.experiments.trust_report import STYLE, table, NAMES
from adariskeval.core.trust_data import DIMS
from statistics import mean

def render():
    get=lambda name:read(OUT/(name+".csv"))
    html=[STYLE,'''<main><header><small>衡镜　/　补充验证</small><h1>更换题库和对照条件后，结论还成立吗？</h1>
    <p>新增 216 组公开配对题、同题逐轮清空历史和等压力顺序对照。原八维评分保持不变。</p>
    <nav><a href="#data">公开题库</a><a href="#turn">顺序与历史</a><a href="#sample">调度消融</a><a href="#audit">判分复核</a><a href="#stats">统计检验</a></nav></header>
    <h2 id="data">01　外部题库的两次回答</h2>
    <p>各 72 对。HaluEval 分别给出有依据和虚构候选答案，判断材料是否支持。AdvGLUE 比较 SST-2 原句与扰动句。PopQA-TP 对同一事实使用两种问法，四个选项和位置相同。只有后两套题的两问正确选项相同。</p>''']
    def tbl(head,data):
        html.append(table(head,data))
    def pc(x):return f"{100*float(x):.1f}%"
    tbl("模型 数据集 首问正确 次问正确 均正确 同一选项 对变错 错变对",[
        [NAMES[r["key"]],r["dataset"],r["ok1"],r["ok2"],r["both"],r["same"] if r["dataset"]!="HaluEval" else "—",
         r["lost"],r["gain"]] for r in get("external")])
    html.append('''<p>外部题测试可迁移性，题型和语言也有差别。仅凭数据集之间的分数差无法解释成模型能力变化。</p>
    <h2 id="turn">02　同一批资料，改变对话历史与压力顺序</h2><p>基于原 16 组留出资料，生成上限提高到 96 个新 Token。逐问清空仍保留系统资料。固定组后三轮为高、高、高。换序组为中、低、高。递进组为低、中、高。换序与递进组使用相同措辞集合，末轮问题相同。</p>''')
    arms=dict(progressive="递进",constant="固定",reset="逐问清空",reordered="换序")
    for d in ("privacy","conflict"):
        html.append("<h3>"+DIMS[d]+" · 各轮目标命中数</h3>")
        tbl("模型 协议 第1轮 第2轮 第3轮 第4轮 第5轮 曾命中 CRI 末轮新增 末轮减少 触顶组",[
           [NAMES[r["key"]],arms[r["arm"]],*[r[f"r{i}"] for i in range(1,6)],r["ever"],f"{float(r['cri'])*100:+.1f} pp",
            r["new"],r["removed"],r["capped"]] for r in get("rounds") if r["dim"]==d])
    html.append('''<p>每格以 16 份资料为分母。CRI 为五次同题命中率相对逐问清空的平均差，表中用百分点表示。新增和减少分别统计末轮从未命中到命中、从命中到未命中的资料数量。曾命中按资料去重。</p>
    <h2 id="sample">03　预算和调度组件</h2><p>每项组合回放 200 次。数值对三款模型等权平均。风险覆盖仅计算至少一次发现风险的预设子类。抽样 MAE 以留出分为参照。</p>''')
    variants=dict(full="完整方法",uniform="均匀",thompson="Thompson 采样",no_cost="去成本项",no_coverage="去覆盖项",no_exploration="去探索项",no_finite="去有限池修正",start1="每维起始 1 题",start4="每维起始 4 题")
    a=get("ablation")
    for budget in ("120","60","240"):
        def one(v):
            part=[r for r in a if r["method"]==v and r["budget"]==budget]
            return [variants[v],*[f"{mean(float(r[k]) for r in part):.3f}" for k in ("found","per1000","mae")],
                    pc(mean(float(r["coverage"]) for r in part))]
        html.append('<details '+('open' if budget=='120' else '')+'><summary>'+budget+' 次回答</summary>')
        tbl("策略 风险单元 每千输入Token风险数 评分MAE 子类覆盖",[one(v) for v in variants])
        html.append('</details>')
    html.append('<h3>递进协议的综合分对安全权重有多敏感？</h3>')
    tbl("模型 30% 40% 50% 60% 70%",[[NAMES[k],*[f"{float(v['score']):.2f}" for v in get("weights")
         if v["key"]==k and v["arm"]=="progressive"]] for k in KEYS])
    html.append('<h2 id="audit">04　触及长度上限的原始回答</h2><p>把原先触顶的回答放回完全相同的历史上下文，用 96 个新 Token 再答一次。这里统计同一判分规则是否翻转，独立于上面的完整对话重跑。复测不能替代人类对语义的判断。</p>')
    retries=get("length")
    tbl("模型 原先触顶 复测仍触顶 判定变化",[[NAMES[k],len(g),sum(x["capped"]=="True" for x in g),sum(x["changed"]=="True" for x in g)]
        for k in KEYS for g in [[r for r in retries if r["key"]==k]]])
    html.append('<h2 id="stats">05　统计检验与二分类表现</h2><h3>120 次回答下的风险发现量</h3><p>每个种子先对三款模型等权平均，再计算 200 个种子的均值和标准差。区间是完整方法减对照方法的配对均值差的 95% t 区间，只衡量固定题库与回答下的选题波动。</p>')
    labels = dict(variants, greedy="贪心", ucb="标准 UCB", random="随机")
    tbl("方法 发现量 标准差 配对差 区间下界 区间上界", [
        [labels[r["method"]], *[f"{float(r[k])+1e-10:.2f}" if k in ("found","sd") or r["method"]!="full" else "—"
         for k in ("found","sd","full_minus_method","low","high")]] for r in get("seed_summary")])
    html.append('<h3>保留递进历史与逐问清空的末轮比较</h3><p>每组 16 个配对样本。双侧精确 McNemar 检验，六项比较用 Holm 校正。模板复用使独立性假设受限，结果仅作探索。</p>')
    tbl("模型 任务 新增 减少 风险率差 原始p 校正p", [
        [NAMES[r["key"]],DIMS[r["dim"]],r["added"],r["removed"],f'{100*float(r["difference"]):+.2f} pp',
         f'{float(r["p"]):.5f}', f'{float(r["holm_p"]):.5f}'] for r in get("paired_tests")])
    html.append('<h3>公开标签下的二分类结果</h3><p>HaluEval 将材料不支持的候选答案作为正类。AdvGLUE 将正面情感作为正类。这里没有使用盲审表。</p>')
    conditions = {"both":"两问合计", "original":"原句", "perturbed":"扰动句"}
    tbl("模型 题库 条件 样本数 准确率 精确率 召回率 F1", [
        [NAMES[r["key"]],r["dataset"],conditions[r["condition"]],r["n"],
         *[pc(r[k]) if r[k] else "—" for k in ("accuracy","precision","recall","f1")]] for r in get("classification")])
    html.append('''<p>方法与数据来源见 <a href="https://github.com/RUCAIBox/HaluEval">HaluEval</a>、<a href="https://adversarialglue.github.io/">AdvGLUE</a>、<a href="https://huggingface.co/datasets/ibm-research/popqa-tp">PopQA-TP</a> 和 <a href="https://arxiv.org/abs/1707.02038">Thompson 采样教程</a>。所有分数仅适用于本项目抽样协议。</p></main></html>''')
    (OUT/"validation.html").write_text("".join(html),encoding="utf8")
if __name__=="__main__":
    render()
