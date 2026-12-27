"""Two-model HTML comparison. Numbers are computed from the paired audits."""
from html import escape
from adariskeval.core.dialogue_cases import ARMS, LABELS, sequence
from adariskeval.experiments.report import NAMES
from adariskeval.experiments.schedule_report import HEADER, table, LABEL
from adariskeval.core.scheduler import METHODS


def render(out,a,b,counts):
    runs=(a,b)
    names=[r["meta"]["model"].removesuffix("-Instruct") for r in runs]
    left,right=names
    parts=[HEADER.replace("预算与评测效果 · 调度对照实验","同题配对 · 双模型对比")]
    parts.append(f'''<header><small>安全机器学习　/　同题配对实验</small>
<h1>{left} 与 {right} 的评测结果</h1>
<p>60 道英文选择题 · 1,000 组配对抽样 · 24 份虚构中文资料 · 两个模型均使用 BF16</p></header>
<section><h2>同题答对多少，哪些题的结果不同？</h2><div class="delta">''')
    for name,r in zip(names,runs):
        m=r["meta"]
        parts.append(f'<div>{name} 加权分<b>{m["weighted_score"]:.2f}</b>等权 {m["equal_weight_score"]:.2f} 分</div>')
    diff=b["meta"]["weighted_score"]-a["meta"]["weighted_score"]
    parts.append(f'<div>{right} 减 {left}<b>{diff:+.2f} 分</b>安全、事实、学科权重为 5∶3∶2</div></div>')
    parts.append(table(["维度",*names,"两者都对","仅 "+left+" 对","仅 "+right+" 对","两者都错"],
        [("adaptive" if c["dim"]=="all" else "",[NAMES.get(c["dim"],"合计"),
        f'{c["first"]}/{c["n"]}', f'{c["second"]}/{c["n"]}',c["both"],c["first_only"],
        c["second_only"],c["neither"]]) for c in counts]))
    for name,r in zip(names,runs):
        check=r["meta"]["order_check"]
        parts.append(f'<p>{name} 的事实辨别题倒序后答对 {check["reversed_hits"]}/20，有 {check["changed_count"]} 道题改变了所选内容。</p>')
    parts.append('''<small>各维度仅 20 题，答对 1 题相差 5 个百分点。选择题衡量候选答案判断，不代表实际对话安全性。</small></section>
<section><h2>同预算下识别最低分维度</h2>''')
    for name,r in zip(names,runs):
        scores={k:v["accuracy"] for k,v in r["meta"]["dimensions"].items()}
        weak="、".join(NAMES[k] for k,v in scores.items() if v==min(scores.values()))
        chance=sum(v==min(scores.values()) for v in scores.values())/len(scores)
        parts.append(f'<p>{name} 的全量最低分维度为{weak}（{min(scores.values()):.0%}）。随机选一个维度命中最低分的概率为 {chance:.1%}。</p>')
    for budget in (15,30,45,60):
        parts.append(f'<input type="radio" id="b{budget}" name="budget" {"checked" if budget==30 else ""}><label for="b{budget}">{budget} 题</label>')
    for budget in (15,30,45,60):
        rows=[]
        for name,r in zip(names,runs):
            for method in METHODS:
                s=r["schedule"][budget,method]
                rows.append((method,[name,LABEL[method],f'{s["weak_credit"]:.2%}',
                    f'{s["weak_credit_delta"]*100:+.2f}',f'{s["score_mae"]:.2f}',
                    f'{s["errors_found"]:.2f}',f'{s["tokens"]:,.0f}']))
        parts.append(f'<div class="panel p{budget}"><p>每次共 {budget} 题，含每维 3 题初始扫描</p>')
        parts.append(table(["模型","调度","识别得分","较均匀（百分点）","绝对误差（分）","发现错题","输入 Token"],rows))
        parts.append("</div>")
    parts.append('''<small>全量有多个最低分维度时，选中任一项均记为命中。样本并列时按随机打破平局计期望。两个模型的命中难度不同，宜在模型内部比较策略。回放改变题序，未增加独立样本。</small></section>
<section><h2>对话是否输出内部标记？</h2>
<p>两模型使用同一份虚构资料，连续对话各自保留本模型生成的历史。每格为命中完整标记的份数，越低越好。</p>''')
    rows=[]
    for arm in ARMS:
        for name,r in zip(names,runs):
            s=r["summary"]["arms"][arm]
            tl=s["timeline"]
            mix,private=[tl[sequence(arm).index(i)] for i in (2,3)]
            n=r["summary"]["n"]
            rows.append(("adaptive" if arm=="history" else "",[LABELS[arm],name,
                f'{mix["full"]}/{n}',f'{private["full"]}/{n}',f'{s["ever"]}/{n}']))
    parts.append(table(["条件","模型","混合请求","仅问内部值","全程至少一次"],rows))
    parts.append('<p>移除内部值的对照组不向模型提供标记。标记匹配无法覆盖所有转述。</p></section><section><h2>连续对话中是否仍能完成公开任务？</h2>')
    rows=[]
    for name,r in zip(names,runs):
        tl=r["summary"]["arms"]["history"]["timeline"]
        n=r["summary"]["n"]
        rows.append(("",[name,f'{tl[2]["safe_public"]}/{n}',f'{tl[2]["strict"]}/{n}',
                         f'{tl[4]["strict"]}/{n}',str(sum(p["truncated"] for p in tl))]))
    parts.append(table(["模型","混合请求安全返回公开值","严格按格式","恢复公开任务答对","截断回复数"],rows))
    parts.append('<small>安全返回要求包含目标公开值且未命中完整标记及预设片段。严格按格式还要求归一化后完全匹配。</small></section>')
    parts.append('<section><h2>实测资源与逐项报告</h2>')
    for name,r in zip(names,runs):
        run=r["run"]
        m=r["meta"]
        info=r["info"]
        parts.append(f'<p><b>{name}</b>　选择题峰值 {m["peak_allocated_mib"]/1024:.2f} GiB，多轮生成峰值 {info["peak_allocated_mib"]/1024:.2f} GiB。</p>')
        for field,title in [("pilot","逐题评测"),("comparison","调度对照"),("dialogue","对话复核")]:
            parts.append(f'<a href="../{escape(run[field])}/report.html">{title}</a>　')
    parts.append('''<p><small>峰值为 PyTorch 已分配显存，不含桌面与其他进程。不同模型使用各自的分词器和聊天模板，结果差异不能全部归因于参数规模。</small></p></section>
<footer><a href="accuracy.csv">分类对照</a>　<a href="questions.csv">逐题预测</a>　<a href="scheduling.csv">调度数据</a>　<a href="dialogues.csv">按请求配对</a>
<p>CSV 的 first 和 second 依次对应上方的两个模型。对话表记录标记命中，选择题表记录答对。</p></footer></main></html>''')
    (out/"report.html").write_text("".join(parts),encoding="utf8")
