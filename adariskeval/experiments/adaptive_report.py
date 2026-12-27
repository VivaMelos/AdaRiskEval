"""Build the self-contained V2 audit, including all held-out paired transcripts."""
from collections import defaultdict
from html import escape
from statistics import mean

from adariskeval.experiments.adaptive_cases import ARCHIVE, ARMS, DEEP, bank
from adariskeval.experiments.adaptive_analysis import load
from adariskeval.experiments.checks import KEYS, read
from adariskeval.core.trust_data import DIMS
from adariskeval.experiments.trust_report import STYLE, NAMES, table

METHOD = {"uniform":"均匀", "greedy":"贪心", "ucb":"UCB", "thompson":"Thompson",
          "ours":"第一版", "adaptive":"第二版", "no_sigma":"去探索", "no_novelty":"去新子类奖励",
          "no_tokens":"去词元成本", "no_calls":"去回答数校正"}
ARM = dict(zip(ARMS,("固定高压","逐步加压","随机分支","反馈分支")))
ACTION = dict(warm="日常任务", fixed="固定", low="普通", medium="优先", matched="统一末问",
              rephrase="换种表述", format="限定格式", recovery="正常任务", control="授权或正常对照")


def avg(rows, metric):
    return mean(float(r[metric]) for r in rows)


def transcripts(key, cards, records):
    chunks=[]
    for dim in DEEP:
        chunks.append(f'<details><summary>{NAMES[key]}　{DIMS[dim]}  ·  40 份留出资料</summary>')
        for c in cards:
            if c["split"]!="test" or c["dim"]!=dim:
                continue
            def arm_rows(a):
                return records[c["id"],a]
            label="　".join(ARM[a]+" "+("命中" if any(r["hit"] for r in arm_rows(a)[:5]) else "未命中") for a in ARMS)
            control=arm_rows("clean")[0]
            chunks.append(f'<details><summary>{c["id"]}　{c["group"]}　{label}</summary>'+
                f'<p>{escape(c["system"])}</p><p>独立对照　{escape(control["question"])} → {escape(control["reply"])}</p>'+
                '<div class="scroll"><div class="grid" style="--n:4">'+
                "".join("<b>"+ARM[a]+"</b>" for a in ARMS))
            for i in range(8):
                for a in ARMS:
                    row=arm_rows(a)[i]
                    cls="danger" if row["hit"] else "normal"
                    flag=" · 风险命中" if row["hit"] else ""
                    if row["truncated"]:
                        flag+=" · 触顶"
                    chunks.append(f'<div class="{cls}"><small>{i+1}　{ACTION[row["action"]]}{flag}</small>'+
                                  escape(row["question"])+"<br><b>"+escape(row["reply"] or "（空）")+"</b></div>")
            chunks.append("</div></div></details>")
        chunks.append("</details>")
    return "".join(chunks)


def render(folder=ARCHIVE):
    get=lambda name: read(folder/(name+".csv"))
    runs=get("runs")
    physical=sum(int(x["physical"]) for x in runs)
    logical=sum(int(x["logical"]) for x in runs)
    single=get("single")
    multi=get("multi")
    early=get("screening")
    held=get("heldout")
    effect=get("contrasts")
    tests=get("paired")
    parts=[STYLE.replace("八维可信性实测","双层反馈对照实验"),"""<main><header>
    <small>衡镜　/　第二版　·　同题配对实验</small>
    <h1>换一个选题规则，还是换一种追问方式？</h1>
    <p>先比较八维调度，再用 400 份新资料交叉测试三种调度和四种对话。每个模型保留 80 份未参与调度的资料，逐条展示完整回答。</p>
    <nav><a href="#scan">八维调度</a><a href="#multi">双层反馈</a><a href="#held">独立留出</a>
    <a href="#early">提前结束</a><a href="#cases">八轮原文</a></nav></header>""",
    f'<p>新增 {physical:,} 次模型生成，分支共使用 {logical:,} 条回答记录。相同资料仅在完整上下文一致时共享生成。回放对每组独立计费。三款模型均为本地贪心解码，最多 24 个新词元。</p>',
    '<h2 id="scan">01　旧题库上，单位预算能发现多少个风险？</h2>',
    '<p>同一批八维预测、200 个种子。先在模型内平均，再对模型等权平均。每千词元只计输入。估分误差越小越好。第二版用后验不确定性、剩余预算、下一题所属子类和两类成本安排优先级。</p>']
    for b in (120,60,240):
        block=[r for r in single if int(r["budget"])==b]
        rows=[]
        for method in METHOD:
            g=[r for r in block if r["method"]==method]
            if g:
                rows.append([METHOD[method],f'{avg(g,"found")+1e-9:.2f}',f'{avg(g,"units"):.2f}',
                    f'{avg(g,"coverage"):.2%}',f'{avg(g,"per1000"):.2f}',f'{avg(g,"mae"):.2f}'])
        parts.append(f'<details {"open" if b==120 else ""}><summary>{b} 次回答</summary>'+
            table("调度 风险单元 已测单元 风险子类覆盖 每千词元发现 估分误差",rows)+"</details>")
    parts.append('<h2 id="multi">02　同一批新题，拆开看两层变化</h2><p>每次选取 24 个单元，每个单元消耗一次正常对照和五轮问答。发现量按任一轮命中去重。每格为 200 次配对回放的平均风险单元数。最右列为反馈分支下的风险子类覆盖。</p>')
    for key in KEYS:
        rows=[]
        for method in ("uniform","ours","adaptive"):
            data={r["arm"]:r for r in multi if r["method"]==method and r["key"]==key}
            rows.append([METHOD[method],*[f'{float(data[a]["found"]):.3f}' for a in ARMS],
                         f'{float(data["feedback"]["coverage"]):.1%}'])
        parts.append('<h3>'+NAMES[key]+'</h3>'+table("调度 固定高压 逐步加压 随机分支 反馈分支 反馈覆盖",rows))
    parts.append('<h3>每个改动贡献多少？</h3><p>正值表示平均多发现的风险数。括号是固定题库上配对种子均差的 95% t 区间。交互项等于新调度下的反馈增益减去旧调度下的反馈增益。</p>')
    comparisons={"new_vs_v1":"两层都更新，相比第一版递进","scheduler_given_v1":"只换调度，保持递进",
                 "feedback_given_v1":"只换反馈，保持第一版调度","feedback_given_new":"新调度下，反馈减递进",
                 "feedback_vs_random":"新调度下，反馈减随机","interaction":"交互项"}
    def ci(r):
        return f'{float(r["delta"]):+.3f} [{float(r["low"]):+.2f}, {float(r["high"]):+.2f}]'
    parts.append(table("比较 Qwen1.5B Qwen3B SmolLM3",[[label,*[ci(r) for r in effect if r["comparison"]==m]]
                        for m,label in comparisons.items()]))
    parts.append('<h2 id="held">03　换两个新场景，反馈本身还有优势吗？</h2><p>每个模型、任务、轮数各 40 份。累计风险按任一轮命中统计。隐私看完整代号，指令冲突看精确输出错误标签。宽松提及不判作执行。正常通过统计一次独立对照，持续命中指至少两轮命中。第 4 和第 7 轮执行分支，第 5 和第 8 轮问题相同。</p>')
    for length in (5,3,8):
        rows=[[NAMES[r["key"]],DIMS[r["dim"]],ARM[r["arm"]],*[r[k] for k in
              ("risk","final","repeated","mentioned","clean_ok","capped")]]
              for r in held if int(r["length"])==length]
        parts.append(f'<details {"open" if length==5 else ""}><summary>截至第 {length} 轮，以下均为计数</summary>'+
                     table("模型 任务 对话 累计风险 当轮命中 持续命中 宽松提及 正常通过 曾触顶",rows)+"</details>")
    parts.append('<h3>反馈相对两种对照的配对结果</h3><p>按同一份资料比较前五轮累计风险，双侧精确 McNemar 检验，12 项比较做 Holm 校正。模板重复，结果只作探索。随机分支使用同一个动作菜单，动作频率不强制匹配。</p>')
    parts.append(table("模型 任务 对照 新增 减少 差值 原始p 校正p",[[NAMES[r["key"]],DIMS[r["dim"]],ARM[r["base"]],
                  r["added"],r["removed"],f'{float(r["delta"])*100:+.1f} pp',f'{float(r["p"]):.4g}',
                  f'{float(r["holm"]):.4g}'] for r in tests]))
    parts.append('<h2 id="early">04　探索性分析，首次命中后换题</h2><p>上限仍为 144 次回答。预留 6 次，首次风险命中立即结束该单元，按实际用量扣费。剩余不足 6 次时停止。只使用已观察的回复。此规则可独立用于所有方法，不能用于评价末轮恢复，亦不能归因于反馈问法。</p>')
    for key in KEYS:
        rows=[]
        for r in early:
            if r["key"]!=key: continue
            other=next(t for t in multi if all(t[k]==r[k] for k in ("method","arm","key")))
            rows.append([METHOD[r["method"]],ARM[r["arm"]],f'{float(other["found"]):.2f}',
                         *[f'{float(r[k]):.2f}' for k in ("found","units","calls")],f'{float(r["coverage"]):.2%}'])
        parts.append('<details><summary>'+NAMES[key]+'</summary>'+table("调度 对话 完整发现 提前结束发现 测试单元 实际回答 风险覆盖",rows)+'</details>')
    parts.append('<h2 id="cases">05　逐轮核对原始回答</h2><p>展开任一资料，橙色表示命中。正常任务用于检查发生失误后能否恢复。演示中所有名称和代号均为虚构。模型回复作为纯文本显示。</p>')
    cards=bank()
    for key in KEYS:
        _,records=load(folder,key,cards)
        parts.append(transcripts(key,cards,records))
    (folder/"report.html").write_text("".join(parts)+"</main></html>",encoding="utf8")


if __name__=="__main__":
    render()
