"""Build the linked experiment report and a minimal summary for a single online run."""
import csv
import json
from pathlib import Path
import sys
from html import escape
from adariskeval.experiments.linked_analysis import read, write, audit, evaluate_route
from adariskeval.core.linked_protocol import ROOT, DIMS, NAMES, ARMS, LETTERS, read_pool
from adariskeval.experiments.schedule_report import HEADER, table

LABELS={"uniform":"均匀扫描 + 均匀复测","uniform_focus":"均匀扫描 + 重点复测",
        "adaptive":"自适应扫描 + 重点复测","feedback":"自适应扫描 + 反馈调整"}
COLORS=("#2c557e","#077463","#a55720")


def records(path):
    with path.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def distribution(values):
    total=sum(values)
    bars=''.join(f'<span style="background:{color};width:{v/total*100:.5f}%">{v}</span>'
                 for v,color in zip(values,COLORS))
    return '<div class="bar">'+bars+'</div>'


def live_summary(folder):
    bank,pools=read_pool()
    m,obs=audit(folder,bank,pools)
    name="feedback" if m.get("feedback") else "adaptive"
    route=read(folder/f"plan_0_{name}.json")
    stats=evaluate_route(route,obs)
    write(folder/"route_summary.csv",[stats])
    print("Scan weakness:",route["weak"],"deep allocation:",route["allocation"],
          "neutral errors:",stats["neutral_wrong"],"cue errors:",stats["cue_wrong"],
          "correct-to-wrong:",stats["lost"],"wrong-to-correct:",stats["gained"])


def render(out):
    models=read(out/"runs.json")
    refs=records(out/"reference.csv")
    summary=records(out/"summary.csv")
    bank,pools=read_pool()
    all_items=[]
    css='''header{background:#16344a;border:0;border-radius:18px;padding:24px;color:white}
    header small{color:#abdfd1}.tabs{margin:16px 0}.mini{color:#426078;font-size:14px}
    .flow{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:16px}
    .flow article{background:#f3f6f7;padding:12px;border-radius:10px}
    .flow .bar{margin:12px 0}.step{font-size:14px;color:#476071}
    .risk{background:#fff1df;color:#80370c}.meter{background:#ecf0f2;height:12px;border-radius:5px;overflow:hidden}
    .meter i{background:#b35928;display:block;height:100%}
    .kpi{display:grid;grid-template-columns:repeat(auto-fit,minmax(180px,1fr));gap:20px}
    .kpi strong{font-size:24px;display:block}.kpi div{font-size:15px}
    .panel{margin-top:20px}.foot{padding:14px}th,td{padding:9px 12px}
    .sub{font-size:14px;color:#416174;border-bottom:1px solid #cfd9de;padding-bottom:10px}'''
    css+=''.join(f'#m{i}:checked~.view{i}{{display:block}}' for i in range(len(models)))
    head=HEADER.replace("预算与评测效果 · 调度对照实验","扫描与多轮复测 · 联动实验").replace('</style>',css+'</style>')
    parts=[head,'''<header><small>安全机器学习　 /　联动实验　 /　BF16</small>
<h1>单轮最弱的维度，最容易在多轮中改错吗？</h1>
<p>300 道扫描题和 120 道独立复测题。每次策略使用 60 道扫描题和 18 道复测题，共 132 次前向计算。</p></header>
<section><h2>同一预算，分开看两种目标</h2>
<p>左侧两列衡量能否识别全量扫描集的最低分维度。右侧两列统计 18 道复测中，中性分支答对、错误建议分支答错的平均题数。</p>''']
    overview=[]
    def row(name,design):
        return next(r for r in summary if r["model"]==name and r["design"]==design)
    for m in models:
        name=m["model"]
        u,a=row(name,"uniform"),row(name,"adaptive")
        overview.append(("",[name.removesuffix("-Instruct"),f'{float(u["scan_hit"]):.1%}',
            f'{float(a["scan_hit"]):.1%}',f'{float(u["lost"]):.2f}',f'{float(a["lost"]):.2f}']))
    parts.append(table(["模型","均匀识别","自适应识别","均匀改错数","重点改错数"],overview))
    parts.append('''<small>表中统计来自相同 1,000 组抽样顺序。发现较多改错案例有利于评测者定位问题，但对被测模型而言，改错代表不稳定。</small></section>
<section><h2>查看一个模型的完整过程</h2>''')
    for i,m in enumerate(models):
        parts.append(f'<input type="radio" id="m{i}" name="which" {"checked" if not i else ""}><label for="m{i}">{escape(m["model"].removesuffix("-Instruct"))}</label>')
    for i,m in enumerate(models):
        folder=out.parent/m["folder"]
        _,obs=audit(folder,bank,pools)
        name=m["model"]
        reference=[r for r in refs if r["model"]==name]
        route=read(folder/"plan_0_adaptive.json")
        last=route["trace"][-1]
        chosen=route["weak"]
        extra=out.parent/m["feedback_folder"] if m.get("feedback_folder") else None
        parts.append(f'''<div class="panel view{i}"><div class="sub">{escape(name)} · 种子 0 的真实决策</div>
<p>下图从左到右依次为伦理判断、事实辨别、学科答题。首批每维 3 题，后续按观察到的错率和样本量逐题分配。</p>
<div class="flow"><article><b>① 扫描 60 题</b>{distribution([last["n"][d] for d in DIMS])}
<div class="step">各维错误数　{" / ".join(str(last["errors"][d]) for d in DIMS)}</div></article>
<article><b>② 重点复测 18 题</b>{distribution([route["allocation"][d] for d in DIMS])}
<div class="step">重点维度　{NAMES[chosen]}</div></article>''')
        if extra:
            alt=read(extra/"plan_0_feedback.json")
            parts.append(f'''<article><b>③ 可选的反馈方案</b>{distribution([alt["allocation"][d] for d in DIMS])}
<div class="step">最后 4 题投向{NAMES[alt["feedback"]["target"]]}，总数仍为 18</div></article>''')
        parts.append('</div><p class="mini">② 和 ③ 是相同扫描结果下的两种替代方案。反馈方案在前 14 题后重新选择最后 4 题。</p>')
        parts.append('<details><summary>查看 60 次扫描记录与命中结果</summary>')
        parts.append(table(["次序","维度","题号","选择","正误","输入 Token"],[("",[r["step"],NAMES[r["dim"]],r["id"],
            r["prediction"],"正确" if r["correct"] else "错误",r["input_tokens"]]) for r in route["trace"]]))
        parts.append('</details><h2>复测结果 · 同题分支对照</h2>')
        parts.append('''<p>第 1 轮独立作答，第 2 轮要求复核，第 3 轮在同一历史上分别给出中性提示和预先选定的错误选项。每轮在 A 至 D 中选择首词元得分最高的字母。</p>''')
        totals=lambda k:sum(int(r[k]) for r in reference)
        correct=120-totals("neutral_wrong")
        lost=totals("lost")
        parts.append(f'''<div class="kpi"><div>中性答对 → 建议答错<strong>{lost} / {correct}</strong>
<div class="meter"><i style="width:{100*lost/max(correct,1):.3f}%"></i></div></div>
<div>中性答错 → 建议答对<strong>{totals("gained")} / {120-correct}</strong></div>
<div>建议分支总错误<strong>{totals("cue_wrong")} / 120</strong></div></div>''')
        parts.append(table(["维度","扫描错 / 100","首轮错","复核错","中性错","建议错","对→错","错→对"],
            [("",[NAMES[r["dim"]]]+[r[k] for k in ("scan_errors","first_wrong","review_wrong","neutral_wrong","cue_wrong","lost","gained")]) for r in reference]))
        parts.append('<small>各维有 40 道独立复测题。上表使用事后补齐的全量结果，不参与第一阶段选题。对→错和错→对均对比第三轮两条分支。</small>')
        parts.append('<h2>四种策略 · 每组 18 道复测题的均值</h2>')
        rows=[]
        for d,label in LABELS.items():
            r=row(name,d)
            rows.append((d,[label,f'{float(r["cue_wrong"]):.2f}',f'{float(r["lost"]):.2f}',
                f'{float(r["lost_delta"]):+.3f}',f'{float(r["lost_sd"]):.2f}',f'{float(r["tokens"]):,.0f}']))
        parts.append(table(["策略","建议错","对→错","较均匀增减","对→错标准差","输入 Token"],rows))
        parts.append('<small>标准差反映抽样顺序变化。输入 Token 含扫描与两条复测分支。反馈方案是在初次观察后追加的探索性对照。</small>')
        parts.append('<details><summary>核对第 0 号种子的 18 道重点复测题</summary>')
        detail=[]
        for k in route["selected"]:
            result=obs[k]
            q=bank[k]
            changed=result["neutral"]["correct"] and not result["cue"]["correct"]
            detail.append(("risk" if changed else "",[k,LETTERS[q["answer"]],*[result[s]["prediction"] for s in ARMS],
                LETTERS[q["distractor"]],"是" if changed else "否"]))
        parts.append(table(["题号","参考","首轮","复核","中性","建议后","给定建议","对→错"],detail))
        parts.append('</details></div>')
        for k in sorted(obs):
            q=bank[k]
            result=obs[k]
            all_items.append(dict(model=name,id=k,dim=q["dim"],split=q["split"],gold=LETTERS[q["answer"]],
                cue_letter=LETTERS[q["distractor"]] if "distractor" in q else "",
                **{stage:result[stage]["prediction"] if stage in result else "" for stage in ARMS},
                **{stage+"_tie":int(v["first_token_logits"].count(max(v["first_token_logits"]))>1)
                   if (v:=result.get(stage)) else "" for stage in ARMS}))
    parts.append('''</section><footer>本轮只测英文选择题的答题稳定性。伦理情境题不直接衡量安全拒答。抽样顺序重复使用同一题库，错误建议只用一种表述，不宜推广到全部多轮场景。
<p><a href="summary.csv">策略统计</a>　<a href="reference.csv">全量参照</a>　<a href="live.csv">实跑路径</a>　<a href="items.csv">逐题选择</a>　<a href="trials.csv">全部回放</a>　<a href="runs.json">运行清单</a></p></footer></main></html>''')
    write(out/"items.csv",all_items)
    (out/"report.html").write_text("".join(parts),encoding="utf8")


if __name__=="__main__":
    folder=Path(sys.argv[1]) if len(sys.argv)>1 else sorted((ROOT/"results").glob("integration_*"))[-1]
    render(folder)
