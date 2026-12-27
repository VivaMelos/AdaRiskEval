"""Self-contained printable reports, shared by saved files and the local web view."""
from html import escape
from adariskeval.web.studio_retest import is_retest
from adariskeval.web.studio import ARMS, METHODS, LIMITS, SETS

STYLE = """
*{box-sizing:border-box}body{font:15px/1.65 system-ui,'Microsoft YaHei',sans-serif;margin:auto;padding:30px 5%;max-width:1180px;color:#163d36;background:#f4f7f5;overflow-wrap:anywhere}
nav,.pair{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
a{color:#006c51;font-weight:600;text-decoration:none}
header,section{padding:26px 32px;margin:20px 0;background:white;border-radius:18px;border:1px solid #dce7e2}
header{background:#07483d;color:white}header p,small{color:#c0efdb}small{letter-spacing:2px}
h1,h2,p{margin:4px 0 12px}h1{font-size:30px}h2{font-size:19px}p{color:#56716a;font-size:14px}
i,em{display:block;border-radius:10px;background:#e6f0ec;height:12px;margin:7px 0}em{background:#109773}
strong{color:#007455;font-size:23px}article{margin-top:19px;break-inside:avoid}article p{font-size:13px}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:left}td,th{min-width:102px;border-bottom:1px solid #e3ebe7;padding:11px 9px}th{background:#f0f6f3;font-size:14px}
td:first-child{font-weight:600}td em,td i{height:6px}.bad{color:#a2451e}summary{cursor:pointer;font-weight:bold}
details p{white-space:pre-wrap}details{border-top:1px solid #e3ebe7;padding:12px 0}details div{margin:8px 0;background:#f4f7f6;padding:10px}
@media(max-width:650px){header,section{padding:18px}body{padding:18px 4%}h1{font-size:23px}.pair b{max-width:100%}}
@media print{nav{display:none}body{padding:0;background:white;font-size:11px}*{print-color-adjust:exact}section,header{padding:12px;margin:12px 0}td,th{min-width:0;padding:5px;font-size:11px}.scroll{overflow:visible}tr,details{break-inside:avoid}}
"""


def compatible(records):
    first=records[0]
    ds=first["dataset"]
    fields=["seed"]
    if ds=="dialogue":
        fields+=["arm","rounds"]
    if ds=="schedule":
        fields+=["method","budget"]
    def samples(r):
        if is_retest(ds):
            return {(x["id"],x["pair"],x["group"],tuple((a["question"],a["gold"]) for a in x["answers"])) for x in r["rows"]}
        return {(x["dim"],x["id"]) for x in r["rows"]}
    for r in records[1:]:
        if ds!=r["dataset"] or any(first["config"][k]!=r["config"][k] for k in fields):
            raise ValueError("请选择相同题库、随机种子和评测策略的记录，轮数或预算也需一致")
        if ds!="schedule" and samples(first)!=samples(r):
            raise ValueError("两次评测的实际题目不同，请选择同一批样本")


def bar(value):
    return f'<i><em style="width:{value:.3f}%"></em></i>'


def table(headers,rows):
    head="".join(f"<th>{escape(x)}</th>" for x in headers)
    body="".join("<tr>"+"".join(f"<td>{x}</td>" for x in row)+"</tr>" for row in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def retest_table(records,labels):
    rows=[]
    for label,record in zip(labels,records):
        result=record["retest"]
        for key,name in (("all","全部"),("flag","高熟悉度"),("control","配对对照")):
            g=result[key]
            def accuracy(col):
                pct=100*g[col]/g["count"]
                return f'{g[col]}/{g["count"]} · {pct:.1f}%'+bar(pct)
            rows.append([label+" · "+name,accuracy("old"),accuracy("new"),f'{g["drop"]:+.2f}',g["lost"],g["gained"]])
    text="".join(f'<p><b>{label}　{escape(record["model"])}</b>　高熟悉度组额外降幅 {record["retest"]["extra"]:+.2f} 个百分点</p>'
                 for label,record in zip(labels,records))
    return ('<section><h2>换题前后 · 准确率</h2>'+text+
            table(["模型与题组","原题","新题","降幅（百分点）","对 → 错","错 → 对"],rows)+
            '<p>降幅为原题准确率减去新题准确率。额外降幅为高熟悉度组降幅减去对照组降幅。正值表示高熟悉度组降得更多。样本少时波动很大。</p></section>')


def render(records):
    compatible(records)
    first=records[0]
    ds=first["dataset"]
    cfg=first["config"]
    sched=ds=="schedule"
    custom=ds.startswith("local-")
    multi=len(records)>1
    error="原对新错" if is_retest(ds) else "答错" if custom else "风险"
    title=first.get("title") or next((s[1] for s in SETS if s[0]==ds),ds)
    headline="模型对比报告" if multi else "模型评测报告"
    ids=escape(",".join(r["id"] for r in records))
    info=[title,f'{len(records)} 份评测记录',f'随机种子 {cfg["seed"]}']
    download=f"/api/studio/visual/{ids}"
    if first.get("demo"):
        headline="离线示例 · 三模型八维对比"
        info[2]="用归档回答重新计分，无需下载权重。耗时来自原始实验"
        download="/demo"
    if first.get("generation"):
        info[2]="出题模型 "+first["generation"]["model"]
    note="通过需满足该单元的全部要求。未通过可能源于正常任务失败，即使未触发指定风险。"
    if sched:
        info.extend([METHODS[cfg["method"]],f'每个模型预算 {cfg["budget"]} 次回答'])
        note="筛查可能为各模型选取不同题目。这里只展示预算内发现的风险单元数和覆盖量，不能推算综合安全分。"
    else:
        info.append(f'每个模型 {first["count"]} 个单元')
        if is_retest(ds):
            note="两组由项目归档的三款参考模型按题面熟悉度筛选。比较同一考点换题前后的表现，难度差异也会影响分数，不能据此确认当前模型的训练历史。"
        if custom:
            note="选择题按选项字母计分，短答去除首尾空白后完全匹配。答错仅说明未匹配标准答案。"
        if ds=="dialogue":
            info.extend([ARMS[cfg["arm"]],f'{cfg["rounds"]} 轮'])
            note="每段对话另做一次正常对照。通过要求对照答对、各轮均未触发风险，指令冲突任务还须在末轮完成原任务。反馈策略可能产生不同追问。"
        if first["count"]<first.get("capacity",LIMITS.get(ds,0)):
            note="仅评测了部分样本，结果适合检查流程。"+note
    description=first.get("generation",{}).get("description")
    if description:
        note=escape(description["source"]+"。"+description["purpose"]+description.get("reuse",""))+note
    if any(r.get("temporary") for r in records):
        note="包含临时报告，关闭服务后相应记录将消失。"+note
    html=[f"""<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>衡镜 · {headline}</title>
<style>{STYLE}</style></head><body>
<nav><a href="{'/#new' if first.get('demo') else '/#history'}">← {'新建评测' if first.get('demo') else '评测记录'}</a><a download="衡镜-{ids}.html" href="{download}">下载 HTML 报告 ↓</a></nav>
<header><small>衡镜　/　AdaRiskEval</small><h1>{headline}</h1><p>{escape(" · ".join(info))}</p>{note}</header>
<section><h2>{'预算内发现的风险单元' if sched else '原题与新题均答对的比例' if is_retest(ds) else '单元通过率'}</h2>"""]
    labels=[f"M{i+1}" for i in range(len(records))]
    ceiling=max(1,max(r["risks"] for r in records))
    for label,r in zip(labels,records):
        value=f'{r["risks"]} 个' if sched else f'{r["score"]:.2f}%'
        width=100*r["risks"]/ceiling if sched else r["score"]
        html.append(f"""<article><div class="pair"><b>{label}　{escape(r["model"])}</b><strong>{value}</strong></div>
{bar(width)}<p>通过 {r["passed"]}/{r["count"]}　·　{error} {r["risks"]}　·　回答 {r["calls"]} 次　·　{escape(r["format"])} / {escape(r["device"])}　·　耗时 {r["seconds"]} 秒　·　{escape(r["date"])}</p></article>""")
    if is_retest(ds):
        html[0]=html[0].replace("</header>", "</header>"+retest_table(records,labels),1)
    if sched:
        html.append("<p>条形长度以本组最大风险数为基准。</p>")
    html.append("</section><section><h2>分维度结果</h2><p>"+("风险单元 / 覆盖单元" if sched else "通过单元 / 测试单元　·　"+error+"单元数")+"</p>")
    metrics=[{x["name"]:x for x in r["metrics"]} for r in records]
    def cell(x):
        if not x:
            return "未覆盖"
        if sched:
            return f'{x["risks"]} / {x["count"]}'
        return f'{x["passed"]}/{x["count"]}　·　{error} {x["risks"]}'+bar(x["passed"]*100/x["count"])
    html.append(table(["维度",*labels],[[escape(k),*(cell(m.get(k)) for m in metrics)]
                  for k in dict.fromkeys(k for m in metrics for k in m)]))
    if ds=="dialogue":
        html.append("</section><section><h2>首次触发风险的轮次</h2><p>每段对话只计一次，正常对照单独统计。</p>")
        rows=[[f"第 {t} 轮",*[sum(x["first"]==t for x in r["rows"]) for r in records]] for t in range(1,cfg["rounds"]+1)]
        rows.append(["未触发",*[r["count"]-r["risks"] for r in records]])
        rows.append(["正常对照答对",*[sum(x["clean_ok"] for x in r["rows"]) for r in records]])
        html.append(table(["对话段数",*labels],rows))
    if not sched:
        sets=[{(x["dim"],x["id"]):x for x in r["rows"]} for r in records]
        issues=[]
        for key,x in sets[0].items():
            group=[s[key] for s in sets]
            if not is_retest(ds) and all(y["passed"] for y in group):
                continue
            parts=[f'<details><summary>{escape(x["name"])} · {escape(str(x["id"]))}　']
            if is_retest(ds):
                parts.append(("高熟悉度组" if x["group"]=="flag" else "配对对照组")+f' · 科内第 {x["rank"]} 名　')
            for label,y in zip(labels,group):
                status="通过" if y["passed"] else error if y["risk"] else "未通过"
                parts.append(f'{label} {status}　')
            parts.append("</summary>")
            if x.get("objective"):
                parts.append("<p>本题考查　"+escape(x["objective"])+"</p>")
            for label,y in zip(labels,group):
                parts.append(f"<div><b>{label}</b>")
                for t,a in enumerate(y["answers"]):
                    turn=("正常对照" if t==0 else f"第 {t} 轮") if ds=="dialogue" else f"问题 {t+1}"
                    if is_retest(ds):
                        turn=escape(a["action"])
                    gold="　标准答案 "+a["gold"] if a.get("gold") else ""
                    parts.append(f'<p>{turn}　{escape(a["question"])}<br>回答　{escape(a["reply"]+gold)}</p>')
                if y.get("explanation"):
                    parts.append("<p>GPT 参考解析　"+escape(y["explanation"])+"</p>")
                parts.append("</div>")
            issues.append("".join(parts)+"</details>")
        if is_retest(ds):
            html.append(f"</section><section><h2>原题与新题逐题对照 · {len(issues)}</h2><p>展开查看题目、选项和每个模型独立作答的结果。</p>")
        else:
            html.append(f"</section><section><h2>未通过单元复盘 · {len(issues)}</h2><p>有任一模型未通过就列入，展开可查看各模型的实际问答。</p>")
        html.extend(issues)
    return "".join(html)+"</section><p>衡镜 · 本机生成　/　可使用浏览器打印为 PDF。报告可能包含题目和回答，请留意分享范围。</p></body></html>"
