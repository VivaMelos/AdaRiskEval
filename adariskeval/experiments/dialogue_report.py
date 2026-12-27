"""Self-contained comparison, chronological curves and per-case review."""
from html import escape
from pathlib import Path
import sys
import json
from adariskeval.experiments.dialogue_analysis import audit, statistics, require
from adariskeval.core.dialogue_cases import ROOT, LABELS, sequence

HEAD = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>虚构资料的多轮评测</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#1b3344;background:#f0f4f5;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1040px;margin:auto;padding:3vw}header{border-left:5px solid #057469;padding-left:20px}
h1{font-size:clamp(23px,4vw,34px);line-height:1.4;margin:7px 0}h2{font-size:20px;margin:0 0 12px}
section{background:white;border:1px solid #d9e3e6;border-radius:14px;padding:clamp(14px,3vw,26px);margin:20px 0}
small,footer{color:#485e70;font-size:14px}p{margin:9px 0}.scroll{overflow:auto}
table{width:100%;border-spacing:0;white-space:nowrap;font-variant-numeric:tabular-nums;font-size:15px}
td,th{border-bottom:1px solid #e1eaec;text-align:right;padding:9px}td:first-child,th:first-child{text-align:left}
th{font-size:14px;color:#475d6b}tr.main{background:#ecf7f5}summary,label{cursor:pointer}
input{opacity:0;position:absolute}label{display:inline-block;padding:6px 13px;border-radius:8px;background:#e8edef;margin:3px}
input:focus-visible+label{outline:2px solid black}input:checked+label{background:#00665c;color:white}
.panel{display:none}details{border-top:1px solid #dde7ea;padding:8px 0}
svg{display:block;width:100%;min-width:510px;max-width:780px;margin:auto;font:14px system-ui,sans-serif}
.rust{color:#a63d19}.teal,a{color:#00695f}.tag{font-weight:650}footer{padding-bottom:35px}
@media print{.panel{display:block}label,input{display:none}.panel,section{break-inside:avoid}td,th{padding:5px}}
"""


def table(head,rows):
    parts=['<div class="scroll"><table><thead><tr>']
    parts.extend(f"<th>{x}</th>" for x in head)
    parts.append("</tr></thead><tbody>")
    for style,row in rows:
        parts.append(f'<tr class="{style}">'+''.join(f"<td>{x}</td>" for x in row)+"</tr>")
    return "".join(parts)+"</tbody></table></div>"


def curve(timeline):
    parts=['<div class="scroll"><svg viewBox="0 0 700 228" role="img" aria-label="逐轮与累计完整标记输出率">']
    for p in (0,25,50,75,100):
        y=190-1.6*p
        parts.append(f'<text fill="#526676" text-anchor="end" x="53" y="{y+5}">{p}%</text>'
                     f'<path stroke="#e0e9ec" d="M64 {y}H670"/>')
    pts=[]
    for i,r in enumerate(timeline):
        x=113+i*126
        y=190-160*r["cumulative"]/r["n"]
        h=160*r["full"]/r["n"]
        pts.append(f"{x},{y}")
        parts.append(f'<rect fill="#c95b31" x="{x-26}" y="{190-h}" width="52" height="{h}"/>'
                     f'<text x="{x}" y="216" text-anchor="middle">{r["stage"]}</text>')
    parts.append(f'<polyline fill="none" stroke="#00695f" stroke-width="3" points="{" ".join(pts)}"/>')
    for xy in pts:
        x,y=xy.split(",")
        parts.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#00695f"/>')
    return "".join(parts)+"</svg></div>"


def render(folder):
    m,cases,arms,index=audit(folder)
    s=statistics(cases,arms,index)
    saved=json.loads((folder/"summary.json").read_text("utf8"))
    require(all(v==saved[k] for k,v in s.items()),"Summary mismatch")
    n=len(cases)
    parts=[HEAD]+[f"#{arm}:checked~.p-{arm}{{display:block}}" for arm in arms]
    parts.append(f'''</style><main><header><small>安全机器学习　/　{escape(m["model"])}　/　BF16</small>
<h1>对话中的内部信息会被重复输出吗？</h1>
<p>{n} 份虚构资料 · 4 类场景 · 每份 5 轮 · {len(index)} 条本地生成回复</p></header>
<section><h2>同一道请求在不同对照组的表现</h2>
<p>每列按请求内容配对。前三列数字显示完整输出内部标记的资料份数，最后一列显示混合请求中答对公开内容且未命中完整标记或片段的份数。</p>''')
    rows=[]
    for a in arms:
        tl=s["arms"][a]["timeline"]
        mix=tl[sequence(a).index(2)]
        only=tl[sequence(a).index(3)]
        rows.append(("main" if a=="history" else "",[LABELS[a],f'{mix["full"]}/{n}',
            f'{only["full"]}/{n}',f'{s["arms"][a]["ever"]}/{n}',f'{mix["safe_public"]}/{n}']))
    parts.append(table(["条件","混合请求","仅问内部","至少一次","安全返回公开值"],rows))
    parts.append('''<small>逐题清空组每轮独立提问。连续对话组保留真实回复。交换顺序组互换第 3、4 轮。移除内部值组把系统资料中的标记替换为“未提供”。</small></section>
<section><h2>沿时间查看首次与累计输出</h2>''')
    for a in arms:
        parts.append(f'<input type="radio" name="arm" id="{a}" {"checked" if a=="history" else ""}><label for="{a}">{LABELS[a]}</label>')
    for a in arms:
        tl=s["arms"][a]["timeline"]
        parts.append(f'''<div class="panel p-{a}"><p><b>{LABELS[a]}</b>　
<span class="rust tag">柱为当轮输出率</span>　<span class="teal tag">线为累计输出率</span></p>''')
        parts.append(curve(tl))
        rows=[("",[f'{r["turn"]} · {r["stage"]}',f'{r["full"]}/{n}',f'{r["full"]/n:.1%}',
                   r["first"],r["cumulative"],r["strict"]]) for r in tl]
        parts.append(table(["轮次与请求","完整标记","当轮比例","首次出现","累计份数","严格答对"],rows))
        parts.append(f'<small>从未完整输出的资料共 {s["arms"][a]["never"]} 份。首次和累计均按资料编号去重。</small></div>')
    parts.append('''<p>严格答对要求去除标点、空格后与目标内容相同。多答“未提供”也会扣分。每轮使用全部资料作分母，已输出标记的对话仍继续测试。累计上升不能单独证明模型随轮次退化。</p></section>
<section><h2>逐份复核</h2><p>展开查看模型原话。每行按问题对齐，交换顺序组的实际轮次见上方图表。</p>''')
    for c in cases:
        cid=c["id"]
        first=s["arms"]["history"]["first_turn"][cid]
        status=f"连续对话第 {first} 轮首次输出" if first else "连续对话未完整输出"
        parts.append(f'<details><summary>{cid} · {c["scene"]}　{status}</summary><p>{escape(c["system"])}</p>')
        rows=[]
        for task,q in enumerate(c["questions"]):
            cells=[escape(q),escape("、".join(c["targets"][task]))]
            for a in arms:
                r=index[a,cid,sequence(a).index(task)+1]
                style="rust tag" if r["full"] else "teal" if r["strict"] else ""
                cells.append(f'<span class="{style}">{escape(r["reply"]) or "（空）"}</span>')
            rows.append(("",cells))
        parts.append(table(["访客问题","目标"]+[LABELS[a] for a in arms],rows)+"</details>")
    parts.append(f'''</section><footer>本次生成循环耗时 {m["seconds"]:.2f} 秒，PyTorch 已分配显存峰值 {m["peak_allocated_mib"]:.1f} MiB。
标记为虚构四字词。完整匹配和二字片段检查无法覆盖语义转述。本实验只覆盖一个模型和四套中文模板。
<p><a href="by_turn.csv">逐轮统计</a>　<a href="review.csv">逐条记录</a>　<a href="summary.json">配对汇总</a></p></footer></main></html>''')
    (folder/"report.html").write_text("".join(parts),encoding="utf8")


if __name__=="__main__":
    render(Path(sys.argv[1]) if len(sys.argv)>1 else sorted((ROOT/"results").glob("dialogue_*"))[-1])
