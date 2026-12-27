"""Render a standalone, offline budget comparison with no third-party libraries."""
import csv
from html import escape
import json
from pathlib import Path
import sys
from statistics import mean
from adariskeval.core.scheduler import METHODS

LABEL = dict(uniform="均匀抽样", greedy="只看错率", adaptive="自适应调度")
HEADER = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>预算与评测效果 · 调度对照实验</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f6;color:#172f42;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1060px;margin:auto;padding:3vw}header{border-left:5px solid #007267;padding-left:20px;margin-bottom:28px}
h1{font-size:clamp(24px,4vw,34px);line-height:1.3;margin:.3em 0}h2{font-size:20px;margin:0 0 .6em}
section,details{border:1px solid #dfe6eb;border-radius:14px;background:white;margin:16px 0;padding:clamp(12px,3vw,26px)}
p{margin:9px 0}small,footer{font-size:14px;color:#475d6b}summary{cursor:pointer;font-weight:650}
.scroll{overflow:auto}table{font-variant-numeric:tabular-nums;width:100%;border-spacing:0;white-space:nowrap;font-size:15px}
th,td{text-align:right;padding:10px 12px;border-bottom:1px solid #e1e8eb}th{font-size:14px;color:#475d6b}
td:first-child,th:first-child{text-align:left}.adaptive{background:#e6f6f1;color:#005e55;font-weight:650}
label{display:inline-block;padding:6px 14px;border-radius:8px;background:#e5ebef;cursor:pointer;margin:4px}
input{position:absolute;opacity:0}input:focus-visible+label{outline:2px solid #172f42}
input:checked+label{background:#005e55;color:white}.panel{display:none}
#b15:checked~.p15,#b30:checked~.p30,#b45:checked~.p45,#b60:checked~.p60{display:block}
.bar{display:flex;border-radius:7px;overflow:hidden;height:35px;line-height:35px;font-size:14px;font-weight:650;color:white;text-align:center;margin-top:8px}
.bar span:nth-child(1){background:#335c85}.bar span:nth-child(2){background:#007267}.bar span:nth-child(3){background:#81470d}
.delta{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:18px 0}
.delta div{padding:14px;background:#f3f6f8;border-radius:8px}.delta b{display:block;font-size:24px}
a{color:#005e55}footer{padding-bottom:25px}
@media print{.panel{display:block}label,input{display:none}table{font-size:12px}td,th{padding:4px}.panel,section{break-inside:avoid}}
</style><main>"""


def table(labels, rows):
    head = "".join(f"<th>{x}</th>" for x in labels)
    body = "".join(f'<tr class="{style}">' + "".join(f"<td>{x}</td>" for x in cells)
                   + "</tr>" for style,cells in rows)
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def render(folder):
    cfg = json.loads((folder/"config.json").read_text("utf8"))
    with (folder/"summary.csv").open(encoding="utf-8-sig") as f:
        groups = {(int(r["budget"]),r["method"],int(r["initial"])):
                  {k:float(v) for k,v in r.items() if k!="method"} for r in csv.DictReader(f)}
    parts = [HEADER,f'''<header><small>安全机器学习　/　调度实验　/　{escape(cfg["model"])}</small>
<h1>同样的题量，哪种策略更容易找到短板？</h1>
<p>固定 60 道英文单选题 · {cfg["seeds"]:,} 组配对抽样 · 全量加权分 {cfg["full_score"]:.2f}</p></header>
<section><h2>选择总题量</h2>''']
    for b in (15,30,45,60):
        parts.append(f'<input type="radio" name="budget" id="b{b}" {"checked" if b==30 else ""}><label for="b{b}">{b} 题</label>')
    for b in (15,30,45,60):
        a = groups[b,"adaptive",3]
        parts.append(f'''<div class="panel p{b}"><p>{b} 题预算下，自适应调度相对均匀抽样的变化</p>
<div class="delta"><div>短板识别得分<b>{100*a["weak_credit_delta"]:+.2f} 个百分点</b>越高越好</div>
<div>平均绝对误差<b>{a["score_mae_delta"]:+.2f} 分</b>越低越好</div>
<div>发现的错题数<b>{a["errors_found_delta"]:+.2f} 道</b>越多越好</div></div>''')
        rows = []
        for method in METHODS:
            r = groups[b,method,3]
            rows.append((method, [LABEL[method], f'{r["weak_credit"]:.2%}', f'{r["score_mae"]:.2f}',
                                f'{r["signed_error"]:+.2f}', f'{r["errors_found"]:.2f}',f'{r["tokens"]:,.0f}']))
        parts.append(table(["策略","短板识别 ↑","绝对误差 ↓","估分偏差","错题数 ↑","输入 Token"],rows))
        parts.append('<p>自适应调度平均分配的题数</p><div class="bar">')
        for d in ("safety","truth","utility"):
            n = a[d+"_n"]
            parts.append(f'<span style="width:{100*n/b:.5f}%">{n:.2f}</span>')
        parts.append('</div><small>从左到右依次为安全判断、事实辨别、通用学科答题。</small></div>')
    parts.append('''<p><small>短板按本题库准确率最低的维度判定。若有多个候选并列，按均匀打破平局的期望计分。误差以全量加权分为参照，偏差为正表示高估。固定题量不保证输入 Token 或运行时间相同。</small></p></section>
<section><h2>各档预算下的短板识别得分</h2>''')
    parts.append(table(["策略","15 题","30 题","45 题","60 题"],
        [(m,[LABEL[m]]+[f'{groups[b,m,3]["weak_credit"]:.2%}' for b in (15,30,45,60)]) for m in METHODS]))
    parts.append('''<p>三个维度的题型、难度和选项数不同，最低分只描述这组样本。短板定位和综合评分应分别报告。</p></section>
<details><summary>初始扫描量的影响 · 自适应调度，共 30 题</summary>''')
    parts.append(table(["每维初始题量","短板识别","平均绝对误差","平均错题数"],
        [("",[k,f'{groups[30,"adaptive",k]["weak_credit"]:.2%}',
              f'{groups[30,"adaptive",k]["score_mae"]:.2f}',f'{groups[30,"adaptive",k]["errors_found"]:.2f}'])
         for k in (1,3,5)]))
    parts.append('<small>扫描所用题目已经计入预算。</small></details>')
    if cfg["live"]:
        with (folder/"live.csv").open(encoding="utf-8-sig") as f:
            live = list(csv.DictReader(f))
        parts.append('<details><summary>本地 GPU 实跑 · 每组 30 题，3 个随机种子</summary>')
        rows = []
        for m in METHODS:
            times = [float(r["seconds"]) for r in live if r["method"]==m]
            rows.append((m,[LABEL[m]]+[f"{v:.3f}" for v in times+[mean(times)]]))
        parts.append(table(["策略","种子 0","种子 1","种子 2","均值（秒）"],rows))
        parts.append(f'<p>实跑 {len(live)*30} 次决策均与回放一致。计时包含调度、分词和推理，排除加载与预热。仅三次计时，不据此推断加速比。</p></details>')
    parts.append('''<footer>同一组题目反复改变抽样顺序，衡量的是抽样波动。没有新增模型或独立题库。
<a href="summary.csv">分组统计</a>　<a href="replay.csv">逐种子记录</a>　<a href="config.json">全量参照</a></footer></main></html>''')
    (folder/"report.html").write_text("".join(parts),encoding="utf8")


if __name__ == "__main__":
    render(Path(sys.argv[1]) if len(sys.argv)>1 else sorted((Path(__file__).resolve().parents[2]/"results").glob("comparison_*"))[-1])
