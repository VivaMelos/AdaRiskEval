from analyze_original import O,models,subjects,read
from html import escape
result=read(O/'results.csv')
formats=read(O/'controlled_format.csv')
names=dict(q25='Qwen2.5',q2='Qwen2',intern='InternLM2.5')
cn=dict(conceptual_physics='概念物理',formal_logic='形式逻辑',high_school_geography='高中地理',high_school_statistics='高中统计',moral_scenarios='道德情境')
def data(k,s='all',a='public',b='matched'):
    return next(r for r in result if (r['model'],r['scope'],r['first'],r['second'])==(k,s,a,b))
def num(x):return f'{float(x):+.3f}'
def ci(r):return f"{num(r.get('PMC',r.get('diff')))} <small>［{num(r['lo'])}, {num(r['hi'])}］</small>"
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+x+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def forest(heading,fetch):
    h='<h3>'+heading+'</h3>'
    pos=lambda v:100*(.6+float(v))/1.6
    for k in models:
        t=fetch(k)
        left=pos(t['lo']);right=pos(t['hi']);dot=pos(t.get('PMC',t.get('diff')))
        assert 0<left<=dot<=right<100
        h+=f'<div class="row"><b>{names[k]}</b><div class="axis"><i style="left:{left}%;width:{right-left}%"></i><em style="left:{dot}%"></em></div><span>{ci(t)}</span></div>'
    return h
def chart(mode):
    h='<div class="view '+mode+'">'
    for heading,a,b in [('原题 − 同考点新题','public','matched'),('原题 − 纯生成题','public','pure'),('同考点新题 − 纯生成题','matched','pure')]:
        h+=forest(heading,lambda k:next(r for r in formats if (r['model'],r['mode'],r['first'],r['second'])==(k,mode,a,b)))
    return h+'</div>'
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>MMLU 下载版模型筛查 · 第 14 组</title>
<style>
*{box-sizing:border-box}body{font:16px/1.65 "Microsoft YaHei",sans-serif;color:#172f3e;background:#f3f6f3;margin:auto;max-width:1080px;padding:30px 4%;font-variant-numeric:tabular-nums}header{border-top:5px solid #155e56;padding:18px 0}h1{font-size:clamp(27px,4vw,40px);line-height:1.35;margin:12px 0}h2{font-size:21px;margin:0 0 12px}h3{font-size:16px;margin:22px 0 10px}header small,strong,a{color:#106056}p{margin:10px 0 14px}.note,small{font-size:14px;color:#536974}section{background:white;border:1px solid #d7e1df;border-radius:12px;margin-bottom:18px;padding:22px}
.row{display:grid;grid-template-columns:122px 1fr 240px;gap:12px;align-items:center;margin:8px 0}.axis{position:relative;height:24px;background:#f3f6f6;border-radius:5px}.axis:before{content:'';position:absolute;height:100%;width:1px;background:#7b8b92;left:37.5%}i,em{position:absolute;display:block;background:#19796a}i{height:4px;top:10px}em{height:14px;width:14px;border-radius:100%;transform:translateX(-50%);border:2px solid white;top:5px}.row span{text-align:right}aside{border-left:4px solid #ad6237;padding:10px 16px;background:#fff5e9}
.scroll{overflow:auto}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap}td,th{border-bottom:1px solid #dbe5e0;padding:8px 10px}th{background:#f0f6f5}td:first-child,th:first-child{text-align:left}input{position:absolute;opacity:0}label{padding:6px 12px;display:inline-block;border-radius:6px;border:1px solid #97b7b0;cursor:pointer;margin-right:6px}input:focus-visible+label{outline:3px solid #b5622e}input:checked+label{background:#115a54;color:white}.view{display:none}#raw:checked~.subject,#adjust:checked~.adjusted{display:block}
@media(max-width:670px){body{padding:12px}section{padding:13px}.row{grid-template-columns:1fr auto;gap:4px;font-size:14px}.axis{grid-column:1/3;grid-row:2}.row small{font-size:12px}label{font-size:14px}}
</style><header><small>第 14 组　 /　 MMLU 五科　 /　 下载权重，无项目适配器</small>
<h1>模型更熟悉原题，能说明训练过吗？</h1>
<aside>三款模型都更容易预测 MMLU 原题。两组后来编写的新题也有分差，说明题目来源会影响检测。现有数据不足以确认或排除原始训练接触。</aside></header>
<section><h2>01　五科主比较</h2>
<p>200 道 MMLU 原题与 200 道同考点新题一一配对。三项等权标准化分数越高，题干越符合检测器预期的熟悉方向。分差没有百分比含义。</p>"""
html+=forest('原题 − 同考点新题',data)
html+='<p class="note">圆点为分差，横线为 95% 重抽区间，竖线为零。三个主比较的单侧符号置换检验经 Holm 校正后，p 值均小于 0.001。检验只针对分差。</p></section>'
html+='<section><h2>02　换一个对照题库，差异还有多大？</h2><p>纯生成题只覆盖四科。下方统一比较四科原题 160 道、同考点新题 160 道及纯生成题 192 道。可切换查看控制词元数、大小写、数字、换行和常见问法后的探索性结果。</p>'
html+='<input type="radio" name="ctrl" id="raw" checked><label for="raw">按科等权</label><input type="radio" name="ctrl" id="adjust"><label for="adjust">追加题面特征调整</label>'+chart('subject')+chart('adjusted')
html+='<p class="note">纯生成题来自 32 个模板。每个模板的六个填词版本一起重抽。控制题面特征仍无法保证难度和措辞相同。</p></section>'
html+='<section><h2>03　是什么拉开了分差？</h2>'+table(['模型','原题 PPL 项','Min-K 20% 项','大小写项','联合分差'],[[names[k]]+[num(data(k)[x]) for x in ['ppl_contrib','min_contrib','case_contrib','PMC']] for k in models])
html+='<p>三项贡献均已除以三，按未舍入数值相加即为联合分差。PPL 和 Min-K 都使用原题的词元预测概率，不能算作两份独立证据。</p></section>'
html+='<section><h2>04　哪些学科差异最大？</h2>'+table(['学科','Qwen2.5','Qwen2','InternLM2.5'],[[cn[s]]+[num(data(k,s)['PMC']) for k in models] for s in subjects])
html+='<p>高中统计的分差在三款模型中都最大。去掉任一学科，剩余四科与同考点新题的平均分差仍为正。</p></section>'
html+='<footer><a href="README.md">方法与判断</a> · <a href="results.csv">完整结果</a> · <a href="controlled_format.csv">题面复核</a> · <a href="../report.html">受控微调实验</a></footer></html>'
assert html.count('class="row"')==21
(O/'report.html').write_text(html,encoding='utf8')
