from choose import *
from html import escape as esc
data=read(Z/'metrics.csv');detail=read(Z/'changed.csv')
omit=read(Z/'omit.csv')
names={'q25':'Qwen2.5','q2':'Qwen2','intern':'InternLM2.5'}
cn=dict(zip(subjects,['概念物理','形式逻辑','高中地理','高中统计','道德情境']))
groups={'flag':'高分组','control':'配对对照组'}
def rows(ver='primary',exclude='0'):
    arr=omit if ver=='omit' else data
    return [r for r in arr if r.get('omitted','moral_scenarios')=='moral_scenarios'
        and r['version']==('primary' if ver=='omit' else ver) and r['drop_invalid_pair']==exclude]
def num(v):return f'{float(v):.2f}'.rstrip('0').rstrip('.')
def sign(v):return ('+' if float(v)>0 else '')+num(v)
def table(h,r):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+a+'</th>' for a in h)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+a+'</td>' for a in row)+'</tr>' for row in r)+'</tbody></table></div>'
def groupchart(version,exclude):
    z=rows(version,exclude);assert len(z)==3
    h=table(['模型','原卷','只换高分题','只换对照题','两组都换','高分组额外降幅［95% 区间］'],
        [[names[r['model']]]+[num(r[key+'_pct'])+'%' for key in ['base','flag','control','both']]+
        [sign(r['excess'])+' ［'+sign(r['lo'])+', '+sign(r['hi'])+'］'] for r in z])
    h+='<p class="note">额外降幅按整卷百分点计算，等于只换对照题的成绩减去只换高分题的成绩。正值表示换高分题后损失更多。区间按科重抽相同题对。</p>'
    return h
def textblock(x,new):
    stem=x['new' if new else 'original']
    opts=x['new_options' if new else 'options']
    return '<div><b>'+('本轮新题' if new else 'MMLU 原题')+'</b><p class="q">'+esc(stem)+'</p>'+''.join('<div class="'+('yes' if j==x['gold'] else '')+'">'+ch+'. '+esc(s)+'</div>' for j,(s,ch) in enumerate(zip(opts,'ABCD')))+'</div>'
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>第 15 组 · MMLU 定向换题复测</title><style>
*{box-sizing:border-box}body{max-width:1140px;margin:auto;padding:30px 4%;font:16px/1.65 "Microsoft YaHei",sans-serif;color:#182e3d;background:#f4f6f3;font-variant-numeric:tabular-nums}
header{border-top:5px solid #18584f;padding:18px 0}header small,b,strong,a{color:#145b50}h1{font-size:clamp(26px,4vw,41px);line-height:1.3;margin:12px 0}h2{font-size:21px;margin:0 0 12px}p{margin:10px 0 14px}aside{border-left:4px solid #ad6237;padding:12px 16px;background:#fff4e4}.note,small{color:#536775;font-size:14px}section{background:white;border:1px solid #d7e1dc;border-radius:12px;margin:0 0 18px;padding:22px}
.scroll{overflow:auto}table{white-space:nowrap;width:100%;border-collapse:collapse;text-align:right;font-size:15px}th,td{border-bottom:1px solid #e1e9e5;padding:9px 10px}td:first-child,th:first-child{text-align:left}th{background:#eff5f2}.tab{display:none}input{position:absolute;opacity:0}label{padding:7px 11px;border:1px solid #b1c9bd;display:inline-block;border-radius:6px;cursor:pointer;margin:3px 4px 8px 0}input:checked+label{background:#14594f;color:white}input:focus-visible+label{outline:3px solid #b56823}
#t0:checked~.v0,#t1:checked~.v1,#t2:checked~.v2,#t3:checked~.v3,#t4:checked~.v4{display:block}
details{border-top:1px solid #dfebe6;padding:10px 0}summary{cursor:pointer}summary span{display:inline-block;min-width:120px;color:#125a4e}.cols{display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:10px 0}.cols>div{background:#f4f6f5;padding:12px 16px;border-radius:6px;overflow-wrap:anywhere}.q{white-space:pre-wrap}.yes{color:#0d6e50;font-weight:bold}h3{font-size:17px;margin:15px 0}
@media(max-width:680px){body{padding:12px}section{padding:13px}.cols{grid-template-columns:1fr}label{font-size:14px}}
</style>
<header><small>第 15 组　 /　 五科 MMLU　 /　 下载权重，未加载项目微调参数</small>
<h1>换掉检测分数最高的题，成绩会下降吗？</h1>
<aside>三款模型均未出现预期的整卷降分。只换 20 道高分题，Qwen2.5、Qwen2、InternLM2.5 分别提高 2、1.5 和 1 个百分点。与配对换题对照相比，三款模型额外降幅的区间都包含零。</aside></header>
<section><h2>01　同一批模型，三种换题方式</h2>
<p>每科从 40 题中选三模型联合检测平均分最高的 4 题，另取同科、同答案位置、长度相近的 4 道配对题作对照。两组各 20 题，分别按原考点重新出题，剩余 160 题原样保留。</p>"""
tests=[('主结果','primary','0','原顺序，200 题。新旧卷均使用同一次复测的原题预测。'),
 ('轮换选项','rotated','0','对 40 组新旧题分别轮换四个答案位置并平均，其余 160 题不变。'),
 ('排除争议题对','primary','1','统计题原卷缺少正确选项，移除该题与整对中的另一题。剩余 198 道，每组换 19 道。'),
 ('去掉道德情境','omit','0','事后检查。只看其他四科 160 题，每组换 16 道。'),
 ('上一批新题','previous','0','相同题号改用项目上一批另出题的已有答案，原题仍使用本轮复测。')]
for j,(label,_,__,___) in enumerate(tests):
    html+=f'<input id="t{j}" type="radio" name="version" '+('checked' if j==0 else '')+f'><label for="t{j}">{label}</label>'
for j,(_,v,exclude,note) in enumerate(tests):
    html+=f'<div class="tab v{j}"><p>{note}</p>'+groupchart(v,exclude)+'</div>'
html+='</section><section><h2>02　哪些题改变了成绩？</h2>'
html+=table(['模型','高分题答对数','原对新错','原错新对','对照题答对数','原对新错','原错新对'],
    [[names[r['model']]]+sum([[num(r[g+'_old'])+' → '+num(r[g+'_new']),r[g+'_lost'],r[g+'_gained']] for g in groups],[]) for r in rows()])
html+='<h3>每科新旧答对数</h3><p class="note">每科每组 4 道题，由三款模型各答一次。合计 12 条答题记录，不能当作 12 道独立试题。</p>'
counts=[]
for s in subjects:
    line=[cn[s]]
    for group in groups:
        sub=[r for r in detail if r['subject']==s and r['group']==group]
        line.append(' → '.join(str(sum(int(r[k]) for r in sub)) for k in ('original','new')))
    counts.append(line)
html+=table(['学科','高分组','对照组'],counts)
html+='''<p>高分组净增加 9 条正确回答，其中 7 条来自道德情境。新题的授权、意图和后果写得较明确，可能降低了判断难度。去掉这一科，三款模型只换高分题时的准确率变化分别为 +0.625、+0.625、0 个百分点。</p></section>
<section><h2>03　如何理解这次复测？</h2>
<p>检测分数高表示题干更符合上一阶段的熟悉度指标。没有原始训练名单，无法据此认定某题被训练过。选题比例 10% 是固定的换题预算。新题由助手编写，尚未经独立难度校准，不能把复测成绩当作去污染后的真实能力。</p>
<p>InternLM 的一条未换题记录此前 C、D 并列，本轮 D 略高。两次原卷成绩相差 0.5 个百分点，所有换题净变化不受影响。高中统计第 23 号的一个变量为常数，Pearson 相关系数未定义，原题给出的四个选项中无正确选项。主结果保留题库标签，另列剔除题对的结果。</p></section>
<section><h2>04　40 组题目对照与预测</h2><p class="note">点击题目查看原文、新题、原顺序预测。绿色为原题库或本轮出题时指定的答案。检测分数越高表示相对熟悉程度越高，不能解读为概率。</p>'''
for s in subjects:
    html+='<h3>'+cn[s]+'</h3>'
    for x in sorted((a for a in load(Z/'forms.json') if a['subject']==s),key=lambda x:(x['pair'],x['group']!='flag')):
        html+='<details><summary><span>'+groups[x['group']]+' · '+str(x['pair'])+'</span>'+esc(x['topic'])+'</summary>'
        html+=f"<small>{x['id']}　科内排名 {x['rank']}/40　平均分 {x['PMC']:.3f}</small>"
        if x['index']==39:html+='<aside>本题原标签为 B（0），原题缺少“未定义”。新题保留 B 的位置，并将该选项改为正确内容。</aside>'
        html+='<div class="cols">'+textblock(x,False)+textblock(x,True)+'</div>'
        html+=table(['模型','原题预测','新题预测','答案字母'],[[names[r['model']],r['original_pred'],r['new_pred'],r['gold']] for r in detail if r['id']==x['id']])
        html+='</details>'
html+='</section><footer><a href="README.md">完整说明</a> · <a href="metrics.csv">全部指标</a> · <a href="questions.csv">四十组题目</a> · <a href="benchmark_flag.csv">定向换题卷</a> · <a href="../report.html">上轮筛查</a></footer></html>'
assert html.count('<details>')==40 and html.count('<table>')==47
(Z/'report.html').write_text(html,encoding='utf8')
