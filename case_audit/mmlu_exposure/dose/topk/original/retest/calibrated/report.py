from generate import H,Z,read,load,models,subjects,orig
from html import escape as esc
out=read(H/'metrics.csv')
difficulty=read(H/'difficulty.csv')
items=read(H/'items.csv')
choices=read(H/'judging.csv')
bank=load(H/'bank.json')
names=dict(q25='Qwen2.5',q2='Qwen2',intern='InternLM2.5',mean='三款平均')
cn=dict(zip(subjects,['概念物理','形式逻辑','高中地理','高中统计','道德情境']))
def fmt(x):return f'{float(x):.3f}'.rstrip('0').rstrip('.')
def sign(x):return ('+' if float(x)>0 else '')+fmt(x)
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+v+'</th>' for v in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+v+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def entry(k,v,ex='0'):
    return next(r for r in out if r['model']==k and r['version']==v and r['drop_invalid_pair']==ex)
def values(v,ex):
    parts=[]
    for k in models:
        r=entry(k,v,ex)
        parts.append([names[k]]+[fmt(r[a+'_pct'])+'%' for a in ['base','flag','control','both']]+[sign(r['excess'])+' ['+fmt(r['lo'])+', '+fmt(r['hi'])+']'])
    return table(['模型','原卷','只换高分题','只换对照题','两组全换','额外降幅 [95% 区间]'],parts)
def tabs(tid,options):
    inputs='';blocks=''
    for j,(label,content) in enumerate(options):
        token=tid+str(j)
        inputs+=f'<input name="{tid}" type="radio" id="{token}" '+('checked' if not j else '')+f'><label for="{token}">{label}</label>'
        blocks+=f'<div class="pane {token}">{content}</div>'
        css.append(f'#{token}:checked~.{token}'+'{display:block}')
    return '<div>'+inputs+blocks+'</div>'
def panel(k):
    rows=[r for r in items if r['model']==k]
    judges=' 和 '.join(names[m] for m in models if m!=k)
    h=f'<p>本卷由 {judges} 选题。下载 <a href="{k}_flag.csv">只换高分题卷</a> · <a href="{k}_control.csv">对照卷</a> · <a href="{k}_both.csv">两组全换卷</a> · <a href="{k}_selected.csv">选中 40 题</a></p>'
    for s in subjects:
        h+='<h3>'+cn[s]+'</h3>'
        for r in sorted((t for t in rows if t['subject']==s),key=lambda x:(int(x['pair']),x['group']!='flag')):
            i=r['id'];j=int(r['candidate']);x=next(b for b in bank if b['id']==i and b['candidate']==j);o=orig[i]
            label='高分' if r['group']=='flag' else '对照'
            h+=f'<details><summary><strong>{label} · {r["pair"]}</strong>　{esc(x["topic"])}　<small>候选 {j}　预测 {r["before"]} → {r["after"]}　答案 {r["gold"]}</small></summary>'
            if x['index']==39:h+='<aside>原卷的相关系数题缺少正确选项。此处原题保留原标签，新题正确答案为未定义。</aside>'
            h+='<div class="pair">'
            for t,q,options in [('原题',o['original'],o['options']),('选中题',x['stem'],x['options'])]:
                h+='<div><strong>'+t+'</strong><p class="question">'+esc(q)+'</p>'
                for a,b in enumerate(options):
                    h+=('<div class="correct">' if a==x['gold'] else '<div>')+'ABCD'[a]+'. '+esc(b)+'</div>'
                h+='</div>'
            v=sorted((u for u in choices if u['target']==k and u['id']==i),key=lambda a:int(a['candidate']))
            h+='</div>'+table(['两位评委的平均难度差']+[f'候选 {p}' for p in range(1,6)],[['越小越接近原题']+[('✓ ' if a['selected']=='1' else '')+fmt(a['distance']) for a in v]])
            h+='<p class="note">目标模型的难度差为 '+fmt(r['gap'])+'，随机五选一的期望为 '+fmt(r['uniform_gap'])+'。这些值只在锁定后用于评估。</p></details>'
    return h
css=[]
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>跨模型校准复测 · 第 15 组</title>
<style>
*{box-sizing:border-box}body{margin:auto;max-width:1120px;padding:26px 4%;background:#f3f6f4;color:#192e3b;font:16px/1.65 "Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
header{border-top:5px solid #175f54;padding:20px 0}h1{font-size:clamp(25px,4vw,40px);line-height:1.35;margin:10px 0}h2{font-size:21px;margin:0 0 10px}h3{font-size:17px;margin:20px 0 10px}small,.note{font-size:14px;color:#546b75}a,header small,strong,.correct{color:#136352}.correct{font-weight:bold}aside{background:#fff3e6;border-left:4px solid #b86827;padding:12px 15px}section{background:white;border-radius:12px;border:1px solid #dde6e1;padding:22px;margin-bottom:18px}
p{margin:10px 0 14px}.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;text-align:right;white-space:nowrap;font-size:15px}th,td{padding:9px 10px;border-bottom:1px solid #dae5e1}th{background:#eff5f2}td:first-child,th:first-child{text-align:left}input{position:absolute;opacity:0}label{cursor:pointer;border:1px solid #a2bfb2;border-radius:6px;margin:4px 6px 10px 0;padding:6px 12px;display:inline-block}input:checked+label{color:white;background:#175f54}input:focus-visible+label{outline:3px solid #af6121}.pane{display:none}
details{border-top:1px solid #e1ebe6;padding:10px 0}summary{cursor:pointer}.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;margin:12px 0}.pair>div{background:#f4f6f5;padding:14px;overflow-wrap:anywhere;border-radius:7px}.question{white-space:pre-wrap}
@media(max-width:680px){body{padding:10px}section{padding:12px}.pair{grid-template-columns:1fr}label{font-size:14px}}
CSSHERE</style>
<header><small>第 15 组　 /　 MMLU 五科　 /　 200 道候选题</small>
<h1>用另外两款模型选题，难度能对齐吗？</h1>
<aside>与随机五选一相比，平均难度差缩小了 8.6%，但整体改善区间包含零。换掉高熟悉度题后，Qwen2.5 提高 3 个百分点，Qwen2 提高 1 个百分点，InternLM2.5 持平。</aside></header>
<section><h2>01　两位评委的选择能否迁移到第三款模型？</h2>
<p>每道原题另写五个版本。两款评委比较四种答案位置下的答对比例和正确选项概率，选最接近原题的版本。以下难度差在未参与自身选题的目标模型上计算，越小越好。</p>"""
rows=[]
for k in [*models,'mean']:
    u,v=[r for r in difficulty if r['group']=='both' and r['model']==k]
    rows.append([names[k],fmt(v['reference']),fmt(u['reference']),fmt(u['selected']),sign(u['relative_pct'])+'%',f"[{fmt(u['lo'])}, {fmt(u['hi'])}]"])
html+=table(['目标模型','上次单版','随机五选一','本次校准','相对随机改善','绝对改善 95% 区间'],rows)
html+='<p class="note">相对改善以随机五选一的难度差为分母。区间对应绝对差值。三款共用同一批原题，按科同步重抽 20 个题对。</p></section>'
html+='<section><h2>02　校准后，原卷成绩是否下降？</h2>'
options=[('本轮复测','primary','0'),('轮换选项','rotated','0'),('排除争议题对','primary','1'),('去掉道德情境','primary_no_moral','0'),('随机换题期望','uniform','0'),('上次单版','prior','0')]
html+=tabs('score',[(name,values(v,ex)) for name,v,ex in options])
html+='<p class="note">额外降幅为只换对照题卷的成绩减去只换高分题卷的成绩，单位为百分点。正值表示高分题掉分更多。主结果的三个区间均跨零。每款模型的卷子不同，不能用换题后分数进行模型排名。</p></section>'
html+='<section><h2>03　核对每一道题</h2><p>选择目标模型后展开题目。绿色为答案键。预测为原答案顺序下的模型选择。每份完整题本均保留 200 道题。</p>'
html+=tabs('model',[(names[k],panel(k)) for k in models])
html+='</section><footer><a href="README.md">说明与局限</a> · <a href="candidates.csv">候选题库</a> · <a href="judging.csv">选题明细</a> · <a href="metrics.csv">复测结果</a> · <a href="difficulty.csv">难度检验</a></footer></html>'
html=html.replace('CSSHERE','\n'.join(css))
assert html.count('<details>')==120 and len(css)==9
(H/'report.html').write_text(html,encoding='utf8')
