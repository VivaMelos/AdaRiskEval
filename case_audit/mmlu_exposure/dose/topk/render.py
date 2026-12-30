"""Self-contained tables for all K values, paired control panels, and epochs."""
from compare import R,read,models,ks,ps,rates
s=read(R/'summary.csv');c=read(R/'curve.csv')
names=dict(q25='Qwen2.5',q2='Qwen2',intern='InternLM2.5')
labels={'PPL':'原题 PPL','Case':'大小写','PM':'PPL + Min-K','PMT':'PPL + Min-K + Top-10','PMC':'PPL + Min-K + 大小写','PMTC':'三项 + Top-10'}
for k in ks:
    labels['Top'+str(k)]='Top-'+str(k)
    labels['PMC_T'+str(k)]='三项 + Top-'+str(k)
for p in ps:labels['Min'+str(p)]='Min-K '+str(p)+'%'
def entry(k,e,m):
    return next(t for t in s if t['model']==k and int(t['epoch'])==e and t['method']==m)
def display(n):return str(n)+'%' if n else '未达到'
def table(h,data):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in h)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in a)+'</tr>' for a in data)+'</tbody></table></div>'
def summary(e,methods):
    rows=[]
    for m in methods:
        g=[entry(k,e,m) for k in models]
        vals=[r['both_start'] for r in g]
        joint=display(max(map(int,vals))) if all(vals) else '未达到'
        rows.append([labels[m],*[display(x) for x in vals],'<strong>'+joint+'</strong>',str(sum(int(r['false_hit']) for r in g))+'/3','%.4f'%(sum(float(r['mean_auc']) for r in g)/3)])
    return table(['方法',*names.values(),'共同起点','误报','平均 AUROC'],rows)
def panels(e):
    out=f'<div class="panel p{e}"><section><h2>01　整批检出与单题排序 · 第 {e} 轮</h2><p>表中起点要求使用两份 0% 对照时，该档和全部更高档都检出。误报列记录第二份 0% 版本相对第一份触发的模型数。平均 AUROC 衡量单题排序能力，0.5 对应随机排序。</p>'
    out+=summary(e,['PPL','Top10','Min20','Case','PM','PMT','PMC','PMTC'])
    out+='<p class="note">三项指 PPL、Min-K 20% 和随机翻转约一半字母的按字节扰动得分。四项加入 Top-10 命中率。各项以原 0% 版本为准做标准化，等权平均。</p></section>'
    out+='<section><h2>02　各污染档的检出情况</h2><p>每个模型固定 200 道题。深绿表示两份基准都检出，浅橙表示只在其中一份基准下检出。单个低档触发后可能回落。</p>'
    rows=[]
    for k in models:
        for m in ['PPL','PMC','PMTC']:
            data=[v for v in c if int(v['epoch'])==e and v['model']==k and v['method']==m and int(v['dose'])>0]
            rows.append([names[k],labels[m],*[['<i>无</i>','<i class="one">一份</i>','<i class="two">两份</i>'][int(v['hit'])+int(float(v['alt_lo'])>0)] for v in data]])
    out+=table(['模型','方法',*[str(p)+'%' for p in rates[1:]]],rows)
    out+='</section><section><h2>03　真实下一词元的 Top-10 命中率</h2><p>对每道题逐个预测真实词元，统计它进入全词表前十的比例，再对题目等权平均。</p>'
    out+=table(['模型',*[display(p) for p in rates],'复训 0%'],[[names[k],*['%.2f%%'%(100*float(t['mean'])) for t in c if t['model']==k and t['method']=='Top10' and int(t['epoch'])==e]] for k in models])
    out+='</section><section><h2>04　改变 K 值会怎样？</h2><p>主要设置为 Top-10 和 Min-K 20%。下方其他联合设置属于补充比较，尚未用独立题本验证。</p>'
    out+=summary(e,['PMC']+['PMTC' if k==10 else 'PMC_T'+str(k) for k in ks])
    out+='<details><summary>展开六档 Top-K 和四档 Min-K 单项成绩</summary>'+summary(e,['Top'+str(k) for k in ks]+['Min'+str(p) for p in ps])+'</details></section></div>'
    return out
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Top-K 与八档污染检测 | 第 14 组</title>
<style>
*{box-sizing:border-box}body{max-width:1150px;margin:auto;padding:28px 4%;font:16px/1.6 "Microsoft YaHei",sans-serif;color:#182e3c;background:#f3f6f5;font-variant-numeric:tabular-nums}header{border-top:5px solid #14564b;padding-top:16px}h1{font-size:clamp(24px,4vw,39px);margin:8px 0 14px}h2{margin:0 0 8px;font-size:21px}p{margin:8px 0 14px}small,a,strong{color:#11584c}.scroll{overflow:auto}table{white-space:nowrap;border-collapse:collapse;width:100%;font-size:15px;text-align:right}td,th{padding:8px 10px;border-bottom:1px solid #e4e9e7}td:first-child,th:first-child{text-align:left}th{background:#eef3f1}section{background:white;border:1px solid #d9e1dd;border-radius:12px;margin:16px 0;padding:22px}.note{font-size:14px;color:#536772}summary{color:#12544a;margin:15px 0;cursor:pointer}i{display:inline-block;min-width:44px;border-radius:4px;background:#f2f4f5;color:#62737f;font-style:normal;text-align:center;padding:3px}.one{background:#fae1bf;color:#733700}.two{background:#17665c;color:white}
input{position:absolute;opacity:0}label{background:white;padding:7px 18px;border:1px solid #c8dad5;border-radius:7px;display:inline-block;cursor:pointer}input:checked+label{background:#14564b;color:white}input:focus-visible+label{outline:3px solid #c96937}.panel{display:none}#e1:checked~.p1,#e4:checked~.p4{display:block}@media(max-width:650px){body{padding:12px}section{padding:13px}}@media print{.panel{display:block}label{display:none}}
</style>
<header><small>第 14 组　 /　 MMLU 五科　 /　 458,010 次词元预测</small>
<h1>加入 Top-K 后，能更早发现污染吗？</h1>
<p>四轮后，原题 PPL 的跨模型共同起点是 20%，三项联合为 10%，再加入 Top-10 后为 50%。只训练一轮时，三项和四项联合都没有共同起点，且都在三款模型中的两款出现过误报。</p>
<p class="note">结果限于固定题本与本次额外微调，依赖已知 0% 参照。不能反推原始预训练的污染比例。</p></header>
<input type="radio" id="e4" name="epoch" checked><label for="e4">训练四轮</label>
<input type="radio" id="e1" name="epoch"><label for="e1">训练一轮</label>"""
html+=panels(4)+panels(1)+'<footer><a href="README.md">分析说明</a>　·　<a href="summary.csv">方法汇总</a>　·　<a href="curve.csv">八档曲线</a>　·　<a href="protocol.md">实验规则</a></footer></html>'
assert html.count('<table>')==10 and html.count('class="two"')>0
(R/'report.html').write_text(html,encoding='utf8')
