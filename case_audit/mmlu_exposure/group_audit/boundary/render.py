"""Offline report with static HTML tabs and exact token-span examples."""
from audit import Z,keys,load,read
from html import escape
names=dict(q25='Qwen2.5',q2='Qwen2',intern='InternLM2.5')
labels=dict(old='随机 50%',old_byte='随机 50% · 按字节',fixed='边界固定',byte='边界固定 · 按字节',same='未改词元贡献',changed='已改词元贡献')
orig=read(Z/'original.csv');gate=read(Z/'screen.csv');mask=read(Z/'masks.csv');pure=read(Z/'pure.csv')
def cell(x):return f"{float(x):+.1f}%"
def result(r):return cell(r['effect_pct'])+f" <small>［{float(r['lo']):.1f}, {float(r['hi']):.1f}］</small>"
def pick(k,m,scope='all'):return next(r for r in orig if r['model']==k and r['metric']==m and r['scope']==scope)
def show(k,m):return next(r for r in gate if r['model']==k and r['metric']==m)
def table(head,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+h+'</th>' for h in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def example(k):
    raw=load(Z/(k+'_masks.json'))['rows']; a,b=raw[720:722]
    assert a['id']==b['id'] and a['rep']==0 and b['rep']==1 and a['widths']==b['widths']
    i=0;out=''
    for w in a['widths']:
        x,y=[(' '+r['text'])[i:i+w].replace(' ','·') for r in (a,b)]
        flag='diff' if x!=y else ''
        out+=f'<span class="{flag}">{escape(x)}<br>{escape(y)}</span>';i+=w
    return f"""<div class="pieces">{out}</div><small>原文与扰动后各 {a['n']} 个词元，{a['letters']} 个英文字母中翻转 {b['changes']} 个。点号表示空格。</small>"""
def card(k):
    q=next(r for r in mask if r['kind']=='public' and r['model']==k)
    z=next(r for r in mask if r['kind']=='matched' and r['model']==k)
    html=f"""<section><h2>同一题干的两种写法</h2>
    <p>上排为原题，下排为扰动题。每列对应同一个字节区间，绿色标出改动的词元。全批原题平均翻转 {float(q['mean_flip_pct']):.1f}% 的字母，同考点新题平均翻转 {float(z['mean_flip_pct']):.1f}%。</p>{example(k)}</section>
    <section><h2>训练记录已知时，能检出几次？</h2><p>两个互补版本各有 100 道训练题和 100 道留出题。每格最多触发 2 次。微调前应为 0，微调后希望为 2。只列不使用历史快照的结果。</p>"""
    html+=table(['打分方式','微调前','一轮','四轮','十二轮','通过筛选'],[[labels[m],*[show(k,m)[c] for c in ['pre','one','four','twelve']], '是' if show(k,m)['passed']=='1' else '否'] for m in labels])
    html+='<small>筛选要求微调前无触发，四轮和十二轮各触发两次。每次采用配对随机化单侧检验，门槛 0.05。</small></section>'
    html+='<section><h2>下载版的题源差异</h2><p>比较原题相对于同考点新题的扰动倍率。正值表示原题反应更强，方括号内为 95% 重抽区间。下表的百分比不能解释为训练概率。</p>'
    html+=table(['题目范围','题数','随机 50%','边界固定'],[[label,pick(k,'fixed',s)['n'],result(pick(k,'old',s)),result(pick(k,'fixed',s))] for s,label in [('all','五科合计'),('ratio5','翻转比例相近'),('strict','长度及难度等受限'),('conceptual_physics','概念物理'),('formal_logic','形式逻辑'),('high_school_geography','高中地理'),('high_school_statistics','高中统计'),('moral_scenarios','道德情境')]])
    html+='<p>固定边界后，仅看未改词元的贡献为 '+result(pick(k,'same'))+'，已改词元的贡献为 '+result(pick(k,'changed'))+'。两项在对数尺度上相加。</p>'
    html+='<p>改用四科独立模板生成题复核，固定边界的差异为 '+result(next(r for r in pure if r['model']==k and r['metric']=='fixed'))+'。</p></section>'
    return f'<div class="view" id="v{k}">{html}</div>'
top=table(['下载版模型','随机 50%','固定边界','固定边界 · 按字节'],[[names[k],result(pick(k,'old')),result(pick(k,'fixed')),result(pick(k,'byte'))] for k in keys])
tabs=''.join(f'<input type="radio" name="model" id="{k}" '+('checked' if k==keys[0] else '')+'>' for k in keys)
tabs+=''.join(f'<label for="{k}">{names[k]}</label>' for k in keys)
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>固定分词边界后的整批检测</title>
<style>
*{box-sizing:border-box}body{background:#f2f4f2;color:#182f36;max-width:1060px;margin:auto;padding:30px 4%;font:16px/1.65 "Microsoft Yahei",sans-serif}header{border-top:5px solid #175b55;padding-top:18px;margin-bottom:20px}
h1{font-size:clamp(25px,4.5vw,40px);line-height:1.35;margin:14px 0}h2{font-size:21px;margin:0 0 8px}p{margin:8px 0 14px}small{color:#55666b;font-size:14px}
section{background:white;padding:24px;border-radius:12px;margin:15px 0 22px;border:1px solid #d9e1dd}
.scroll{overflow:auto}table{border-collapse:collapse;white-space:nowrap;width:100%;font-variant-numeric:tabular-nums;text-align:right;margin:6px 0 15px}td,th{padding:8px;border-bottom:1px solid #dfe8e5}th:first-child,td:first-child{text-align:left}th{background:#f3f6f3}label{display:inline-block;cursor:pointer;padding:9px 16px;margin-right:6px;background:white;border:1px solid #a5c3ba;border-radius:8px}input{position:absolute;opacity:0}.view{display:none}
#q25:checked~#vq25,#q2:checked~#vq2,#intern:checked~#vintern{display:block}
#q25:checked~[for=q25],#q2:checked~[for=q2],#intern:checked~[for=intern]{background:#175b55;color:white}
#q25:focus-visible~[for=q25],#q2:focus-visible~[for=q2],#intern:focus-visible~[for=intern]{outline:3px solid #bc692c}
.pieces{display:flex;gap:4px;flex-wrap:wrap;margin:12px 0}.pieces span{font:15px/1.75 Consolas,monospace;padding:3px 6px;background:#edf0ef;border-radius:4px}.pieces .diff{background:#ceedda;color:#11483e}a{color:#135b4e}
@media(max-width:600px){body{padding:12px}section{padding:12px}label{padding:6px 9px;font-size:14px}}
</style><header><small>第 15 组　 /　 MMLU 五科　 /　 大小写扰动复核</small>
<h1>保持分词边界后，还能发现训练痕迹吗？</h1>
<p>同样的英文字母改成大写，可能改变模型切分单词的方式。本轮要求每个词元的起点、终点都保持不变，检查题源差异与训练检出能力如何变化。</p></header>"""
html+='<section><h2>200 道原题对 200 道同考点新题</h2>'+top+'<small>随机方案沿用此前五组掩码。固定边界方案最多三种写法，同一题内去重。两种方案的翻转位置和比例也会变化。</small></section>'
html+='<section><h2>对三款模型的判断均为证据不足</h2><p>固定边界后，五科主比较的单侧随机化检验经三模型校正，三个 p 值依次为 0.761、0.101、0.066。上表区间用分层重抽计算，未经多重校正。</p><p>严格对照检出了十二轮训练的全部六个方向。四轮只触发一个方向，该方向在训练前也会触发。唯一通过探索性筛选的是 InternLM 的随机 50% 按字节方案，但限制长度、大写数和难度后，下载版组间差异由 +3.11% 变为 −3.69%。</p></section>'
html+=tabs+''.join(card(k) for k in keys)+'<footer><a href="README.md">分析说明</a> · <a href="controlled.csv">受控实验</a> · <a href="original.csv">全部组间差异</a> · <a href="../report.html">此前的整批实验</a></footer></html>'
(Z/'report.html').write_text(html,encoding='utf8')
