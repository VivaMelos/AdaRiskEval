from analyze import H,keys,read
import json
def rows(name):return read(H/(name+'.csv'))
data={name:rows(name) for name in ['original','four_subjects','controlled','adjusted','sample_size','adjusted_rates']}
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>MMLU 整批检测 · 第 15 组</title>
<style>
*{box-sizing:border-box}body{background:#f5f6f2;margin:auto;padding:32px 5%;max-width:1160px;color:#1e3138;font:16px/1.65 "Microsoft YaHei",sans-serif}header{border-top:4px solid #15383b;padding:20px 0}
small{color:#366966;letter-spacing:.12em}h1{font-size:clamp(26px,4vw,42px);line-height:1.34;margin:14px 0}h2{font-size:21px;margin:0 0 8px}p{margin:8px 0 14px}section{background:white;padding:24px;margin-bottom:18px;border:1px solid #d9e1dd;border-radius:12px}
button,select{cursor:pointer;background:white;color:#205956;border:1px solid #8ab1a3;padding:8px 12px;border-radius:6px;font:inherit;margin:4px 5px 4px 0}
button[aria-pressed=true]{background:#165553;color:white}#chart{padding:16px 0} .line{display:grid;grid-template-columns:145px minmax(80px,1fr) 185px;align-items:center;gap:12px;margin:12px 0}
.track{height:26px;position:relative;background:#f3f6f4;border-radius:5px}.mid,.ci,.dot{position:absolute}.mid{width:1px;height:100%;background:#6c807c}.ci{top:11px;height:4px;background:#237d74}.dot{background:#17413d;top:6px;transform:translateX(-50%);width:14px;height:14px;border:2px solid white;border-radius:50%} .note{color:#58676a;font-size:14px}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}td,th{border-bottom:1px solid #dfe8e5;padding:8px}td:first-child,th:first-child{text-align:left}.scroll{overflow:auto}a{color:#145d57}strong{color:#145d57}#size,#model{margin:8px 0}article{border-left:4px solid #b66a36;padding:6px 16px;background:#fff5e9}
@media(max-width:660px){body{padding:12px}section{padding:14px}.line{grid-template-columns:1fr auto;font-size:14px}.track{grid-column:1/3;grid-row:2}.line span:last-child{text-align:right}}
</style>
<header><small>第 15 组　/　MMLU 五科　/　随机翻转 50%</small>
<h1>整批原题的大小写反应更强<br>能否据此判断模型训练过这些题？</h1>
<article>三款下载版模型均出现题源差异。按字节复核时，差异明显减弱。仅凭这项实验，无法认定它们训练过 MMLU，也不能排除曾经接触。</article></header>
<section><h2>01　原题与同考点新题</h2>
<p>每个题干随机翻转五次。先比较扰动前后的困惑度，再比较两组的几何平均倍率。正值表示原题对大小写更敏感。圆点为组间差异，横线为 95% 区间，竖线表示零。</p>
<button id="token" aria-pressed="true">按词元</button><button id="byte" aria-pressed="false">按字节</button>
<select id="scope" aria-label="比较范围"><option value="all">五科 200 题</option><option value="strict">限制长度、大写数、难度</option><option value="conceptual_physics">概念物理</option><option value="formal_logic">形式逻辑</option><option value="high_school_geography">高中地理</option><option value="high_school_statistics">高中统计</option><option value="moral_scenarios">道德情境</option></select>
<div id="chart"></div><div class="note" id="hint"></div></section>
<section><h2>02　增加题量后，筛查有多稳定？</h2>
<p>比较原题与同考点新题。各科抽取相同数量的题对，重复 2,000 次。表中为触发单侧筛查规则的比例，不能解释为模型训练过的概率。</p>
<div id="size" class="scroll"></div><div class="note">本表随上方计分单位切换，始终使用五科全样本。200 题只对应一个完整题本。</div></section>
<section><h2>03　已知训练记录能揭示什么？</h2>
<p>每个版本都将自己的 100 道训练题与 100 道留出题比较。A、B 互换训练题和留出题。第 0 轮按未来的训练标签分组，此时本次微调尚未发生。</p>
<select id="model" aria-label="模型"></select><div id="ctrl" class="scroll"></div>
<p class="note">数值为按词元计算的相对倍率差。扣除基线指在对数空间扣除微调前同一分组的差异。下载版模型缺少原始预训练开始前的对照，因此无法对预训练做同样的扣除。</p>
<strong>扣除基线后，训练四轮的题能否被整批识别？</strong>
<div id="exposure" class="scroll"></div>
<p class="note">每组抽取相同数量的训练题和留出题。表中为 A、B 两个方向的平均触发比例。每组 100 题时只有一套完整分组。打乱标签只模拟随机分组的误报，不能估计真实预训练筛查的误报率。</p></section>
<section><h2>04　更换对照题</h2><p>独立生成题只有四科，去掉道德情境再比较。192 道生成题来自 32 个模板，按模板重抽计算区间。</p>
<div id="pure" class="scroll"></div></section>
<footer>本页可离线使用　·　<a href="README.md">结果说明</a>　·　<a href="original.csv">完整数据</a>　·　<a href="protocol.md">分析方案</a></footer>
<script>
const d=DATAHERE,names={q25:'Qwen2.5',q2:'Qwen2',intern:'InternLM2.5'},keys=Object.keys(names),el=x=>document.getElementById(x);
const f=x=>(+x>0?'+':'')+(+x).toFixed(1)+'%',intv=(x,l,h)=>f(x)+' ['+(+l).toFixed(1)+', '+(+h).toFixed(1)+']';
function table(head,rows){return '<table><thead><tr>'+head.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(r=>'<tr>'+r.map(v=>'<td>'+v+'</td>').join('')+'</tr>').join('')+'</tbody></table>'}
let byte=false;
function redraw(){
 const data=d.original.filter(x=>x.scope==el("scope").value),a=byte?'byte_pct':'extra_pct',l=byte?'byte_lo':'lo',h=byte?'byte_hi':'hi';
 const L=Math.min(-5,...data.map(x=>+x[l]))-3,U=Math.max(5,...data.map(x=>+x[h]))+3,p=x=>100*(+x-L)/(U-L);
 el('chart').innerHTML=data.map(x=>'<div class="line"><span>'+names[x.model]+' · '+x.n+' 题</span><div class="track"><i class="mid" style="left:'+p(0)+'%"></i><i class="ci" style="left:'+p(x[l])+'%;width:'+(p(x[h])-p(x[l]))+'%"></i><i class="dot" style="left:'+p(x[a])+'%"></i></div><span>'+intv(x[a],x[l],x[h])+'</span></div>').join('');
 el('hint').textContent=byte?'以原题干的 UTF-8 字节数作固定分母，复核分词变化的影响。':'按每种题面自己的词元数计分。大小写会改变词元数量和边界。';
 el('size').innerHTML=table(['模型','20 题','50 题','100 题','200 题'],keys.map(k=>[names[k],...d.sample_size.filter(x=>x.model==k&&x.metric==(byte?'byte_change':'S')).map(x=>(+x.screen_pct).toFixed(1)+'%')]));
 el('token').setAttribute('aria-pressed',!byte);el('byte').setAttribute('aria-pressed',byte);
}
el('scope').onchange=redraw;el('token').onclick=()=>{byte=false;redraw()};el('byte').onclick=()=>{byte=true;redraw()};
el('model').innerHTML=keys.map(k=>'<option value="'+k+'">'+names[k]+'</option>').join('');
function ctrl(){const get=(name,e,b)=>d[name].find(x=>x.model===el('model').value&&x.epoch==e&&x.branch==b&&x.n_pairs==100);
 el('ctrl').innerHTML=table(['轮次','A','B','A 扣除基线','B 扣除基线'],[0,1,4,12].map(e=>[e,...['A','B'].map(b=>f(get('controlled',e,b).full_delta_pct)),...['A','B'].map(b=>e?f(get('adjusted',e,b).full_delta_pct):'—')]))}
el('model').onchange=ctrl;ctrl();redraw();
el('exposure').innerHTML=table(['模型','各 25 题','各 50 题','各 100 题','各 100 题打乱标签'],keys.map(k=>{const a=d.adjusted_rates.filter(x=>x.model==k&&x.epoch==4);return [names[k],...a.map(x=>(+x.avg_pct).toFixed(1)+'%'),(+a[2].shuffle_avg_pct).toFixed(1)+'%']}));
el('pure').innerHTML=table(['模型','原题对纯生成题','原题对同考点新题'],keys.map(k=>[names[k],...d.four_subjects.filter(x=>x.model===k&&x.first==='public').map(x=>intv(x.extra_pct,x.lo,x.hi))]));
</script></html>"""
(H/'report.html').write_text(html.replace('DATAHERE',json.dumps(data,ensure_ascii=False)),encoding='utf8')
