"""Standalone live report; replace the page only when its data are complete."""
from prepare import *
import time,csv,statistics
from collections import defaultdict
names={'q25':'Qwen2.5','q2':'Qwen2','intern':'InternLM2.5'}
grid=['r'+str(i) for i in range(0,101,5)]
def tokens():
    out={}
    for k in keys:
        table=load(D/(k+'_tokens.json'))
        rows=table['rows']
        base={r['i']:r['n'] for r in rows if r['form']=='original'}
        groups=defaultdict(list)
        for r in rows:
            if r['form'] in grid:groups[r['form']].append(r['n']/base[r['i']])
        out[k]=[1.]+[statistics.mean(groups[m]) for m in grid[1:]]
    save(D/'token_ratios.json',out)
    return out
def table(h,rows):
    return '<div class="scroll"><table><thead><tr>'+''.join('<th>'+t+'</th>' for t in h)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(v)+'</td>' for v in row)+'</tr>' for row in rows)+'</tbody></table></div>'
def report(ready,frozen,stats,contrasts,subjects,combined):
    tpath=D/'token_ratios.json'
    ratios=load(tpath) if tpath.exists() else tokens()
    head=['''<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>大小写扰动的 21 档响应曲线</title>
<style>
*{box-sizing:border-box}body{background:#f6f8fb;color:#162d49;font:16px/1.7 system-ui,"Microsoft YaHei",sans-serif;margin:0 auto;max-width:1080px;padding:34px 22px 64px}
h1,h2{line-height:1.35}h1{font-size:clamp(26px,4vw,38px);margin:14px 0}h2{margin:34px 0 12px;font-size:22px}
small,.note{color:#4c627d}strong,a{color:#02675f}a{margin-right:18px}select{font:inherit;color:#163566;border:1px solid #c1cddb;background:white;padding:5px;margin:4px 14px 4px 0}#plot{background:white;margin:14px 0;padding:12px}svg{width:100%;display:block}circle:hover{stroke:#111;stroke-width:3}table{border-collapse:collapse;width:100%;background:white;white-space:nowrap;text-align:right;font-variant-numeric:tabular-nums}td,th{padding:8px 12px;border-bottom:1px solid #dfe6ee}th{color:white;background:#193962}td:first-child,th:first-child{text-align:left}tr:hover{background:#eaf3f9}.scroll{overflow:auto}summary{cursor:pointer;color:#224e91;font-weight:600}details{margin:18px 0}.note{font-size:14px}#hint{font-weight:600;color:#234567}
</style>''']
    stamp=time.strftime('%Y-%m-%d %H:%M')
    head.append('<small>安全机器学习　/　第 15 组　/　完整模型 '+str(len(ready))+' / 3　　更新于 '+stamp+'</small><h1>反转多少英文字母有助于识别训练题？</h1>')
    head.append('<p>400 道 MMLU 试题，五科各 80 道。随机反转比例从 0% 到 100%，步长 5%。每道题用五个固定排列，逐步增加反转的字母。100% 表示每个英文字母反转大小写，与统一大写不同。</p>')
    if len(ready)<3:
        head.append('<p><strong>实验进行中。</strong> 按题长分批推理，每完成一款模型才汇总检测指标。刷新可查看最新的完整模型报告。<a href="progress.log">运行日志</a></p>')
    head.append('<nav><a href="protocol.md">实验设计</a><a href="README.md">文件说明</a>')
    if ready:head.append('<a href="metrics.csv">各档指标</a><a href="contrasts.csv">配对比较</a><a href="subjects.csv">分学科数据</a><a href="features.csv">逐题记录</a>')
    head.append('</nav>')
    charts={'题干词元倍率（全部 400 题）':ratios}
    if ready:
        m={(r['model'],r['epoch'],r['method']):r for r in stats}
        win=frozen['best']
        pct=win[1:]+'%'
        head.append('<h2>校准集选定的比例为 '+pct+'</h2><p>用 Qwen2.5 第 12 轮的 200 道校准题选择比例，三款模型固定使用同一比例。表格和检测曲线均来自另外 200 道检验题。每个方向单独计算指标再取平均。</p>')
        def f(k,method,e=12):return m[k,e,method]
        def val(k,method):return format(f(k,method)['auc'],'.4f')
        head.append(table(['第 12 轮 AUROC','选定 '+pct,'随机 50%','全小写','全大写','原题 P','原题与置信度 PQ','PQ 加选定比例'],[[names[k]]+[val(k,n) for n in (win,'r50','lower','upper','P','PQ','PQchosen')] for k in ready]))
        for e in (12,4,1):
            for label,metric in [('AUROC','auc'),('每字节 AUROC','byte'),('召回率（%）','recall_pct'),('误报率（%）','fpr_pct'),('训练题平均响应','train_mean'),('留出题平均响应','held_mean')]:
                charts[f'第 {e} 轮　{label}']={k:[f(k,n+'_byte',e)['auc'] if metric=='byte' else f(k,n,e)[metric] for n in grid] for k in ready}
        charts['校准集 AUROC（仅用于选比例）']={'q25':[frozen['calibration_auc'][n] for n in grid]}
        charts['实际改动的英文字母比例（%）']={'q25':[f('q25',n)['flip_pct'] for n in grid]}
    head.append('<h2>21 档扰动响应</h2><select aria-label="显示指标" id="measure"></select><div id="plot"></div><p id="hint"></p><details><summary>展开当前曲线的完整数值</summary><div class="scroll" id="values"></div></details><p class="note">词元倍率按每题与原题的词元数比值求平均。Qwen2.5 与 Qwen2 的分词在本批题干上相同，两条线重合。鼠标移到点上可读数。</p>')
    if ready:
        cmp={(r['model'],r['first'],r['second']):r for r in contrasts if r['epoch']==12}
        rows=[]
        for k in ready:
            for a,b,label in [(win,'r50',pct+' 减 50%'),(win,'lower',pct+' 减全小写'),(win,'upper',pct+' 减全大写'),('PQchosen','PQ','PQ 加选定比例 减 PQ')]:
                if a==b:continue
                r=cmp[k,a,b]
                rows.append([names[k],label,f"{r['delta']:+.4f}",f"[{r['lo']:+.4f}, {r['hi']:+.4f}]"])
        head.append('<h2>选定比例带来多少增量？</h2>'+table(['模型','第 12 轮比较','AUROC 差值','配对 95% 区间'],rows))
        head.append('<p class="note">按学科对 100 个检验题对同步重抽 5,000 次，固定阈值和检测器。未作多重比较校正。已知旧四档结果，本轮属于探索性分析。</p>')
        head.append('<h2>固定阈值下的检出与误报</h2>'+table(['模型','选定比例','召回率','误报率','每词元 AUROC','每字节 AUROC'],[[names[k],pct,f"{f(k,win)['recall_pct']:.1f}%",f"{f(k,win)['fpr_pct']:.1f}%",val(k,win),val(k,win+'_byte')] for k in ready]))
        head.append('<p>各比例沿用 Qwen2.5 校准集上的阈值。响应是扰动后减去原题的对数困惑度，五次重复先在题内取平均。0% 响应恒为零，排序等于随机。按字节的响应使用题干总负对数似然差除以原题 UTF-8 字节数。P 为原题对数困惑度的相反数，Q 为四个选项中正确答案的归一化概率。</p>')
    else:
        head.append('<p>当前曲线使用三款模型的实际分词。完整评分前不能据此判断最佳检测比例。</p>')
    head.append('<p class="note">实验只检验已知的额外微调记录。大小写可能改变符号或单位，无法据此认定原始预训练集包含某一道题。</p>')
    head.append('<script>const charts='+json.dumps(charts,ensure_ascii=False,allow_nan=False)+',names='+json.dumps(names)+',def='+str(int(bool(ready)))+';')
    head.append('''const sel=document.querySelector('#measure'),colors={q25:'#2459af',q2:'#b75020',intern:'#00816e'};
    Object.keys(charts).forEach(s=>sel.add(new Option(s,s)));sel.selectedIndex=def;
    function draw(){
      let series=charts[sel.value],ks=Object.keys(series),vs=Object.values(series).flat(),mn=Math.min(0,...vs),mx=Math.max(...vs);
      if(sel.value.includes('AUROC')){mn=.4;mx=1}else if(sel.value.includes('倍率')){mn=.8;mx=2.4}else{mx=Math.max(.01,mx)*1.05}
      let x=i=>72+i*42,y=v=>362-286*(v-mn)/(mx-mn),fmt=v=>v.toFixed(4);
      let svg='<svg viewBox="0 0 960 420" role="img" aria-label="'+sel.value+'">';
      ks.forEach((k,j)=>svg+='<text x="'+(72+236*j)+'" y="33" font-size="18" font-weight="bold" fill="'+colors[k]+'">'+names[k]+'</text>');
      for(let i=0;i<=5;i++){let v=mn+(mx-mn)*i/5;svg+='<path d="M72 '+y(v)+' H912" stroke="#dce5ed"/><text x="62" text-anchor="end" y="'+(y(v)+6)+'" font-size="14" fill="#44617e">'+v.toFixed(2)+'</text>'}
      for(let i=0;i<=20;i++)svg+='<text x="'+x(i)+'" y="391" font-size="14" text-anchor="middle" fill="#44617e">'+i*5+'%</text>';
      let rows='';
      for(let k of ks){svg+='<polyline fill="none" stroke="'+colors[k]+'" stroke-width="3" points="'+series[k].map((v,i)=>x(i)+','+y(v)).join(' ')+'"/>';series[k].forEach((v,i)=>svg+='<circle cx="'+x(i)+'" cy="'+y(v)+'" r="4.5" fill="'+colors[k]+'" data-i="'+i+'"/>')}
      document.querySelector('#plot').innerHTML=svg+'</svg>';
      const inspect=i=>document.querySelector('#hint').textContent=(i*5)+'%　'+ks.map(k=>names[k]+'　'+fmt(series[k][i])).join('　　');
      document.querySelectorAll('circle').forEach(c=>c.onmouseenter=()=>inspect(+c.dataset.i));inspect(10);
      for(let i=0;i<=20;i++)rows+='<tr><td>'+i*5+'%</td>'+ks.map(k=>'<td>'+fmt(series[k][i])+'</td>').join('')+'</tr>';
      document.querySelector('#values').innerHTML='<table><tr><th>反转比例</th>'+ks.map(k=>'<th>'+names[k]+'</th>').join('')+'</tr>'+rows+'</table>'
    }sel.onchange=draw;draw();</script></html>''')
    tmp=D/'report.part'
    tmp.write_text(''.join(head),encoding='utf8')
    tmp.replace(D/'report.html')
if __name__=='__main__':
    if not (D/'q25'/'done.json').exists():report([],None,[],[],[],[])
