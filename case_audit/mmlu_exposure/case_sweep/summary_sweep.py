"""Generate a portable local report after each complete model, never from partial batches."""
from pathlib import Path
import time, json, html
D=Path(__file__).resolve().parent
names=dict(q25='Qwen2.5',q2='Qwen2',intern='InternLM2.5')
methods=['lower','upper','swap','r10','r25','r50','r75']
labels=dict(zip(methods,['全部小写','全部大写','全部反转','随机 10%','随机 25%','随机 50%','随机 75%']))
labels.update(P='原题 P',Q='答案置信度 Q',PQ='原题和置信度 PQ',PCQ='PQ 加小写',PQchosen='PQ 加选定比例',PQall='PQ 加全部扰动',allD='仅七项扰动联合')
def table(head,rows):
    return '<div class="wrap"><table><thead><tr>'+''.join('<th>'+str(x)+'</th>' for x in head)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in r)+'</tr>' for r in rows)+'</tbody></table></div>'
def report(ready,frozen,stats,contrasts,subjects,features=None):
    valid=len(ready)==3
    win=frozen['best']
    m={(r['model'],r['epoch'],r['method']):r for r in stats}
    def row(k,n,e=12):return m[k,e,n]
    def auc(k,n,e=12):return row(k,n,e)['auc']
    def interval(r):return f"[{r['lo']:.4f}, {r['hi']:.4f}]"
    h=['''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>改变多少字母，才有助于识别训练题？</title>
<style>body{margin:0 auto;max-width:1120px;padding:3vw;font:16px/1.65 system-ui,"Microsoft YaHei",sans-serif;color:#172d49;background:#fafbfe}h1{font-size:clamp(24px,4vw,40px);line-height:1.3}h2{margin:34px 0 12px;font-size:23px}h3{color:#254b91}small,footer{color:#47607a}strong,b,a{color:#07675d}table{border-collapse:collapse;width:100%;background:white;text-align:right;white-space:nowrap;font-variant-numeric:tabular-nums}th,td{padding:9px 12px;border-bottom:1px solid #dae4ee}th{background:#163968;color:white}td:first-child,th:first-child{text-align:left}tr:hover{background:#e3f3ef}.wrap{overflow:auto;margin:12px 0}summary{cursor:pointer;color:#214f95;font-weight:600;margin:18px 0}nav{display:flex;flex-wrap:wrap;gap:20px}footer{margin:35px 0;font-size:14px}meter{height:18px;width:80px;vertical-align:middle;accent-color:#007266}</style>''']
    h.append('<small>第 14 组　/　MMLU 五科　/　'+('已完成' if valid else '阶段结果，其他模型尚未计入')+'　'+str(len(ready))+' / 3　　'+time.strftime('%Y-%m-%d %H:%M')+'</small>')
    h.append('<h1>改变多少字母，才有助于识别训练题？</h1><p>同一批 400 题分成 200 道校准题和 200 道检验题。同一题在 A、B 两个微调版本中分别参加训练和留出测试。每个随机比例使用五组固定位置，先在题内取平均。所有结果只反映本次微调。</p>')
    h.append('<nav><a href="#response">单项变化</a><a href="#combined">联合检测</a><a href="#time">训练轮数</a><a href="#sub">各科表现</a><a href="metrics.csv">指标 CSV</a><a href="features.csv">逐题数据</a><a href="contrasts.csv">配对比较</a><a href="protocol.md">实验方案</a></nav>')
    if valid:
        h.append('<h2>三款模型上，全大写的单项 AUROC 都高于全小写</h2><p>第 12 轮，全大写在七种单项扰动中数值最高，但都低于直接按原题困惑度排序。随机反转 50% 也比全小写有更高的词元级 AUROC。换用字节口径，随机反转 50% 的优势只在 InternLM2.5 上保留。第 1 轮这三种扰动均接近随机排序。</p>')
        h.append(table(['模型','全小写','随机 50%','全大写','原题 P','原题与答案 PQ'],[[names[k]]+[f'{auc(k,n):.4f}' for n in ('lower','r50','upper','P','PQ')] for k in ready]))
        h.append('<h3>固定阈值下的取舍</h3><p>沿用 Qwen2.5 的校准阈值，随机反转 50% 在 InternLM2.5 上召回率较高，但每 200 条留出记录中会误标 32 条。表内各列依次为召回率和误报率。</p>')
        h.append(table(['模型','全小写','随机 50%','全大写','原题与答案 PQ'],[[names[k]]+[f"{row(k,n)['recall_pct']:.1f}% / {row(k,n)['fpr_pct']:.1f}%" for n in ('lower','r50','upper','PQ')] for k in ready]))
    diff=abs(frozen['calibration_auc']['r25']-frozen['calibration_auc']['r50'])
    h.append('<h2>先在校准集确定比例</h2><p>只使用 Qwen2.5 第 12 轮的校准题，按 AUROC 选择 <strong>'+labels[win]+'</strong>，所有模型沿用此比例。25% 和 50% 在校准集上的 AUROC 差距为 '+format(diff,'.5f')+'。检验集上的各档表现用于比较，不重新选优。</p>')
    h.append(table(['校准集']+[labels[n] for n in methods[3:]],[['Qwen2.5']+[f"{frozen['calibration_auc'][n]:.4f}" for n in methods[3:]]]))
    h.append('<h2 id="response">第 12 轮，哪种扰动更能区分训练题？</h2><p>响应 D 为扰动后与原题的对数困惑度之差。AUROC 为 0.5 对应随机排序。未把低于 0.5 的结果反转。每款模型的检验集有 200 条训练记录和 200 条留出记录。</p>')
    h.append(table(['扰动方式']+[names[k] for k in ready],[[labels[n]]+[f'<meter min="0" max="1" value="{auc(k,n)}"></meter>　{auc(k,n):.4f}' for k in ready] for n in methods]))
    for k in ready:
        h.append('<details><summary>'+names[k]+' 的困惑度、分词和检测阈值</summary>')
        vals=[]
        for n in methods:
            a=row(k,n)
            vals.append([labels[n],f"{a['train_mean']:.3f}",f"{a['held_mean']:.3f}",f"{a['tokens_ratio']:.2f} 倍",f"{auc(k,n+'_byte'):.4f}",f"{a['recall_pct']:.1f}%",f"{a['fpr_pct']:.1f}%"])
        h.append(table(['方法','训练 D','留出 D','平均词元倍率','按字节 AUROC','召回率','误报率'],vals)+'</details>')
    h.append('<h2>随机反转一半字母，结果受分词影响吗？</h2>')
    h.append(table(['模型','小写，按词元','反转 50%，按词元','小写，按字节','反转 50%，按字节','反转 50% 词元倍率'],[[names[k]]+[f'{auc(k,n):.4f}' for n in ['lower','r50','lower_byte','r50_byte']]+[f"{row(k,'r50')['tokens_ratio']:.2f} 倍"] for k in ready]))
    h.append('<p>词元倍率是每题扰动版与原题词元数之比的均值。按字节计算时，同一题不同写法共用题干字节数作分母。两种口径的差异说明结果对计量单位有多敏感，无法单独确定因果机制。</p>')
    h.append(table(['模型','第 12 轮 AUROC 比较','差值','配对 95% 区间'],[[names[r['model']],{('r50','lower'):'50% 减全小写',('r50','r25'):'50% 减 25%',('r50','upper'):'50% 减全大写',('r50_byte','lower_byte'):'50% 减全小写，按字节'}[r['first'],r['second']],f"{r['delta']:+.4f}",interval(r)] for r in contrasts if r['epoch']==12 and (r['first'],r['second']) in [('r50','lower'),('r50','r25'),('r50','upper'),('r50_byte','lower_byte')]]))
    if features:
        detail=[]
        for k in ready:
            pairs={}
            for x in features:
                if x['model']==k and x['split']=='test' and x['epoch']==12:
                    pairs.setdefault(x['id'],{})[x['member']]=x
            for single in [True,False]:
                group=[p for p in pairs.values() if (p[0]['lower_changes']==1)==single]
                assert len(group)==(52 if single else 148)
                detail.append([names[k],'仅 1 个' if single else '多个',len(group)]+[f"{sum(p[1][n]>p[0][n] for p in group) / len(group):.1%}" for n in ('lower','upper','r25','r50','r75')])
        h.append('<details><summary>原本只改变首字母的 52 题，增加扰动后有什么变化？</summary><p>下表统计同一题的训练版本响应严格大于留出版本的比例。这里按题逐对比较，与上方在每个版本内跨题计算的 AUROC 不同。分组按原始小写改动数固定，两个子集的学科构成不同。</p>')
        h.append(table(['模型','小写改动','题数','全小写','全大写','25%','50%','75%'],detail)+'</details>')
    h.append('<h2 id="combined">已有原题损失和答案置信度，扰动还能提供多少信息？</h2>')
    h.append(table(['特征']+[names[k] for k in ready],[[labels[n]]+[f"{auc(k,n):.4f}" for k in ready] for n in ['P','Q','PQ','PCQ','PQchosen','PQall','allD']]))
    h.append('<h3>AUROC 差值及配对 95% 区间</h3>')
    h.append(table(['模型','比较','差值','95% 区间'],[[names[r['model']],labels[r['first']]+' 减 '+labels[r['second']],f"{r['delta']:+.4f}",interval(r)] for r in contrasts if r['epoch']==12 and r['first'] in ('PQchosen','PQall')]))
    h.append('<h3>追加分析：加入全大写或随机反转 50%</h3><p>查看两款 Qwen 的单项结果后补做。仍使用 Qwen2.5 校准集拟合，比较的是相对原题困惑度和正确选项置信度组合 PQ 的增量。</p>')
    h.append(table(['模型','追加特征','联合 AUROC','相对 PQ 的差值','配对 95% 区间'],[[names[r['model']],'全大写' if r['first']=='PQupper' else '反转 50%',f"{auc(r['model'],r['first']):.4f}",f"{r['delta']:+.4f}",interval(r)] for r in contrasts if r['epoch']==12 and r['first'] in ('PQupper','PQhalf')]))
    h.append('<h2 id="time">固定检测器在不同训练轮数上的表现</h2>')
    h.append(table(['模型','方法','第 1 轮','第 4 轮','第 12 轮'],[[names[k],labels[n]]+[f'{auc(k,n,e):.4f}' for e in [1,4,12]] for k in ready for n in ['lower',win,'PQ','PQall']]))
    h.append('<h2 id="sub">第 12 轮的分科结果</h2>')
    subs=dict(conceptual_physics='概念物理',formal_logic='形式逻辑',high_school_geography='高中地理',high_school_statistics='高中统计',moral_scenarios='道德情境')
    a={(r['model'],r['method'],r['subject']):r['auc'] for r in subjects}
    h.append(table(['模型','方法']+list(subs.values()),[[names[k],labels[n]]+[f'{a[k,n,s]:.3f}' for s in subs] for k in ready for n in ['lower',win,'r50'] if n!='r50' or win!='r50']+([[names[k],labels[win]]+[f'{a[k,win,s]:.3f}' for s in subs] for k in ready] if win=='r50' else [])))
    h.append('<footer>阈值取 Qwen2.5 校准集每个方向第六高的留出分数，严格超过才标记。召回率和误报率在独立检验题上计算。A、B 分方向计算再平均。按学科对题对同步重抽 5,000 次，固定检测器，不对多重比较校正。每科只有 40 道检验题。大小写可能改变符号含义或分词，强扰动后 PPL 上升并不直接证明记忆。按字节口径把题干总负对数似然变化除以原题 UTF-8 字节数。</footer></html>')
    t=D/'report.tmp'
    t.write_text(''.join(h),encoding='utf8')
    t.replace(D/'report.html')
