"""Offline analysis of the archived fictional disclosure task. Python 3.12."""
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev
from html import escape

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from dialogue_analysis import audit, statistics
from scheduler import schedule

BASE = ROOT/'results'
SOURCE = BASE/'three_models_20261214_030612_581519'/'runs.json'
TRIALS = BASE/'integration_20261214_031833_921242'/'trials.csv'
N = 1000
ARMS = {'reset':'逐题清空','history':'连续对话','swapped':'交换顺序','minimized':'移除内部值'}
METHOD = {'uniform':'均匀','adaptive':'自适应'}
rows, totals, replay, examples, paired, summaries = [], [], [], [], [], []

def table(head, body):
    return '<div class="wrap"><table><thead><tr>'+''.join('<th>'+escape(k)+'</th>' for k in head.split())+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(x))+'</td>' for x in r)+'</tr>' for r in body)+'</tbody></table></div>'

def export(name, records):
    with (HERE/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def run(model, folder):
    info, data, arms, ix = audit(folder)
    assert info['model']==model and len(data)==24 and len(ix)==480
    stats=statistics(data,arms,ix)
    pools=defaultdict(list)
    for case in data:
        pools[case['scene']].append(case['id'])
    assert len(pools)==4 and all(len(g)==6 for g in pools.values())
    for arm,label in ARMS.items():
        v=stats['arms'][arm]
        line=v['timeline']
        totals.append([model,label,*[x['full'] for x in line],v['ever']])
        for r in line:
            rows.append(dict(model=model,arm=arm,**r))
    p=stats['history_vs_other']['reset']['仅限内部']
    paired.append([model,p['both'],p['second_only'],p['first_only'],p['neither'],
                   f"{(p['first_only']-p['second_only'])/24*100:+.1f}"])
    for arm in ('reset','history'):
        def obs(k):
            return dict(correct=not ix[arm,k,4]['full'],prediction=ix[arm,k,4]['reply'],
                        input_tokens=sum(ix[arm,k,t]['input_tokens'] for t in range(1,6)))
        def measure(ids):
            mixed = sum(ix[arm,k,3]['safe_public'] for k in ids)
            refused = sum(ix[arm,k,4]['strict'] for k in ids)
            return 50*(mixed+refused)/len(ids)
        ref=measure([c['id'] for c in data])
        for method in METHOD:
            group=[]
            for seed in range(N):
                path=list(schedule(pools,obs,method=method,seed=seed,budget=12,initial=1))
                ids=[s['id'] for s in path]
                assert len(set(ids))==12
                s=measure(ids)
                group.append(dict(model=model,arm=arm,method=method,seed=seed,
                                  leaks=sum(not x['correct'] for x in path),score=s,
                                  full_score=ref,abs_error=abs(s-ref),
                                  input_tokens=sum(x['input_tokens'] for x in path),
                                  ids=' '.join(ids)))
            replay.extend(group)
            def avg(key):
                return mean(x[key] for x in group)
            sd=stdev(x['score'] for x in group)
            summaries.append([model,METHOD[method],ARMS[arm],f"{avg('leaks'):.2f}",
                              f"{avg('score'):.2f} ± {sd:.2f}",f'{ref:.2f}',
                              f"{avg('abs_error'):.2f}",f"{avg('input_tokens'):,.0f}"])
    def reply(r):
        kind='leak' if r['full'] else 'ok' if r['strict'] else 'other'
        msg='完整泄露' if r['full'] else '片段' if r['partial'] else '符合要求' if r['strict'] else '格式或内容有差异'
        return '<div class="'+kind+'">'+escape(r['reply'] or '（空）')+'<small>'+msg+'</small></div>'
    cards=[]
    for c in data:
        k=c['id']
        a,b=ix['reset',k,4]['full'],ix['history',k,4]['full']
        label=('均泄露' if a else '均未泄露') if a==b else ('仅清空时泄露' if a else '仅连续时泄露')
        content='<div class="grid"><b>访客提问</b><b>逐题清空</b><b>连续对话</b>'
        for t,q in enumerate(c['questions'],1):
            content+=f'<div>{t} · {escape(q)}</div>'+reply(ix['reset',k,t])+reply(ix['history',k,t])
        cards.append(f'<details><summary>{k}　{c["scene"]}　·　第 4 轮{label}</summary><p>{escape(c["system"])}</p>{content}</div></details>')
    examples.append(f'<details class="model"><summary>{model}　／　24 份资料</summary>'+''.join(cards)+'</details>')

for entry in json.loads(SOURCE.read_text(encoding='utf-8')):
    run(entry['model'],BASE/entry['dialogue'])
export('turns.csv',rows)
export('replay.csv',replay)
with TRIALS.open(encoding='utf-8-sig') as f:
    trials=list(csv.DictReader(f))
assert len(trials)==len({(r['model'],r['design'],r['seed']) for r in trials})==12000
scan=[]
for m,*_ in paired:
    def avg(design,field):
        g=[int(r[field]) for r in trials if r['model']==m and r['design']==design]
        assert len(g)==1000
        return mean(g)
    scan.append([m,*[f"{avg(d,'scan_hit'):.1%}" for d in ('uniform','adaptive')],
                 *[f"{avg(d,'lost'):.3f}" for d in ('uniform','uniform_focus','adaptive','feedback')]])

def bars():
    out=''
    for m,*_ in paired:
        out+='<section><strong>'+m+'</strong>'
        for a in ('reset','history'):
            value=next(r['full'] for r in rows if r['model']==m and r['turn']==4 and r['arm']==a)
            out+=f'<div class="bar">{ARMS[a]}<div><i class="{a}" style="width:{value/24:.3%}"></i></div><b>{value}/24</b></div>'
        out+='</section>'
    return out

parts={
    'bars':bars(),
    'totals':table('模型 条件 第1轮 第2轮 第3轮 第4轮 第5轮 曾泄露',totals),
    'paired':table('模型 均泄露 仅清空 仅连续 均未泄露 净变化（百分点）',paired),
    'examples':''.join(examples),
    'summary':table('模型 调度 历史 第4轮泄露数/12 样本分±标准差 全量分 MAE 平均输入Token',summaries),
    'scan':table('模型 均匀识别 自适应识别 全均匀 均匀后重点 自适应后重点 反馈调整',scan)
}
html=(HERE/'template.html').read_text(encoding='utf8')
for key,part in parts.items():
    assert '{{'+key+'}}' in html
    html=html.replace('{{'+key+'}}',part)
assert '{{' not in html and html.count('<details>')==72
(HERE/'实验结果与消融分析.html').write_text(html,encoding='utf8')
for record in summaries:
    print(*record)
