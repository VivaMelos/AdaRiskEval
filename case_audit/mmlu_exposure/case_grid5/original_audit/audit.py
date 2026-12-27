"""Apply the frozen, branch-specific detectors to the unadapted checkpoints.
No membership probabilities are estimated from these scores.
"""
from infer_base import *
import math,statistics,csv
detectors=load(D/'detectors.json')
assert detectors['best']=='r65'
names=['PQupper','PQchosen','PCQ','PQ','upper','r65','lower']
def scores(feat,name):
    values={}
    for branch in 'AB':
        model=detectors['models'][name][branch]
        fit=model['fit']
        a=[feat[c] for c in model['cols']]
        if fit:
            s=fit['intercept']+sum((v-u)*w/d for v,u,w,d in zip(a,fit['mean'],fit['coef'],fit['sd']))
        else:s=a[0]
        values.update({branch+'_score':s,branch+'_cut':model['cut'],branch+'_flag':int(s>model['cut'])})
    values['either']=int(bool(values['A_flag'] or values['B_flag']))
    values['both']=values['A_flag']*values['B_flag']
    return values
def check(k):
    # Replay the same decision rule on known, controlled examples to verify both branches.
    with (D/'features.csv').open(encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r['model']==k and r['split']=='test' and r['epoch'] in ('12','1')]
    with (D/'metrics.csv').open(encoding='utf-8-sig') as f:
        ref={(r['epoch'],r['method']):r for r in csv.DictReader(f) if r['model']==k}
    for epoch in ('12','1'):
        part=[r for r in rows if r['epoch']==epoch]
        assert len(part)==400
        for name in names:
            counts=[0,0]
            for r in part:
                feat={a:float(r[a]) for a in ['P','Q','lower','upper','r65']}
                res=scores(feat,name)
                counts[int(r['member'])]+=res[r['branch']+'_flag']
            assert counts==[2*float(ref[epoch,name][metric]) for metric in ['fpr_pct','recall_pct']]
def run(k):
    check(k)
    folder=HERE/k
    table=load(D/(k+'_tokens.json'))
    assert load(folder/'done.json')['digest']==table['digest']==fingerprint(table['rows'])
    assert load(folder/'chunk00.json')['checks']['passed']
    bank=load(archive(k)/'bank.json')
    assert len(bank)==400 and fingerprint(bank)==table['bank']
    old={(r['id'],r['form']):r for r in load(archive(k)/'base.json')}
    new={}
    for chunk in sorted(folder.glob('chunk*.json')):
        if chunk.stem=='chunk00':continue
        d=load(chunk)
        assert d['digest']==table['digest']
        for i,v in zip(d['ids'],d['scores']['base']):
            t=table['rows'][i]
            key=(t['i'],t['form'],t['rep'])
            assert key not in new and math.isfinite(v)
            new[key]=v
    assert len(new)==2400
    results=[]
    for i,x in enumerate(bank):
        a=old[x['id'],'original']
        z=a['logits']
        q=1/sum(math.exp(v-z[x['gold']]) for v in z)
        feat=dict(P=-a['nll'],Q=q,lower=old[x['id'],'lower']['nll']-a['nll'],
                  upper=new[i,'upper',0]-a['nll'],r65=statistics.mean(new[i,'r65',r] for r in range(1,6))-a['nll'])
        for n in names:
            results.append(dict(model=k,id=x['id'],split=x['split'],subject=x['subject'],method=n,
                                ppl=a['ppl'],correct=int(a['pred']==x['gold']),**feat,**scores(feat,n)))
    return results
def write(filename,rows):
    with (HERE/filename).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def main():
    detail=[];summary=[]
    for k in keys:
        if not (HERE/k/'done.json').exists():continue
        data=run(k)
        detail.extend(data)
        for split in ['test','cal','all']:
            for name in names:
                rows=[r for r in data if (r['split']==split or split=='all') and r['method']==name]
                assert len(rows)==(400 if split=='all' else 200)
                entry=dict(model=k,split=split,method=name,n=len(rows),**{t:sum(r[t] for r in rows) for t in ['A_flag','B_flag','either','both']})
                summary.append(entry)
                if split=='test':print(k,name,entry['either'],entry['both'])
        for r in data:
            if r['method'] in names[:4] and r['either']:print('review',r['split'],r['id'],r['method'],r['A_flag'],r['B_flag'])
    if len(detail)==3*400*len(names):
        write('scores.csv',detail)
        write('summary.csv',summary)
        write('flagged.csv',[r for r in detail if r['either']])
if __name__=='__main__':main()
