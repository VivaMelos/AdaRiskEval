"""Exploratory analysis on the archived 200-item matched test split, not the 8-dose panel."""
from pathlib import Path
import csv,math,json
import numpy as np
D=Path(__file__).resolve().parent
Z=D.parent
def load(p):return json.loads(p.read_bytes())
bank={x['id']:x for x in load(Z.parent.parent/'bank.json') if x['split']=='test'}
assert len(bank)==200
with (Z/'scores.csv').open(encoding='utf-8-sig') as f:
    case={(r['model'],r['tag'],r['id']):float(r['fixed']) for r in csv.DictReader(f) if r['kind']=='public'}
rows=[];mean=[]
for k in ['q25','q2','intern']:
    masks=load(Z/(k+'_masks.json'))
    rec=load(Z/k/'public.json')
    assert masks['digest']==rec['digest']
    ids=[masks['rows'][i]['id'] for i in rec['indices'] if masks['rows'][i]['rep']==0]
    assert set(ids)==set(bank) and len(ids)==200
    for e in (0,1,4,12):
        scores=[]
        for b in 'AB':
            tag=b+str(e) if e else 'base'
            values=[np.asarray(vec) for j,vec in zip(rec['indices'],rec['loss'][tag],strict=True) if masks['rows'][j]['rep']==0]
            def standard(x):
                a=np.array(x)
                return (a-a.mean())/a.std()
            p=standard([-v.mean() for v in values])
            z=standard([-np.sort(v)[-math.ceil(.2*len(v)):].mean() for v in values])
            y=np.array([bank[i]['member_'+b] for i in ids],bool)
            assert y.sum()==100
            r=dict(model=k,epoch=e,branch=b)
            c=standard([case[k,tag,i] for i in ids])
            for name,s in [('ppl',p),('mink20',z),('equal_mix',(p+z)/2),('with_case',(p+z+c)/3)]:
                diff=s[y,None]-s[~y][None,:]
                r[name]=np.mean((diff>0)+.5*(diff==0))
            scores.append([r[t] for t in ('ppl','mink20','equal_mix','with_case')])
            rows.append(r)
        a=np.mean(scores,axis=0)
        if not e:assert np.allclose(a,.5)
        mean.append(dict(model=k,epoch=e,ppl=a[0],mink20=a[1],equal_mix=a[2],with_case=a[3]))
        print(k,e,*np.round(a,4))
for name,items in [('branches',rows),('mean',mean)]:
    with (D/(name+'.csv')).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader();w.writerows(items)
