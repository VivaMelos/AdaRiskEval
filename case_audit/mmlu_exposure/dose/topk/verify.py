from compare import R,A,D,archive,models,rates,read,load,fingerprint,methods,ks,ps,selection,mix
from statistics import mean
import math
rows=read(R/'features.csv')
curves=read(R/'curve.csv')
s=read(R/'summary.csv')
assert (len(rows),len(curves),len(s))==(10800,6*len(methods)*9,6*len(methods))
all_features={(v['model'],int(v['epoch']),int(v['dose']),v['id']):v for v in rows}
assert len(all_features)==len(rows)
def eq(a,b):assert math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-8),(a,b)
count=checked=0
for k in models:
    t=load(archive(k)/'tokens.json')
    q={r['id']:r['ids'][:r['end']] for r in t['samples'] if r['form']=='original' and r['id'] in A}
    for file in (R/k).glob('e*.json'):
        raw=load(file);e=raw['epoch'];p=raw['dose']
        assert fingerprint(q)==raw['digest'] and raw['revision']==t['revision']
        checked+=raw['topk_checks']
        members=set(selection(max(0,p)))
        for i,x in raw['records'].items():
            a=all_features[k,e,p,i]; n=len(x['nll'])
            assert int(a['member'])==(i in members)
            assert n==len(q[i])-len(t['prefix'])
            count+=n
            eq(a['PPL'],-mean(x['nll']))
            last=0
            for cutoff in ks:
                y=mean(max(0,min(cutoff-b,c))/c for b,c in zip(x['above'],x['ties'],strict=True))
                eq(a['Top'+str(cutoff)],y)
                assert y>=last;last=y
            for z in ps:eq(a['Min'+str(z)],-mean(sorted(x['nll'])[-math.ceil(n*z/100):]))
    for e in [1,4]:
        norm={t['method']:(float(t['mean']),float(t['sd'])) for t in read(R/'scales.csv') if t['model']==k and int(t['epoch'])==e}
        for p in rates+[-1]:
            group=[all_features[k,e,p,i] for i in A]
            for a in group:
                for name,cols in mix.items():
                    eq(a[name],mean((float(a[m])-norm[m][0])/norm[m][1] for m in cols))
            if p==50:
                for m in methods:
                    pos=[float(a[m]) for a in group if int(a['member'])]
                    neg=[float(a[m]) for a in group if not int(a['member'])]
                    target=next(r for r in s if r['model']==k and int(r['epoch'])==e and r['method']==m)
                    eq(target['auc50'],sum((x>y)+.5*(x==y) for x in pos for y in neg)/10000)
for item in s:
    r={int(v['dose']):v for v in curves if all(v[t]==item[t] for t in ('model','epoch','method'))}
    for col,key in [('lo','start'),('alt_lo','alt_start')]:
        first=next((str(p) for p in rates[1:] if min(float(r[u][col]) for u in rates if u>=p)>0),'')
        assert item[key]==first
    assert int(item['false_hit'])==int(float(r[-1]['lo'])>0)
    assert item['both_start']==(str(max(int(item['start']),int(item['alt_start']))) if item['start'] and item['alt_start'] else '')
print('Verified',count,'token predictions,',checked,'direct rank checks per K,',len(rows),'questions and',len(s),'method summaries')
