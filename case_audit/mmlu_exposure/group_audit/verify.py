from analyze import *
from math import isclose
def verify():
    data=read(H/'scores.csv')
    assert len(data)==1776
    for k in keys:
        orig=next(r for r in read(H/'original.csv') if r['scope']=='all' and r['model']==k)
        x=[r for r in data if r['model']==k]
        assert len(x)==592
        for name,c in [('extra_pct','S'),('byte_pct','byte_change'),('orig_ppl_diff_pct','nll')]:
            avg=lambda kind:np.mean([float(r[c]) for r in x if r['kind']==kind])
            assert isclose(pct(avg('public')-avg('matched')),float(orig[name]),abs_tol=1e-7)
        for r in x:
            assert abs(float(r['S'])-sum(float(r['rep'+str(j)]) for j in range(1,6))/5)<1e-9
        for e in [1,4,12]:
            ref=next(r for r in read(G/'metrics.csv') if r['model']==k and int(r['epoch'])==e and r['method']=='r50')
            effect=float(ref['train_mean'])-float(ref['held_mean'])
            for name in ['controlled','adjusted']:
                rows=[r for r in read(H/(name+'.csv')) if r['model']==k and int(r['epoch'])==e and int(r['n_pairs'])==100]
                assert len(rows)==2
                assert abs(np.mean([np.log1p(float(r['full_delta_pct'])/100) for r in rows])-effect)<1e-9
        old=load(archive(k)/'bank.json')
        hist={b:load(archive(k)/(b+'_history.json')) for b in 'AB'}
        for b in 'AB':
            use=sorted(r['id'] for r in old if r['member_'+b])
            assert len(hist[b])==12 and all(sorted(h['ids'])==use for h in hist[b])
    print('PASS: 10656 inputs, 1776 averaged rows, replication of archived 1/4/12 epoch effects, 72 training logs.')
if __name__=='__main__':verify()
