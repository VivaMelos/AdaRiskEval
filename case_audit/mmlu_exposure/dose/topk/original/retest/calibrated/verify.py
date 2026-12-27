from lock_forms import *
import math
def verify():
    bank=load(H/'bank.json');assert bank==make()
    manifest=load(H/'manifest.json')
    assert manifest['bank']==fingerprint(bank)
    assert manifest['rule']==fingerprint((H/'protocol.md').read_text(encoding='utf8'))
    metrics=read(H/'metrics.csv');details=read(H/'items.csv')
    assert len(details)==120
    chosen={}
    inputs=0
    for k in models:
        locks=load(H/f'{k}_lock.json')
        assert len(locks)==40 and fingerprint(locks)==manifest['locks'][k]
        chosen[k]={x['id']:x['candidate'] for x in locks}
        assert len(chosen[k])==40
        reviewers=[t for t in models if t!=k]
        for x in locks:assert set(x['judges'].split('+'))==set(reviewers)
        # Recompute choices from the two reviewers only, using unrotated labels.
        distances={}
        for m in reviewers:
            raw=responses(m)
            def performance(i,n):
                v=[];prob=[]
                for r in range(4):
                    scores=raw[i,n,r]['logits'];a=(orig[i]['gold']-r)%4
                    v.append(scores.index(max(scores))==a)
                    prob.append(1/sum(math.exp(t-scores[a]) for t in scores))
                return mean(v),mean(prob)
            for i in chosen[k]:
                a,b=performance(i,0)
                for j in range(1,6):
                    c,d=performance(i,j)
                    distances[i,j]=distances.get((i,j),0)+(abs(a-c)+abs(b-d))/4
        for x in locks:
            i=x['id'];j=x['candidate']
            assert abs(x['distance']-distances[i,j])<1e-8
            assert distances[i,j]-min(distances[i,l] for l in range(1,6))<1.e-8
        assert fingerprint(locks)==load(H/f'{k}_final.json')['lock']
        token=load(H/f'{k}_encoded.json')
        for stage in ('judge','final'):
            r=responses(k,stage)
            assert fingerprint(token['seq'])==load(H/f'{k}_{stage}.json')['digest']
            for (i,j,s),row in r.items():
                assert row['pred']==(s+row['logits'].index(max(row['logits'])))%4
                if stage=='final' and j:assert chosen[k][i]==j
            inputs+=len(r)
        r=responses(k,'final')
        get=lambda i,j,h:r[i,j,h]['pred']==orig[i]['gold']
        for label,num in [('flag',20),('control',20),('both',40)]:
            paper=read(H/f'{k}_{label}.csv')
            assert len(paper)==len(set(x['id'] for x in paper))==200
            assert sum(int(x['candidate'])>0 for x in paper)==num
            for x in paper:
                i=x['id'];j=int(x['candidate'])
                ref=next(b for b in bank if b['id']==i and b['candidate']==j) if j else orig[i]
                assert x['question']==ref['stem' if j else 'original'] and [x[a]for a in 'ABCD']==ref['options']
                assert x['answer']=='ABCD'[ref['gold']]
            for mode in ('primary','rotated'):
                m=next(a for a in metrics if a['model']==k and a['version']==mode and a['drop_invalid_pair']=='0')
                total=sum(mean(get(x['id'],int(x['candidate']),h) for h in range(4 if mode=='rotated' and x['id'] in chosen[k] else 1)) for x in paper)
                assert float(m[label+'_right'])==total
                assert 2*float(m['base_pct'])==sum(get(i,0,0)for i in orig) if mode=='primary' else True
                assert abs(float(m['excess'])-float(m['control_pct'])+float(m['flag_pct']))<1.e-8
    assert inputs==4320
    print('PASS: 200 candidates, 120 leave-one-model-out choices, 4320 predictions, 9 papers and 18 totals')
if __name__=='__main__':verify()
