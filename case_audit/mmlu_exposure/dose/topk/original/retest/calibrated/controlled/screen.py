"""PMC4 selection. Training assignments are read only after selection."""
from infer import L,H,M,R,archive,models,orig,load,save,fingerprint,prompts
from lock_forms import read,dump,build,O
from collections import defaultdict
from statistics import mean
import math
B=M/'group_audit/boundary'
epochs=(1,4,12)
ids=sorted(orig)
pool={x['id'] for x in load(H/'bank.json')}
subject={i:orig[i]['subject'] for i in ids}
subjects=sorted(set(subject.values()))
pairs=defaultdict(list)
for i in ids:pairs[orig[i]['pair']].append(i)
assert len(pairs)==100 and len(pool)==40 and all(len(a)==2 and (a[0] in pool)==(a[1] in pool) for a in pairs.values())
assert all(sum(i in pool and subject[i]==s for i in ids)==8 for s in subjects)
def training(k):
    for b in 'AB':
        expected={r['id'] for r in load(archive(k)/'bank.json') if r['member_'+b]}
        log=load(archive(k)/f'{b}_history.json')
        assert len(log)==12 and len(expected)==200
        for ep,row in enumerate(log,1):
            assert row['epoch']==ep and len(row['ids'])==200 and set(row['ids'])==expected
        assert expected.intersection(ids)=={i for i in ids if orig[i]['member_'+b]}
    assert all(sum(orig[i]['member_'+b] for i in a)==1 for a in pairs.values() for b in 'AB')
    assert all(orig[i]['member_A']+orig[i]['member_B']==1 for i in ids)
def screen(k):
    table=load(B/f'{k}_masks.json')
    chunk=load(B/k/'public.json')
    assert table['digest']==chunk['digest']==fingerprint(table['rows'])
    assert table['revision']==load(archive(k)/'run.json')['revision']
    case={(r['branch']+r['epoch'],r['id']):float(r['r50_byte']) for r in read(M/'case_grid5/features.csv') if r['model']==k and r['split']=='test'}
    assert case=={(r['tag'],r['id']):float(r['old_byte']) for r in read(B/'scores.csv') if r['model']==k and r['kind']=='public' and r['tag']!='base'}
    scales={r['method']:(float(r['mean']),float(r['sd'])) for r in read(O.parent/'scales.csv') if r['model']==k and r['epoch']=='4'}
    out=[]
    for epoch in epochs:
        for b in 'AB':
            tag=b+str(epoch)
            byid={}
            for idx,v in zip(chunk['indices'],chunk['loss'][tag],strict=True):
                row=table['rows'][idx]
                if row['rep']!=0:continue
                i=row['id']
                assert row['kind']=='public' and i not in byid and len(v)==row['n'] and min(v)>=0
                raw=dict(PPL=-mean(v),Min20=-mean(sorted(v,reverse=True)[:math.ceil(len(v)/5)]),Case=case[tag,i])
                score=mean((val-scales[m][0])/scales[m][1] for m,val in raw.items())
                assert math.isfinite(score)
                byid[i]=dict(model=k,epoch=epoch,branch=b,id=i,subject=subject[i],pair=orig[i]['pair'],**raw,PMC4=score,
                       eligible=int(i in pool),pick40=0,pick200=0)
            assert sorted(byid)==ids
            rank=lambda i:(-byid[i]['PMC4'],i)
            for a in pairs.values():
                if a[0] in pool:byid[min(a,key=rank)]['pick40']=1
            for s in subjects:
                for i in sorted([j for j in ids if subject[j]==s],key=rank)[:4]:byid[i]['pick200']=1
            for name in ('pick40','pick200'):assert sum(r[name] for r in byid.values())==20
            out.extend(byid[i] for i in ids)
    return out
def main():
    records=[]
    for k in models:
        locked=load(H/f'{k}_lock.json')
        assert fingerprint(locked)==load(H/'manifest.json')['locks'][k] and locked==build(k)[0]
        rows=screen(k)
        training(k)
        for row in rows:
            row['trained']=orig[row['id']]['member_'+row['branch']]
        for e in epochs:
            print(k,e,*[sum(r['trained']*r[p] for r in rows if r['epoch']==e) for p in ('pick40','pick200')])
        records.extend(rows)
    dump(L/'screen.csv',records)
if __name__=='__main__':main()
