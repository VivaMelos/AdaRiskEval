"""Check held-out groups under known exposure. Requires controlled assignments."""
from evaluate import (setup,indices,weights,ci,np,models,modeldir,load,data,read,dump,D,G)
from collections import defaultdict

def validate():
    scores=defaultdict(lambda: [[],[]])
    for r in read(D/'predictions.csv'):
        m=int(r['member']);b=r['branch'];i=r['id'];s=float(r['score'])
        assert data[i]['member_'+b]==m and data[i]['split']=='test'
        assert int(r['flag'])==int(s>float(r['cut']))
        scores[r['model'],r['epoch'],r['method'],b][m].append((s,int(r['flag'])))
    n=0
    for r in read(D/'metrics.csv'):
        a=t=f=0
        for b in 'AB':
            neg,pos=scores[r['model'],r['epoch'],r['method'],b]
            assert len(neg)==len(pos)==100
            a+=sum((x>y)+.5*(x==y) for x,_ in pos for y,_ in neg)/20000
            t+=sum(v for _,v in pos)
            f+=sum(v for _,v in neg)
        assert abs(a-float(r['auc']))<1e-10 and t==int(r['hits']) and f==int(r['false_hits'])
        n+=400
    assert n==21600
    print('Rechecked scores, labels, counts and AUROC for',n,'records')

def grouped():
    validate()
    out=setup()
    w=weights(20)
    rows=[];half=[]
    for k in models:
        for b in 'AB':
            exposure=load(modeldir(k)/(b+'_history.json'))
            ids=sorted(i for i in data if data[i]['member_'+b])
            for h in exposure[:4]:
                assert sorted(h['ids'])==ids and len(ids)==200
        for e in [1,4]:
            for c in ['d_P','d_upper','d_lower','d_r65','d_odds']:
                sides={}
                for b in 'AB':
                    test=indices('test',b)
                    values=np.array([out[k,e,b,i][c] for i in test])
                    sides[b]=values[:100]-values[100:]
                # Each matched pair contributes the mean of its two within-question effects.
                sides['AB']=(sides['A']+sides['B'])/2
                a=indices('test','A')
                assert a[100:]+a[:100]==indices('test','B')
                direct=np.array([out[k,e,'AB'[data[i]['member_B']],i][c]-
                                 out[k,e,'AB'[data[i]['member_A']],i][c] for i in a])
                assert np.allclose(sides['AB'],direct.reshape(2,100).mean(0))
                for b,v in sides.items():
                    lo,hi=ci(w@v)
                    m=float(v.mean())
                    row=dict(model=k,epoch=e,metric=c,branch=b,mean=m,lo=lo,hi=hi)
                    if c=='d_P':
                        for key,value in zip(('ppl_drop_pct','drop_lo','drop_hi'),(m,lo,hi)):
                            row[key]=-100*np.expm1(-value)
                    if b=='AB':
                        row['positive']=int((direct>0).sum())
                        row['ties']=int((direct==0).sum())
                    rows.append(row)
                    if b=='AB' or c=='d_P':
                        print(k,e,c,b,*(round(f,6) for f in (m,lo,hi)),row.get('positive',''))
            # No unadapted 50% measurement is required for this same-item comparison.
            values,t,f,area=case50(out,k,e,a)
            diffs=values.reshape(2,100).mean(0)
            lo,hi=ci(w@diffs)
            raw=next(r for r in rows if r['model']==k and r['epoch']==e and r['metric']=='d_P' and r['branch']=='AB')
            half.append(dict(model=k,epoch=e,auc=area,hits=t,false_hits=f,recall=t/2,fpr=f/2,
                ratio_extra_pct=100*np.expm1(values.mean()),lo=100*np.expm1(lo),hi=100*np.expm1(hi),
                higher_in_trained=int((values>0).sum()),n=200,original_ppl_drop_pct=raw['ppl_drop_pct']))
            rows.append(dict(model=k,epoch=e,metric='r50',branch='AB',mean=values.mean(),lo=lo,hi=hi,
                             positive=int((values>0).sum()),ties=int((values==0).sum())))
            print('50%',k,e,*(round(100*np.expm1(v),4) for v in (values.mean(),lo,hi)),rows[-1]['positive'])
    dump('group_effect.csv',[{s:r.get(s,'') for s in list(rows[2])} for r in rows])
    dump('half.csv',half)

def case50(out,k,e,ids):
    z={};cal={'A':[],'B':[]};scores={'A':[[],[]],'B':[[],[]]}
    for r in read(G/'features.csv'):
        if r['model']==k and int(r['epoch'])==e:
            i,b=r['id'],r['branch']
            assert out[k,e,b,i]['P']==float(r['P'])
            m=int(r['member']);v=float(r['r50'])
            if r['split']=='test':
                z[i,m]=v
                scores[b][m].append(v)
            elif not m:cal[b].append(v)
    assert len(z)==400
    t=f=0;area=0.
    for b in 'AB':
        neg,pos=scores[b]
        assert len(cal[b])==len(neg)==len(pos)==100
        cut=sorted(cal[b])[-6]
        t+=sum(v>cut for v in pos)
        f+=sum(v>cut for v in neg)
        area+=sum((x>y)+.5*(x==y) for x in pos for y in neg)/20000
    ref=next(r for r in read(G/'metrics.csv') if r['method']=='r50' and r['model']==k and int(r['epoch'])==e)
    effect=np.array([z[i,1]-z[i,0] for i in ids])
    assert abs(area-float(ref['auc']))<1e-10
    assert abs(effect.mean()-float(ref['train_mean'])+float(ref['held_mean']))<1e-10
    return effect,t,f,area

if __name__=='__main__':
    grouped()
