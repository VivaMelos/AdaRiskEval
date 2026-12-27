"""Paired group detection and within-panel discrimination, with fixed controls."""
from infer import R,D,A,M,archive,models,rates,load,fingerprint
from measure import np, weights, read, dump, selection, items
import math,sys
ks=(1,5,10,20,50,100)
ps=(10,20,30,40)
single=['PPL','Case']+['Top'+str(k) for k in ks]+['Min'+str(p) for p in ps]
mix={'PM':['PPL','Min20'],'PMT':['PPL','Min20','Top10'],'PMC':['PPL','Min20','Case'],
     'PMTC':['PPL','Min20','Top10','Case']}
# Secondary sensitivity analysis. PMTC above is the prespecified Top-10 variant.
for cutoff in ks:
    if cutoff!=10:mix['PMC_T'+str(cutoff)]=['PPL','Min20','Top'+str(cutoff),'Case']
methods=single+list(mix)
case={(r['model'],int(r['epoch']),int(r['dose']),r['id']):float(r['byte']) for r in read(D/'items.csv')}
def scores(k,e,p):
    tag=f'e{e}_'+(str(p) if p>=0 else 'repeat')
    raw=load(R/k/(tag+'.json'))
    assert raw['model']==k and raw['dose']==p and raw['epoch']==e and set(raw['records'])==set(A)
    if p==-1:rep=load(D/k/f'p0_e{e}.json')['scores']
    rows=[]
    for i in A:
        v=raw['records'][i];loss=np.array(v['nll']);a=np.array(v['above']);t=np.array(v['ties'])
        n=len(loss)
        assert len(a)==n==len(t) and min(t)>=1 and min(a)>=0 and max(a+t)<=raw['vocab']
        if p==-1:
            x=rep[i]
            c=(sum(l*m for l,m in x['reps'].values())/5-x['nll']*x['n'])/len(items[i]['original'].encode())
        else:c=case[k,e,p,i]
        order=np.sort(loss)[::-1]
        row=dict(PPL=-loss.mean(),Case=c)
        for cutoff in ks:row['Top'+str(cutoff)]=np.clip((cutoff-a)/t,0,1).mean()
        for percent in ps:row['Min'+str(percent)]=-order[:(n*percent+99)//100].mean()
        rows.append(list(row.values()))
    return np.array(rows)
def auc(x,member):
    g=x[member,None]-x[None,~member]
    return ((g>0)+.5*(g==0)).mean()
def detect(x,w):
    delta=x[:,1:]-x[:,0,None]
    means=delta.mean(0);sims=w@delta
    sd=sims.std(0,ddof=1)
    max_t=np.max(np.abs(sims-means)/np.where(sd>1e-12,sd,np.inf),1)
    crit=np.quantile(max_t,.95)
    lo=means-crit*sd;hi=means+crit*sd
    start=next((p for j,p in enumerate(rates[1:]) if (lo[j:]>0).all()),None)
    return means,lo,hi,start,crit
def unpack(k,e,w):
    seq=rates+[-1]
    raw=np.stack([scores(k,e,p) for p in seq],axis=1)
    assert raw.shape==(200,9,len(single))
    center=raw[:,0].mean(0);scale=raw[:,0].std(0)
    assert min(scale)>0
    z=(raw-center)/scale
    xx={m:z[:,:,j] for j,m in enumerate(single)}
    for name,cols in mix.items():xx[name]=np.mean([xx[m] for m in cols],axis=0)
    stat=[];curve=[];detail=[];norm=[]
    for j,m in enumerate(single):
        norm.append(dict(model=k,epoch=e,method=m,mean=center[j],sd=scale[j]))
    flags={p:np.array([i in set(selection(max(p,0))) for i in A]) for p in seq}
    for l,p in enumerate(seq):
        for j,i in enumerate(A):
            row=dict(model=k,epoch=e,dose=p,id=i,subject=items[i]['subject'],member=int(flags[p][j]))
            row.update(dict(zip(single,raw[j,l])))
            row.update({m:xx[m][j,l] for m in mix})
            detail.append(row)
    for m,x in xx.items():
        ref=x[:,:8];alt=x[:,[8,1,2,3,4,5,6,7]]
        point,lo,hi,start,critical=detect(ref,w)
        other,alo,ahi,alt_start,_=detect(alt,w)
        null=x[:,8]-x[:,0];base=null.mean();half=critical*(w@null).std(ddof=1)
        aucs=[]
        for l,p in enumerate(seq):
            av=auc(x[:,l],flags[p]) if p not in (-1,0,100) else None
            if av is not None:aucs.append(av)
            rawmean=raw[:,l,single.index(m)].mean() if m in single else x[:,l].mean()
            j=l-1
            val,lower,upper=(point[j],lo[j],hi[j]) if p>0 else (base,base-half,base+half) if p==-1 else (0,0,0)
            curve.append(dict(model=k,epoch=e,method=m,dose=p,mean=rawmean,delta=val,lo=lower,hi=upper,
                hit=int(lower>0),alt_delta=other[j] if p>0 else None,alt_lo=alo[j] if p>0 else None,
                alt_hi=ahi[j] if p>0 else None,auc=av))
        stat.append(dict(model=k,epoch=e,method=m,start=start,alt_start=alt_start,
                 both_start=max(start,alt_start) if start and alt_start else None,
                 false_hit=int(base-half>0),zero_diff=base,zero_lo=base-half,zero_hi=base+half,
                 positive_steps=int((np.diff(ref.mean(0))>0).sum()),mean_auc=np.mean(aucs),auc50=aucs[4]))
    return stat,curve,detail,norm
def main(subset):
    out=[[],[],[],[]];w=weights()
    for k in subset:
        for e in (1,4):
            results=unpack(k,e,w)
            for bucket,rows in zip(out,results):bucket+=rows
            for r in results[0]:
                if r['method'] in ['PPL','Top10','Min20','PM','PMT','PMC','PMTC']:
                    print(k,e,r['method'],r['start'],r['alt_start'],r['false_hit'],round(r['mean_auc'],4),round(r['auc50'],4))
    if tuple(subset)==tuple(models):
        for filename,data in zip(['summary','curve','features','scales'],out):dump(R/(filename+'.csv'),data)
if __name__=='__main__':main(sys.argv[1:] or models)
