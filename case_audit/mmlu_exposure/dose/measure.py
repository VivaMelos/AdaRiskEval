"""Measure nested training on the same 200 items. Split by model and epoch."""
from plan import *
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
from functools import lru_cache
metrics=['byte','token','familiarity','accuracy']
@lru_cache(None)
def grid():
    return {(r['model'],int(r['epoch']),r['branch'],r['id']):r for r in read(M/'case_grid5/features.csv')
            if r['id'] in set(A) and r['epoch'] in ['1','4','12']}
@lru_cache(None)
def lens(k):
    t=load(M/'case_sweep'/(k+'_tokens.json'))
    assert fingerprint(t['rows'])==t['digest']
    b=load(archive(k)/'bank.json')
    assert t['bank']==fingerprint(b)
    return {(b[x['i']]['id'],x['rep']):x['n'] for x in t['rows'] if x['form'] in ('r50','original')}
def values(k,e,p,second=False):
    assert not second or p==0
    archival=p in (0,100) and not second
    if archival:
        b='A' if p else 'B'
        saved=load(archive(k)/(b+'_history.json'))
        assert list(order(p))==[t['ids'] for t in saved[:4]]
        raw={r['id']:r for r in load(archive(k)/(b+str(e)+'.json')) if r['form']=='original'}
    else:
        saved=load(D/k/f'p{p}_history.json')
        assert [t['ids'] for t in saved[:e]]==list(order(p,400722 if second else 400712))[:e]
        rec=load(D/k/f'p{p}_e{e}.json')
        if second:assert rec['shuffle_seed']==400722 and rec['init_seed']==721913
        assert rec['model']==k and rec['epoch']==e and rec['dose']==p
        assert rec['bank']==fingerprint(load(archive(k)/'bank.json'))
        assert rec['revision']==load(archive(k)/'run.json')['revision']
        assert rec['order_hash']==fingerprint(saved[e-1]['ids'])
        raw=rec['scores']
        assert set(raw)==set(A)
    out=[]
    for i in A:
        x=raw[i]
        if archival:
            row=grid()[k,e,b,i]
            assert float(row['P'])==-x['nll']
            byte=float(row['r50_byte']);token=float(row['r50'])
        else:
            r=x['reps'];assert set(r)==set('12345')
            assert x['n']==lens(k)[i,0] and all(n==lens(k)[i,int(j)] for j,(l,n) in r.items())
            byte=(sum(l*n for l,n in r.values())/5-x['nll']*x['n'])/len(items[i]['original'].encode())
            token=sum(l for l,n in r.values())/5-x['nll']
        out.append([byte,token,-x['nll'],float(np.argmax(x['logits'])==items[i]['gold'])])
    assert np.isfinite(out).all()
    return np.array(out)
def weights():
    g=np.random.default_rng(42095);w=np.zeros((10000,200))
    for s in subjects:
        ix=[j for j,i in enumerate(A) if items[i]['subject']==s]
        w[:,ix]=g.multinomial(40,np.ones(40)/40,10000)
    return w/200
def pct(m,x):
    if m=='accuracy':return 100*x
    return 100*np.expm1(x)
def intervals(sims,point):
    sd=sims.std(0,ddof=1)
    z=np.abs(sims-point)/np.where(sd>1e-12,sd,np.inf)
    cutoff=np.quantile(z.max(axis=1),.95)
    return point-cutoff*sd,point+cutoff*sd
def negative_zero(x):
    # stratified random null panels of 100 vs 100, Welch-style standard errors
    g=np.random.default_rng(70126)
    diffs=[];var=[]
    for s in subjects:
        v=x[[j for j,i in enumerate(A) if items[i]['subject']==s]]
        z=v[np.argsort(g.random((10000,40)),1)]
        a,b=z[:,:20],z[:,20:]
        diffs.append(a.mean(1)-b.mean(1))
        var.append((a.var(1,ddof=1)+b.var(1,ddof=1))/20)
    return 100*np.mean(np.sum(diffs,0)>1.645*np.sqrt(np.sum(var,0)))
def rank_corr(x):
    a=np.argsort(np.argsort(x))
    assert len(set(x))==len(x)
    return np.corrcoef(a,np.arange(len(x)))[0,1]
def sensitivity(k,e,w,scores):
    result=[]
    second=values(k,e,0,True)
    for j,m in enumerate(metrics):
        y=np.stack([scores[p][:,j] for p in rates],1)
        z=y[:,1:]-y[:,0:1]
        pt=z.mean(0);boot=w@z
        std=boot.std(0,ddof=1)
        c=np.quantile((np.abs(boot-pt)/np.where(std>1e-12,std,np.inf)).max(1),.95)
        placebo=second[:,j]-y[:,0]
        h=c*np.std(w@placebo,ddof=1)
        # Use the fresh negative control as the alternate baseline.
        alt=y[:,1:]-second[:,j,None]
        low,high=intervals(w@alt,alt.mean(0))
        start=next((p for t,p in enumerate(rates[1:]) if (low[t:]>0).all()),None)
        result.append(dict(model=k,epoch=e,metric=m,placebo=pct(m,placebo.mean()),lo=pct(m,placebo.mean()-h),
                           hi=pct(m,placebo.mean()+h),false_trigger=int(placebo.mean()>h),alt_start=start))
    return result
def estimate(k,e,w,bydose):
    z=np.stack([bydose[p] for p in rates],axis=1)
    d=z-z[:,0:1,:]
    curve=[];summary=[];parts=[];detail=[]
    for ix,p in enumerate(rates):
        covered=np.array([i in selection(p) for i in A])
        for j,i in enumerate(A):
            detail.append(dict(model=k,epoch=e,dose=p,id=i,subject=items[i]['subject'],pair=items[i]['pair'],
                             member=int(covered[j]),**dict(zip(metrics,z[j,ix]))))
        for member,mask in [('trained',covered),('held',~covered)]:
            if not np.any(mask):continue
            y=d[mask,ix,0];avg=y.mean()
            counts=set(sum(1 for t,i in enumerate(A) if items[i]['subject']==s and mask[t]) for s in subjects)
            assert len(counts)==1
            sim=[]
            g=np.random.default_rng(8021)
            for s in subjects:
                v=d[[j for j,i in enumerate(A) if items[i]['subject']==s and mask[j]],ix,0]
                sim.append(v[g.integers(len(v),size=(10000,len(v)))].mean(1))
            lo,hi=np.percentile(np.mean(sim,0),[2.5,97.5])
            parts.append(dict(model=k,epoch=e,dose=p,part=member,n=len(y),log_diff=avg,effect_pct=pct('byte',avg),
                              lo=pct('byte',lo),hi=pct('byte',hi)))
    for j,m in enumerate(metrics):
        delta=d[:,:,j];point=delta.mean(0);sims=w@delta
        low,high=intervals(sims,point);step=np.diff(point)
        pointlo,pointhi=np.percentile(sims,[2.5,97.5],axis=0)
        start=next((p for t,p in enumerate(rates) if p>0 and np.all(low[t:]>0)),None)
        for t,p in enumerate(rates):
            curve.append(dict(model=k,epoch=e,metric=m,dose=p,n_trained=2*p,mean=z[:,t,j].mean(),diff=point[t],
                effect=pct(m,point[t]),lo=pct(m,low[t]),hi=pct(m,high[t]),marginal_lo=pct(m,pointlo[t]),
                marginal_hi=pct(m,pointhi[t]),hit=int(low[t]>0),step=None if not t else pct(m,step[t-1])))
        summary.append(dict(model=k,epoch=e,metric=m,start=start,positive_steps=int(np.sum(step>0)),
            spearman=rank_corr(point) if m!='accuracy' else '',end=pct(m,point[-1]),
            null_split_pct=negative_zero(z[:,0,j]) if m=='byte' else ''))
    return curve,summary,parts,detail
def main(models_to_use):
    w=weights();out=[[],[],[],[]];checks=[]
    for k in models_to_use:
        for e in [1,4]:
            scores={p:values(k,e,p) for p in rates}
            c,s,u,t=estimate(k,e,w,scores)
            if (D/k/'p0_e4.json').exists():checks.extend(sensitivity(k,e,w,scores))
            for a,b in zip(out,[c,s,u,t]):a.extend(b)
            print(k,e,[(r['dose'],round(r['effect'],3),r['hit']) for r in c[:8]],s[0],flush=True)
    if tuple(models_to_use)==tuple(models):
        for name,rows in zip(['curve','summary','parts','items'],out):dump(D/(name+'.csv'),rows)
        if len(checks)==24:dump(D/'placebo.csv',checks)
if __name__=='__main__':main(sys.argv[1:] or models)
