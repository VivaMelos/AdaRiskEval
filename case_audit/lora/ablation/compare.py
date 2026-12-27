"""Controlled ablation for the archived 7B LoRA run. Run with Python and NumPy."""
import os,sys,math,json,csv
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent))
from analysis_lora import np,read,build,getrows,auc,ci,EPOCHS,SEED
METHODS=("P","C","S","PC","PS","CS","PCS","D","PCSD")
BUDGETS=(1,5,10)
def dump(file,rows):
    with (ROOT/file).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def save(file,obj):
    (ROOT/file).write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
def features(rows):
    return np.array([[r["low_ppl"],math.log(r["ratio"]),
        .5*(math.log(r["rewrite1_ppl"])+math.log(r["rewrite2_ppl"]))+r["low_ppl"],r["drop"]] for r in rows],float)

def fit(x,y):
    mu=x.mean(axis=0)
    sd=x.std(axis=0)
    sd[sd<1e-12]=1
    a=np.column_stack([np.ones(len(y)),(x-mu)/sd])
    theta=np.zeros(a.shape[1])
    penalty=np.eye(len(theta))
    penalty[0,0]=0.
    for _ in range(100):
        prob=1/(1+np.exp(-(a@theta)))
        grad=a.T@(prob-y)+penalty@theta
        if abs(grad).max()<1e-9:break
        hess=(a.T*(prob*(1-prob)))@a+penalty
        theta-=np.linalg.solve(hess,grad)
    else:raise ArithmeticError("Did not converge")
    return dict(mean=mu.tolist(),sd=sd.tolist(),intercept=float(theta[0]),coef=theta[1:].tolist())

def predict(model,x):
    return (x-model["mean"])/model["sd"]@model["coef"]+model["intercept"]

def detector(cal,test,name):
    cols=["PCSD".index(k) for k in name]
    x,z=features(cal)[:,cols],features(test)[:,cols]
    if len(cols)==1:return x[:,0],z[:,0],{}
    fold=np.array([r["pair"]%10 for r in cal])
    y=np.array([r["member"] for r in cal])
    oof=np.full(len(y),np.nan)
    for k in range(5):
        mask=fold==k
        assert mask.sum()==40 and y[mask].sum()==20
        oof[mask]=predict(fit(x[~mask],y[~mask]),x[mask])
    assert np.isfinite(oof).all()
    model=fit(x,y)
    return oof,predict(model,z),model

def boot_weights():
    rng=np.random.default_rng(SEED)
    samples=(rng.integers(0,5,(5000,20,5))+5*np.arange(20)[None,:,None]).reshape(5000,100)
    return np.array([np.bincount(v,minlength=100) for v in samples],dtype=float)/100

def split(rows,part):
    out=sorted([r for r in rows if r["split"]==part],key=lambda r:(-r["member"],r["pair"]))
    assert len(out)==200
    for a,b in zip(out[:100],out[100:]):
        assert a["member"]==1 and b["member"]==0 and a["pair"]==b["pair"]
    assert all(len({(r["task"],r["template"]) for r in out[i:i+5]})==1 for i in range(0,100,5))
    return out

def roc(scores):
    path=[[0,0]]
    tp=fp=0
    for t in np.unique(scores)[::-1]:
        tp+=int((scores[:100]==t).sum())
        fp+=int((scores[100:]==t).sum())
        path.append([fp,tp])
    return path

def counts(s,cut):
    return int((s[:100]>cut).sum()),int((s[100:]>cut).sum())

def simulate(test,v,n):
    chosen=sorted(range(200),key=lambda i:(-v[i],test[i]["id"]))[:n]
    score=[r["rewrite"] if i in chosen else r["original"] for i,r in enumerate(test)]
    m,h=sum(score[:100]),sum(score[100:])
    return dict(rewritten=n,train_hits=sum(i<100 for i in chosen),train_pct=m,holdout_pct=h,gap_pp=m-h)

def analyze():
    bank=read("bank.json")
    assert bank==build()
    w=boot_weights()
    summary=[]
    thresholds=[]
    detail=[]
    swaps=[]
    coefficients={}
    curves={}
    old=[]
    start={}
    for epoch in EPOCHS:
        rows=getrows(bank,epoch,start)
        if not epoch:start={x["id"]:x for x in rows}
        cal,test=split(rows,"cal"),split(rows,"test")
        assert not ({x["pair"] for x in cal}&{x["pair"] for x in test})
        assert len({x["id"] for x in cal+test})==400
        entry=[{k:r[k] for k in ["epoch","id","pair","task","template","member","split"]} for r in cal+test]
        curves[epoch]={}
        coefficients[epoch]={}
        for method in METHODS:
            oof,v,model=detector(cal,test,method)
            if model:coefficients[epoch][method]=model
            for item,score in zip(entry,np.r_[oof,v]):item[method]=float(score)
            path=curves[epoch][method]=roc(v)
            area,bs=auc(v[:100],v[100:],w)
            if method=="P":baseline,ref=area,bs
            lo,hi=ci(bs)
            dl,dh=ci(bs-ref)
            item=dict(epoch=epoch,method=method,auc=area,lo=lo,hi=hi,delta=area-baseline,delta_lo=dl,delta_hi=dh)
            for b in BUDGETS:
                cut=float(np.sort(oof[100:])[::-1][b])
                tp,fp=counts(v,cut)
                best=max(y for x,y in path if x<=b)
                thresholds.append(dict(epoch=epoch,method=method,budget=b,threshold=cut,
                        cal_fp=counts(oof,cut)[1],test_tp=tp,test_fp=fp,roc_tp=best))
                if b==5:item.update(tp=tp,fp=fp,roc5=best)
            if "D" not in method:
                swaps.append(dict(epoch=epoch,method=method,**simulate(test,v,20)))
            summary.append(item)
        detail.extend(entry)
        for b,name in [(0,"none"),(200,"all")]:
            swaps.append(dict(epoch=epoch,method=name,**simulate(test,np.zeros(200),b)))
        cut1=sorted(r["original_ppl"] for r in cal[100:])[4]
        cut2=sorted(r["ratio"] for r in cal[100:])[94]
        for k,cond in [("P",lambda r:r["original_ppl"]<cut1),("C",lambda r:r["ratio"]>cut2),
                       ("joint",lambda r:r["original_ppl"]<cut1 and r["ratio"]>cut2)]:
            old.append(dict(epoch=epoch,method=k,original_tp=sum(map(cond,test[:100])),original_fp=sum(map(cond,test[100:]))))
    for fn,d in [("summary",summary),("thresholds",thresholds),("scores",detail),("rewrite",swaps),("previous",old)]:
        dump(fn+".csv",d)
    save("fits.json",coefficients)
    save("results.json",dict(summary=summary,thresholds=thresholds,curves=curves,rewrite=swaps))
    for r in summary[-len(METHODS):]:
        print(r["method"],*(round(v,4) for v in list(r.values())[2:]))
if __name__=="__main__":analyze()
