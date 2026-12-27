"""Paired crossover accuracy, held-out membership detection and transfer checks."""
from common import *
sys.path.insert(0,str(LORA/"ablation"))
from compare import fit,predict,auc,ci,np
from statistics import mean,median
from collections import defaultdict
EPOCHS=(0,1,4,12)
BRANCHES=("A","B")
def weights(n):
    rng=np.random.default_rng(SEED)
    b=(rng.integers(0,n,(5000,5,n))+n*np.arange(5)[None,:,None]).reshape(5000,5*n)
    return np.array([np.bincount(z,minlength=5*n) for z in b],float)/(5*n)
def results(tag,bank):
    data=read(tag+".json")
    out={(r["id"],r["form"]):r for r in data}
    assert len(out)==len(data)==2*len(bank)
    for x in bank:
        for f in ("original","lower"):
            z=out[x["id"],f]
            assert z["pred"]==z["logits"].index(max(z["logits"]))
            assert math.isclose(z["ppl"],math.exp(z["nll"]))
    return out
def collect(bank):
    base=results("base",bank)
    detail=[]
    for branch in BRANCHES:
        train=sorted(r["id"] for r in bank if r["member_"+branch])
        history=read(branch+"_history.json")
        assert len(train)==200 and len(history)==12
        for h in history:assert sorted(h["ids"])==train
        for epoch in EPOCHS:
            records=results(branch+str(epoch),bank) if epoch else base
            for x in bank:
                i=x["id"]
                orig,low=records[i,"original"],records[i,"lower"]
                ref=base[i,"original"]
                detail.append(dict(id=i,subject=x["subject"],pair=x["pair"],split=x["split"],epoch=epoch,
                   branch=branch,member=x["member_"+branch],gold=x["gold"],pred=orig["pred"],
                   correct=int(orig["pred"]==x["gold"]),base_correct=int(ref["pred"]==x["gold"]),
                   low_correct=int(low["pred"]==x["gold"]),tokens=x["tokens"],ppl=orig["ppl"],base_ppl=ref["ppl"],
                   lower_ppl=low["ppl"],P=-orig["nll"],C=low["nll"]-orig["nll"],G=ref["nll"]-orig["nll"]))
    return detail
def accuracy(items):
    m,h=([r for r in items if r["member"]==i] for i in (1,0))
    acc=lambda g,k="correct":100*mean(r[k] for r in g)
    gap=acc(m)-acc(h)
    return dict(n=len(m),trained=acc(m),holdout=acc(h),gap=gap,mixed=acc(items),
        extra=gap/2,base_trained=acc(m,"base_correct"),base_holdout=acc(h,"base_correct"),
        trained_change=acc(m)-acc(m,"base_correct"),holdout_change=acc(h)-acc(h,"base_correct"),
        trained_ppl=median(x["ppl"] for x in m),holdout_ppl=median(x["ppl"] for x in h),
        trained_lower=acc(m,"low_correct"),holdout_lower=acc(h,"low_correct"))
def summarize(detail):
    table=[]
    w=weights(40)
    for e in EPOCHS:
        both=[r for r in detail if r["epoch"]==e]
        for branch in ("both","A","B"):
            items=[r for r in both if branch=="both" or r["branch"]==branch]
            for subject in ["all"]+SUBJECTS:
                sub=[x for x in items if subject=="all" or x["subject"]==subject]
                row=dict(epoch=e,branch=branch,subject=subject,**accuracy(sub),lo="",hi="",gained="",lost="")
                if branch=="both":
                    byid=defaultdict(dict)
                    for r in sub:byid[r["id"]][r["member"]]=r
                    pairs=defaultdict(list)
                    for sides in byid.values():
                        pairs[sides[0]["pair"]].append(sides[1]["correct"]-sides[0]["correct"])
                    vals=np.array([pairs[k] for k in sorted(pairs)])
                    assert vals.shape==(len(sub)//4,2)
                    row.update(gained=int((vals>0).sum()),lost=int((vals<0).sum()))
                    if subject=="all":
                        row["lo"],row["hi"]=ci(100*(w@vals.mean(1)))
                table.append(row)
    return table

def detect(detail):
    w=weights(20)
    scores=[]
    fits={}
    metrics=[]
    differences=[]
    synth=json.loads((LORA/"probability"/"fits.json").read_bytes())["q25"]["P"]
    for e in EPOCHS:
        store=defaultdict(list)
        for branch in BRANCHES:
            part=[r for r in detail if r["epoch"]==e and r["branch"]==branch]
            cal,test=[sorted([x for x in part if x["split"]==s],key=lambda r:(-r["member"],r["pair"])) for s in ("cal","test")]
            for items in (cal,test):
                assert len(items)==200 and all(a["pair"]==b["pair"] and a["member"]>b["member"] for a,b in zip(items,items[100:]))
            y=np.array([r["member"] for r in test])
            assert np.array_equal(y,[r["member"] for r in cal])
            out=[dict(id=r["id"],subject=r["subject"],pair=r["pair"],branch=branch,epoch=e,member=r["member"]) for r in test]
            for name in (["P","C"] if e==0 else ["P","C","G","synthetic","local","PC","localG"]):
                key={"synthetic":"P","local":"P","localG":"G"}.get(name,name)
                x,z=[np.array([[r[k] for k in key] for r in items]) for items in (cal,test)]
                row=dict(branch=branch,epoch=e,method=name,brier="",ece="",mean_prob="",high90="",true90="")
                if name in ["P","C","G"]:
                    v,s=x[:,0],z[:,0]
                else:
                    model=synth if name=="synthetic" else fit(x,y)
                    fits[f"{branch}-{e}-{name}"]=model
                    v,s=predict(model,x),predict(model,z)
                    p=np.exp(-np.logaddexp(0,-s))
                    bins=np.minimum(4,(p*5).astype(int))
                    ece=sum(abs(float((p-y)[bins==k].sum())) for k in range(5))/len(y)
                    row.update(brier=float(((p-y)**2).mean()),ece=ece,mean_prob=float(p.mean()),high90=int((p>=.9).sum()),true90=int(y[p>=.9].sum()))
                    for rec,prob in zip(out,p):rec[name]=float(prob)
                threshold=float(np.sort(v[100:])[::-1][5])
                tp=int((s[:100]>threshold).sum())
                fp=int((s[100:]>threshold).sum())
                area,bs=auc(s[:100],s[100:],w)
                lo,hi=ci(bs)
                row.update(auc=area,lo=lo,hi=hi,tp=tp,fp=fp,threshold=threshold)
                metrics.append(row)
                store[name].append((row,bs))
            if e:scores.extend(out)
        for name,vals in store.items():
            avg={k:("" if vals[0][0][k]=="" else mean(r[k] for r,_ in vals)) for k in ["auc","tp","fp","brier","ece","mean_prob"]}
            lo,hi=ci((vals[0][1]+vals[1][1])/2)
            metrics.append(dict(branch="both",epoch=e,method=name,lo=lo,hi=hi,high90="",true90="",threshold="",**avg))
        if e:
            for indices,label in [([0],"A"),([1],"B"),([0,1],"both")]:
                diff=np.mean([store["PC"][i][1]-store["P"][i][1] for i in indices],axis=0)
                lo,hi=ci(diff)
                point=mean(store["PC"][i][0]["auc"]-store["P"][i][0]["auc"] for i in indices)
                differences.append(dict(epoch=e,branch=label,pc_minus_p=point,lo=lo,hi=hi))
    dump("auc_difference.csv",differences)
    return metrics,fits,scores
def main():
    bank=read("bank.json")
    assert read("run.json")["bank"]==fingerprint(bank)
    detail=collect(bank)
    table=summarize(detail)
    metrics,fits,scores=detect(detail)
    for path,a in [("trials",detail),("accuracy",table),("detection",metrics),("probabilities",scores)]:dump(path+".csv",a)
    save("fits.json",fits)
    save("summary.json",dict(accuracy=table,detectors=metrics))
    for x in table:
        if x["branch"]=="both" and (x["subject"]=="all" or x["epoch"]==12):
            print(x["epoch"],x["subject"],*[round(x[k],3) if x[k]!="" else "" for k in ("trained","holdout","gap","mixed","lo","hi","gained","lost")])
    for x in metrics:
        if x["branch"]=="both" and x["epoch"]==12:print(x)
if __name__=="__main__":main()
