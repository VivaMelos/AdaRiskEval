"""Paired analysis of the fixed checkpoints. Runs without CUDA."""
import os
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import csv,math
from make_data import HERE,read,save,build,fingerprint,SEED
from statistics import mean,median
EPOCHS=(0,1,4,12)
FORMS=("original","lower","rewrite1","rewrite2")
SCORES=("ratio","low_ppl","ratio_change","loss_gain")
def dump(name,data):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as file:
        w=csv.DictWriter(file,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
def getrows(bank,epoch,base):
    raw=read(f"epoch{epoch}.json")
    assert raw["bank"]==fingerprint(bank) and raw["epoch"]==epoch
    byid={(r["id"],r["form"]):r for r in raw["results"]}
    assert len(byid)==len(raw["results"])==1600
    rows=[]
    for x in bank:
        row={k:x[k] for k in ["id","task","template","pair","split","member","gold"]}
        row["epoch"]=epoch
        for form in FORMS:
            rec=byid[x["id"],form]
            assert rec["pred"]==rec["logits"].index(max(rec["logits"]))
            row[form+"_ppl"]=rec["ppl"]
            row[form+"_pred"]=rec["pred"]
            row[form]=int(rec["pred"]==x["gold"])
        row["rewrite"]=(row["rewrite1"]+row["rewrite2"])/2
        row["drop"]=row["original"]-row["rewrite"]
        row["ratio"]=row["lower_ppl"]/row["original_ppl"]
        row["low_ppl"]=-math.log(row["original_ppl"])
        if epoch:
            b=base[x["id"]]
            row["ratio_change"]=math.log(row["ratio"]/b["ratio"])
            row["loss_gain"]=row["low_ppl"]-b["low_ppl"]
        else:row.update(ratio_change=0.,loss_gain=0.)
        rows.append(row)
    return rows
def weights():
    # Repeat within each task/template stratum. Preserve the membership pair.
    rng=np.random.default_rng(SEED)
    draws=(rng.integers(0,10,(2000,20,10))+10*np.arange(20)[None,:,None]).reshape(2000,200)
    return np.array([np.bincount(z,minlength=200) for z in draws],float)/200
def ci(d):
    return list(map(float,np.quantile(d,[.025,.975])))
def group(rows,member):
    return sorted([r for r in rows if r["member"]==member],key=lambda r:r["pair"])
def auc(a,b,w):
    delta=np.subtract.outer(a,b)
    credit=(delta>0).astype(float)+.5*(delta==0)
    boot=((w@credit)*w).sum(1)
    return float(credit.mean()),boot
def summarize(rows,w):
    m,h=[group(rows,j) for j in (1,0)]
    out={"epoch":m[0]["epoch"]}
    for key,g in [("member",m),("holdout",h)]:
        out[key]={s:mean(r[s] for r in g) for s in [*FORMS,"rewrite","drop"]}
        for s in ("original_ppl","lower_ppl","ratio"):out[key][s]=median(r[s] for r in g)
    drop=np.array([a["drop"]-b["drop"] for a,b in zip(m,h)])
    out["drop_gap"]=float(drop.mean())
    out["drop_gap_ci"]=ci(w@drop)
    boots={}
    for score in SCORES:
        val,samples=auc([r[score] for r in m],[r[score] for r in h],w)
        out[score]=dict(auc=val,ci=ci(samples))
        boots[score]=samples
    out["ratio_vs_low_ppl"]=dict(diff=out["ratio"]["auc"]-out["low_ppl"]["auc"],ci=ci(boots["ratio"]-boots["low_ppl"]))
    cal=[r for r in h if r["split"]=="cal"]
    test=[r for r in rows if r["split"]=="test"]
    assert len(cal)==100 and len(test)==200
    p=sorted(r["original_ppl"] for r in cal)[4]
    t=sorted(r["ratio"] for r in cal)[94]
    out["cuts"]=dict(ppl=p,ratio=t)
    for r in rows:
        r["low"]=int(r["original_ppl"]<p)
        r["high"]=int(r["ratio"]>t)
        r["joint"]=r["low"]*r["high"]
    for s in ("low","high","joint"):
        tp=sum(r[s] for r in test if r["member"])
        fp=sum(r[s] for r in test if not r["member"])
        out[s]=dict(tp=tp,fp=fp,recall=tp/100,fpr=fp/100,precision=tp/(tp+fp) if tp+fp else None)
    return out
def main():
    bank=read("bank.json")
    assert bank==build()
    w=weights()
    base={}
    results=[]
    details=[]
    for epoch in EPOCHS:
        rows=getrows(bank,epoch,base)
        if not epoch:base={x["id"]:x for x in rows}
        stats=summarize(rows,w)
        print("epoch",epoch,[(k,round(stats[k]["auc"],4)) for k in SCORES],stats["joint"])
        for arm in ["member","holdout"]:
            print(arm,*(round(stats[arm][k],4) for k in ("original","lower","rewrite","original_ppl","ratio")))
        results.append(stats)
        details.extend(rows)
    save("stats.json",results)
    dump("details.csv",details)
    summary=[]
    for s in results:
        flat={"epoch":s["epoch"]}
        for k,v in s.items():
            if isinstance(v,dict):
                for k2,v2 in v.items():
                    if isinstance(v2,list):flat.update({k+"_lo":v2[0],k+"_hi":v2[1]})
                    else:flat[k+"_"+k2]=v2
            elif isinstance(v,list):flat[k+"_lo"],flat[k+"_hi"]=v
            else:flat[k]=v
        summary.append(flat)
    dump("summary.csv",summary)
if __name__=="__main__":main()
