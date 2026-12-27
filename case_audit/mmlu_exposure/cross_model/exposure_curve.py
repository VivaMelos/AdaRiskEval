"""Exploratory: vary exposure count with the already recorded original-order outputs."""
from analysis_transfer import *
def trajectory(key,epochs=(0,1,4,12)):
    path=directory(key)
    bank=load(path/"bank.json")
    frozen=load(M/"position_detector/fits.json")
    out=[]
    for epoch in epochs:
        data=[]
        for br in "AB":
            tag=br+str(epoch) if epoch else "base"
            d={(r["id"],r["form"]):r for r in load(path/(tag+".json"))}
            for x in bank:
                i=x["id"]
                a,b=d[i,"original"],d[i,"lower"]
                z=np.array(a["logits"])
                q=float(np.exp(z[x["gold"]]-np.logaddexp.reduce(z)))
                data.append(dict(id=i,split=x["split"],branch=br,pair=x["pair"],member=x["member_"+br],
                    P=-a["nll"],C=b["nll"]-a["nll"],Q=q))
        for name in ("PC","PCQ"):
            for mode in ("transfer","local"):
                values=[]
                for br in "AB":
                    cal,test=detect.parts(data,br)
                    model,cut=settings(cal,name,mode,frozen[br+name])
                    score=apply(test,name,model)
                    dm=np.subtract.outer(score[:100],score[100:])
                    area=float(((dm>0)+.5*(dm==0)).mean())
                    tp=int(sum(score[:100]>cut))
                    fp=int(sum(score[100:]>cut))
                    values.append((area,tp,fp))
                out.append(dict(model=key,epoch=epoch,method=name,mode=mode,auc=mean(r[0] for r in values),
                    recall=mean(r[1] for r in values),fpr=mean(r[2] for r in values)))
    return out

def main():
    rows=[r for key in MODELS for r in trajectory(key)]
    summary=load(OUT/"summary.json")
    for r in rows:
        if r["epoch"]!=12:continue
        ref=next(x for x in summary["metrics"] if x["model"]==r["model"] and x["method"]==r["method"]
                 and x["branch"]=="both" and (x["mode"]==r["mode"] or x["model"]=="q25"))
        for k in ("auc","recall","fpr"):assert abs(r[k]-ref[k])<1e-8
    dump("exposure_curve",rows)
if __name__=="__main__":main()
