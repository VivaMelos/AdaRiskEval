"""Position-confidence ablations on the fixed MMLU split."""
import sys,csv,json,math
from pathlib import Path
from collections import defaultdict
from statistics import mean
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from analyze import read,results,weights,fit,predict,auc,ci,np,HERE,BRANCHES,SEED
METHODS=["P","O","PC","PC1","PCO","PCQ","PCQO","PCL","Q","PQ","PQO"]

def table(name):
    with (HERE/name).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def dump(name,rows):
    with (OUT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def save(name,d):
    (OUT/name).write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
def features(replayed=False):
    bank=read("bank.json")
    turns={}
    for group,path in [("cal","position_detector/cal_"),("test","repair/positions_")]:
        raw=read(path+"output.json")
        seq=read(path+"encoded.json")
        assert seq["hash"]==raw["forms_hash"]
        ids={x["id"] for x in bank if x["split"]==group}
        assert len(ids)==200 and len(seq["seq"])==800 and len(raw["scores"])==2400
        for r in seq["seq"]:
            assert r["order"]==[(i+r["shift"])%4 for i in range(4)]
        for r in raw["scores"]:
            key=(r["tag"],r["id"],r["shift"])
            assert r["id"] in ids and key not in turns and r["form"]=="original"
            assert r["pred"]==(r["shift"]+int(np.argmax(r["logits"])))%4
            turns[key]=r["logits"]
    assert len(turns)==4800
    records=[]
    for branch in BRANCHES:
        tag=branch+"12"
        orig=results(tag,bank)
        for r in bank:
            i=r["id"]
            a,b=orig[i,"original"],orig[i,"lower"]
            confidence=[]
            odds=[]
            for offset in range(4):
                z=np.array(turns[tag,i,offset] if (offset or replayed) else a["logits"])
                g=(r["gold"]-offset)%4
                confidence.append(float(np.exp(z[g]-np.logaddexp.reduce(z))))
                odds.append(float(z[g]-np.logaddexp.reduce(np.delete(z,g))))
            q=confidence[0]
            rec=dict(branch=branch,id=i,subject=r["subject"],split=r["split"],pair=r["pair"],member=r["member_"+branch],
                gold=r["gold"],P=-a["nll"],C=b["nll"]-a["nll"],Q=q,
                moved1=confidence[1],moved2=confidence[2],moved3=confidence[3],
                O=q-mean(confidence[1:]),L=odds[0]-mean(odds[1:]),one=q-confidence[1])
            records.append(rec)
    return records

def parts(rows,branch):
    cal,test=[sorted([r for r in rows if r["branch"]==branch and r["split"]==s],key=lambda r:(-r["member"],r["pair"])) for s in ("cal","test")]
    for items in (cal,test):
        assert len(items)==200 and all(a["pair"]==b["pair"] and a["member"]>b["member"] for a,b in zip(items,items[100:]))
    assert not set(r["pair"] for r in cal)&set(r["pair"] for r in test)
    return cal,test

def model_scores(cal,test,name):
    def matrix(part):
        return np.array([[r["one" if k=="1" else k] for k in name] for r in part])
    x,z=matrix(cal),matrix(test)
    y=np.array([r["member"] for r in cal])
    if len(name)==1:
        fitted={}
        a,b=x[:,0],z[:,0]
    else:
        fitted=fit(x,y)
        a,b=predict(fitted,x),predict(fitted,z)
    cutoff=float(np.sort(a[y==0])[::-1][5])
    assert int((a[y==0]>cutoff).sum())<=5
    return b,cutoff,fitted

def estimate(data):
    w=weights(20)
    out=[]
    predictions=[]
    models={}
    paired=[]
    curves={}
    dist=defaultdict(dict)
    for branch in BRANCHES:
        k=35 if branch=="A" else 34
        cal,test=parts(data,branch)
        for name in METHODS:
            score,threshold,model=model_scores(cal,test,name)
            models[branch+name]=dict(threshold=threshold,model=model)
            area,boot=auc(score[:100],score[100:],w)
            flag=score>threshold
            top=set(sorted(range(200),key=lambda j:(-score[j],test[j]["id"]))[:k])
            path=[[0,0]]
            for val in np.unique(score)[::-1]:
                path.append([int((score[100:]>=val).sum()),int((score[:100]>=val).sum())])
            curves[branch+name]=path
            row=dict(branch=branch,method=name,auc=area,recall=int(sum(flag[:100])),fpr=int(sum(flag[100:])),
                marked=int(flag.sum()),precision=100*int(sum(flag[:100]))/max(1,int(flag.sum())),
                roc5=max(t for f,t in path if f<=5),budget=k,top_tp=sum(j<100 for j in top))
            dist[name][branch]=dict(auc=boot,recall=100*(w@flag[:100]),fpr=100*(w@flag[100:]))
            out.append(row)
            for j,r in enumerate(test):
                predictions.append(dict(branch=branch,method=name,id=r["id"],subject=r["subject"],pair=r["pair"],
                    member=r["member"],score=float(score[j]),threshold=threshold,flag=int(flag[j]),top=int(j in top)))
    for name in METHODS:
        a,b=[r for r in out if r["method"]==name]
        avg={k:mean([a[k],b[k]]) for k in ("auc","recall","fpr","roc5")}
        counts={k:a[k]+b[k] for k in ("marked","budget","top_tp")}
        out.append(dict(branch="both",method=name,**avg,**counts,precision=100*(a["recall"]+b["recall"])/max(1,counts["marked"])))
        dist[name]["both"]={k:(dist[name]["A"][k]+dist[name]["B"][k])/2 for k in ("auc","recall","fpr")}
    for first,second in [("PCO","PC"),("PCQO","PCQ"),("PC1","PC"),("PCL","PC"),("PCQ","PC"),("PCQ","PQ"),("PCQO","PQO")]:
        for branch in ("both","A","B"):
            get=lambda key:next(r for r in out if r["method"]==key and r["branch"]==branch)
            for metric in ("auc","recall","fpr"):
                diff=dist[first][branch][metric]-dist[second][branch][metric]
                lo,hi=ci(diff)
                paired.append(dict(first=first,second=second,branch=branch,metric=metric,delta=get(first)[metric]-get(second)[metric],lo=lo,hi=hi))
    return out,paired,predictions,models,curves

def sweep(data,models):
    summary=[]
    for name in METHODS:
        inputs=[]
        for br in BRANCHES:
            cal,test=parts(data,br)
            def val(part):
                x=np.array([[r["one" if k=="1" else k] for k in name] for r in part])
                return predict(models[br+name]["model"],x) if len(name)>1 else x[:,0]
            inputs.append((np.sort(val(cal)[100:])[::-1],val(test)))
        for budget in range(11):
            counts=[]
            for br,(neg,v) in zip(BRANCHES,inputs):
                cut=neg[budget]
                tp,fp=int((v[:100]>cut).sum()),int((v[100:]>cut).sum())
                summary.append(dict(method=name,budget=budget,branch=br,cut=float(cut),recall=tp,fpr=fp))
                counts.append((tp,fp))
            summary.append(dict(method=name,budget=budget,branch="both",cut="",recall=mean(c[0] for c in counts),fpr=mean(c[1] for c in counts)))
    return summary
def main():
    data=features()
    out,paired,pred,models,curves=estimate(data)
    for f,rows in [("features",data),("metrics",out),("contrasts",paired),("predictions",pred)]:dump(f+".csv",rows)
    save("fits.json",models)
    budgets=sweep(data,models)
    dump("budgets.csv",budgets)
    dump("replay.csv",estimate(features(replayed=True))[0])
    save("summary.json",dict(metrics=out,contrasts=paired,curves=curves,budgets=budgets))
    for r in out:
        if r["branch"]=="both" or r["method"] in ("PC","PCO"):print(r)
    for r in paired[:3]:print(r)
if __name__=="__main__":main()
