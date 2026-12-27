"""Train on the original cal split only. No public example has a membership probability."""
import sys,csv,json,math,random
from pathlib import Path
from collections import defaultdict
OUT=Path(__file__).resolve().parent
BASE=OUT.parent
sys.path.insert(0,str(BASE/"ablation"))
from compare import np,fit,predict,boot_weights,ci,auc
from make_data import build,fingerprint,TRANSFER_SEEDS
MODELS={"q25":"Qwen2.5-7B","q2":"Qwen2-7B","intern":"InternLM2.5-7B"}
METHODS=("P","PC","PCS","PCSV")
def load(p):return json.loads(p.read_bytes())
def save(file,obj):
    (OUT/file).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def dump(file,items):
    with (OUT/file).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(items[0]))
        w.writeheader()
        w.writerows(items)
def inputs(model):
    path=BASE if model=="q25" else OUT/model
    bank=load(path/"bank.json")
    ref=build()
    if model!="q25":
        rng=random.Random(TRANSFER_SEEDS[model])
        flips=[rng.randrange(2) for _ in range(200)]
        for x in ref:x["member"]^=flips[x["pair"]]
    assert ref==bank
    ids=sorted(r["id"] for r in bank if r["member"])
    assert len(ids)==200 and ids==load(path/"run.json")["train_ids"]
    history=load(path/"history.json")
    assert len(history)==12 and all(sorted(h["ids"])==ids for h in history)
    assert load(path/"validation.json")["centered_correlation"]>.97
    assert load(path/"replay.json")["max_error"]<.001
    raw=load(path/"epoch12.json")
    assert raw["bank"]==fingerprint(bank)
    data={(r["id"],r["form"]):r for r in raw["results"]}
    assert len(data)==1600
    result={}
    for name in ("cal","test"):
        part=sorted((x for x in bank if x["split"]==name),key=lambda r:(-r["member"],r["pair"]))
        assert len(part)==200
        assert all(a["pair"]==b["pair"] and a["member"]==1 and b["member"]==0 for a,b in zip(part[:100],part[100:]))
        output=[]
        for x in part:
            def extract(f):
                r=data[x["id"],f]
                z=np.array(r["logits"])
                return r["nll"],float(z[x["gold"]]-np.logaddexp.reduce(z))
            l,c=extract("original")
            s1,v1=extract("rewrite1")
            s2,v2=extract("rewrite2")
            output.append(dict(model=model,id=x["id"],task=x["task"],pair=x["pair"],split=name,
                member=x["member"],ppl=math.exp(l),P=-l,C=extract("lower")[0]-l,S=.5*(s1+s2)-l,V=c-.5*(v1+v2)))
        result[name]=output
    return result
def features(part,method):return np.array([[r[k] for k in method] for r in part])
def target(part):return np.array([r["member"] for r in part])
def sigmoid(z):return np.exp(-np.logaddexp(0,-np.array(z)))
def prior(z,pi):return sigmoid(z+math.log(pi/(1-pi)))
def metrics(tag,logit,y,w):
    p=sigmoid(logit)
    loss=(p-y)**2
    boot=w@((loss[:100]+loss[100:])/2)
    area,boot_a=auc(logit[:100],logit[100:],w)
    ll=float(np.mean(np.logaddexp(0,(1-2*y)*logit)))
    bins=[]
    ece=0
    which=np.minimum(4,(p*5).astype(int))
    for j in range(5):
        use=which==j
        n=int(use.sum())
        avg=float(p[use].mean()) if n else None
        freq=float(y[use].mean()) if n else None
        if n:ece+=abs(avg-freq)*n/len(y)
        bins.append(dict(tag,bin=j,n=n,mean_pred=avg,frequency=freq,positives=int(y[use].sum())))
    mask=p>=.9
    row=dict(tag,auc=area,auc_lo=ci(boot_a)[0],auc_hi=ci(boot_a)[1],brier=float(loss.mean()),
        brier_lo=ci(boot)[0],brier_hi=ci(boot)[1],log_loss=ll,ece=ece,
        mean_probability=float(p.mean()),n90=int(mask.sum()),tp90=int(y[mask].sum()),
        avg90=float(p[mask].mean()) if mask.any() else None)
    return row,bins,boot
def analyze(models):
    data={key:inputs(key) for key in models}
    w=boot_weights()
    fits={}
    stats=[]
    reliability=[]
    predictions=[]
    diffs=[]
    for model in models:
        cal=data[model]["cal"]
        fits[model]={k:fit(features(cal,k),target(cal)) for k in METHODS}
        fits[model]["ppl_range"]=[min(r["ppl"] for r in cal),max(r["ppl"] for r in cal)]
        assert fits[model]["P"]["coef"][0]>0
    for model in models:
        test=data[model]["test"]
        y=target(test)
        for method in METHODS:
            boots={}
            for source in dict.fromkeys(["q25",model]):
                tag=dict(model=model,fit_source=source,method=method)
                logit=predict(fits[source][method],features(test,method))
                stats_row,bins,boots[source]=metrics(tag,logit,y,w)
                stats.append(stats_row)
                reliability.extend(bins)
                for r,z in zip(test,logit):
                    predictions.append(dict(r,fit_source=source,method=method,
                        prob50=float(sigmoid(z)),prior10=float(prior(z,.1)),prior05=float(prior(z,.05)),prior01=float(prior(z,.01))))
            if model!="q25":
                change=boots[model]-boots["q25"]
                lo,hi=ci(change)
                diffs.append(dict(model=model,method=method,local_minus_transfer=stats[-1]["brier"]-stats[-2]["brier"],lo=lo,hi=hi))
    return fits,stats,reliability,predictions,diffs

def percentiles(items,key):
    a=np.array([x[key] for x in items])
    return [float(100*((a<x).sum()+.5*(a==x).sum())/len(a)) for x in a]
def public_scores(fits):
    raw=rows(BASE.parent/"calibration"/"public.csv")
    assert len(raw)==1080
    groups=defaultdict(list)
    source=fits["q25"]
    low,high=source["ppl_range"]
    for r in raw:
        p=float(r["ppl"])
        c=float(r["log_ratio"])
        x=dict(model=r["model"],source=r["source"],id=r["id"],source_id=r["source_id"],
            text=r["text"],tokens=int(r["tokens"]),ppl=p,case_ratio=float(r["ratio"]) if r["joint"]!="" else "",
            old_joint=r["joint"],outside=int(not low<=p<=high))
        x["score"]=float(predict(source["P"],np.array([[-math.log(p)]]))[0])
        if x["case_ratio"]!="":
            x["case_score"]=float(predict(source["PC"],np.array([[-math.log(p),c]]))[0])
        groups[r["model"],r["source"]].append(x)
    byid=defaultdict(dict)
    detail=[]
    for key,items in sorted(groups.items()):
        has_case=items[0]["case_ratio"]!=""
        a=percentiles(items,"score")
        b=percentiles(items,"case_score") if has_case else [""]*len(items)
        for r,t,u in zip(items,a,b):
            del r["score"]
            r.pop("case_score",None)
            r.update(review_percentile=t,pc_percentile=u,top10=int(t>=90))
            detail.append(r)
            byid[r["id"]][r["model"]]=r
    ranking=[]
    for i,models in byid.items():
        assert set(models)==set(MODELS)
        first=models["q25"]
        assert all(x["text"]==first["text"] for x in models.values())
        pct={k:models[k]["review_percentile"] for k in MODELS}
        ranking.append(dict(id=i,source=first["source"],source_id=first["source_id"],
             top_models=sum(r["top10"] for r in models.values()),median=float(np.median(list(pct.values()))),
             **pct,old_models=sum(int(r["old_joint"] or 0) for r in models.values()) if first["old_joint"]!="" else "",
             outside_models=sum(x["outside"] for x in models.values()),text=first["text"]))
    ranking.sort(key=lambda r:(-r["top_models"],-r["median"],r["id"]))
    assert len(ranking)==360
    return detail,ranking
def main():
    fits,stats,bins,pred,diffs=analyze(MODELS)
    detail,ranking=public_scores(fits)
    save("fits.json",fits)
    dump("priority20.csv",[r for r in ranking if r["top_models"]==3])
    dump("previous19.csv",[r for r in ranking if r["old_models"]])
    for name,items in [("metrics",stats),("reliability",bins),("predictions",pred),("refit",diffs),
                       ("public",detail),("review",ranking)]:
        dump(name+".csv",items)
    for r in stats:
        print(r["model"],r["fit_source"],r["method"],*(round(r[k],4) for k in ["auc","brier","ece","log_loss","n90","tp90"]))
    print("Public",len(detail),sum(x["outside"] for x in detail),"consensus",sum(x["top_models"]==3 for x in ranking))
if __name__=="__main__":main()
