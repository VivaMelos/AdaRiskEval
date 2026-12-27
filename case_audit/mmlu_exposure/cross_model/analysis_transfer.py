"""Reuse the original detector code, with a scoped input directory for each archived run."""
import sys,json,csv,math
from pathlib import Path
from statistics import mean
from contextlib import contextmanager
OUT=Path(__file__).resolve().parent
M=OUT.parent
sys.path[:0]=[str(M),str(M/"position_detector")]
import common
import analyze
import detect
from analyze import np,weights,ci,auc,predict
MODELS={"q25":"Qwen2.5-7B","q2":"Qwen2-7B","intern":"InternLM2.5-7B"}
METHODS=detect.METHODS
MODES=["transfer","threshold","local"]
CONTRASTS=[("PCQ","PC"),("PCO","PC"),("PCQO","PCQ"),("PCQ","PQ"),("PC1","PC"),("PCL","PC")]
def load(p):return json.loads(p.read_bytes())
def readcsv(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def dump(name,rows):
    with (OUT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def save(name,d):
    (OUT/(name+".json")).write_text(json.dumps(d,ensure_ascii=False,allow_nan=False,indent=1),encoding="utf8")
def directory(key):return M if key=="q25" else OUT/key
@contextmanager
def archive(key):
    old=common.HERE
    common.HERE=directory(key)
    try:yield
    finally:common.HERE=old

def verify(key):
    path=directory(key)
    bank=load(path/"bank.json")
    source=load(M/"bank.json")
    assert len(bank)==len(source)==400
    for x,y in zip(bank,source):
        assert all(x[k]==y[k] for k in y if k not in ("tokens","length"))
    run=load(path/"run.json")
    valid=load(path/"validation.json")
    assert common.fingerprint(bank)==run["bank"]
    assert valid["top1"]>=18 and valid["corr"]>.97 and valid["rmse"]<.65
    info=dict(model=key,repo=run["model"],seconds=run["seconds"],peak_gb=run["peak"]/1e9,
              tokens_max=max(r["length"] for r in bank),top1=valid["top1"],corr=valid["corr"])
    for branch in "AB":
        chk=load(path/(branch+"12_check.json"))
        info[branch+"_replay_n"]=chk["n"]
        info[branch+"_max_diff"]=chk["diff"]
        assert chk["diff"]<.001
        logs=load(path/(branch+"_history.json"))
        assert len(logs)==12
        train=sorted(x["id"] for x in source if x["member_"+branch])
        assert len(train)==200 and all(sorted(l["ids"])==train for l in logs)
    conflicts=[]
    for prefix in ("position_detector/cal_","repair/positions_"):
        checks=load(path/(prefix+"output.json"))["checks"]
        for tag,c in checks.items():
            assert c["n"]==200
            conflicts.extend([tag+"/"+i for i in c["conflicts"]])
    info["near_ties"]=len(conflicts)
    info["conflicts"]=" | ".join(conflicts)
    return info

def design(part,name):
    return np.array([[r["one" if k=="1" else k] for k in name] for r in part])
def apply(part,name,model):
    x=design(part,name)
    return predict(model,x) if model else x[:,0]
def settings(cal,method,mode,frozen):
    if mode=="local" and len(method)>1:
        fitted=detect.fit(design(cal,method),np.array([r["member"] for r in cal]))
    else:fitted=frozen["model"]
    if mode=="transfer":return fitted,frozen["threshold"]
    neg=apply([r for r in cal if not r["member"]],method,fitted)
    return fitted,float(np.sort(neg)[::-1][5])

def assess(test,scores,cut,budget,probability,w):
    flag=scores>cut
    y=np.array([r["member"] for r in test])
    assert y.tolist()==[1]*100+[0]*100
    p=np.exp(-np.logaddexp(0,-scores)) if probability else None
    top=set(sorted(range(200),key=lambda i:(-scores[i],test[i]["id"]))[:budget])
    area,bs=auc(scores[:100],scores[100:],w)
    high=np.sort(scores[100:])[::-1][5]
    counts=dict(tp=int(flag[:100].sum()),fp=int(flag[100:].sum()),budget=budget,top_tp=sum(i<100 for i in top))
    metric=dict(auc=area,recall=counts["tp"],fpr=counts["fp"],roc5=int((scores[:100]>high).sum()),
                brier=float(((p-y)**2).mean()) if probability else "",**counts)
    boot=dict(auc=bs,recall=100*(w@flag[:100]),fpr=100*(w@flag[100:]))
    return metric,boot,flag,p,top

def evaluate(key,data,frozen):
    w=weights(20)
    rows,pairs,detail,parameters=[],[],[],{}
    for mode in MODES:
        if key=="q25" and mode!="local":continue
        saved={}
        for branch in "AB":
            cal,test=detect.parts(data,branch)
            for name in METHODS:
                model,cut=settings(cal,name,mode,frozen[branch+name])
                score=apply(test,name,model)
                stat,boot,hit,p,top=assess(test,score,cut,35 if branch=="A" else 34,bool(model),w)
                parameters[f"{mode}/{branch}/{name}"]=dict(model=model,threshold=cut)
                saved[branch,name]=stat,boot
                for i,x in enumerate(test):
                    detail.append(dict(model=key,mode=mode,branch=branch,method=name,id=x["id"],
                        subject=x["subject"],pair=x["pair"],member=x["member"],score=float(score[i]),
                        probability=float(p[i]) if p is not None else "",threshold=cut,flag=int(hit[i]),top=int(i in top)))
        for name in METHODS:
            a,ab=saved["A",name]
            b,bb=saved["B",name]
            combined={k:("" if a[k]=="" else a[k]+b[k] if k in ("tp","fp","top_tp","budget")
                             else (a[k]+b[k])/2) for k in a}
            saved["both",name]=combined,{k:(ab[k]+bb[k])/2 for k in ab}
            for br in ("A","B","both"):
                stat,boot=saved[br,name]
                precision=100*stat["tp"]/(stat["tp"]+stat["fp"]) if stat["tp"]+stat["fp"] else ""
                lo,hi=ci(boot["auc"])
                rows.append(dict(model=key,mode=mode,branch=br,method=name,**stat,precision=precision,lo=lo,hi=hi))
        for first,second in CONTRASTS:
            for br in ("A","B","both"):
                a,ab=saved[br,first]
                b,bb=saved[br,second]
                for k in ab:
                    lo,hi=ci(ab[k]-bb[k])
                    pairs.append(dict(model=key,mode=mode,branch=br,first=first,second=second,metric=k,
                                      delta=a[k]-b[k],lo=lo,hi=hi))
    return rows,pairs,detail,parameters

def per_model(key):
    info=verify(key)
    with archive(key):
        data=detect.features()
        replay=detect.features(True)
        original=analyze.collect(common.read("bank.json"))
        acc=analyze.summarize(original)
    frozen=load(M/"position_detector/fits.json")
    results,differences,detail,parameters=evaluate(key,data,frozen)
    check=evaluate(key,replay,frozen)[0]
    if key=="q25":
        old={(r["branch"],r["method"]):r for r in readcsv(M/"position_detector/metrics.csv")}
        for r in results:
            x=old[r["branch"],r["method"]]
            for k in ("auc","recall","fpr","top_tp","roc5"):
                assert math.isclose(r[k],float(x[k]),abs_tol=1e-9)
    stats=[dict(model=key,**r) for r in acc]
    return dict(metrics=results,contrasts=differences,predictions=detail,accuracy=stats,verification=[info],
                features=[dict(model=key,**r) for r in data],replay=check),parameters

def main():
    combined={}
    models={}
    for key in MODELS:
        parts,models[key]=per_model(key)
        for k,rows in parts.items():combined.setdefault(k,[]).extend(rows)
        print(key,parts["verification"][0])
        for r in parts["metrics"]:
            if r["branch"]=="both" and r["method"] in ("PC","PCO","PCQ","PCQO"):
                print(r["mode"],r["method"],round(r["auc"],4),r["recall"],r["fpr"],r["top_tp"])
    for name,rows in combined.items():dump(name,rows)
    save("models",models)
    save("summary",{k:v for k,v in combined.items() if k in ("metrics","contrasts","accuracy","verification")})
if __name__=="__main__":main()
