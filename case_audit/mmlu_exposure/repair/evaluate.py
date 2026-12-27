from build import *
import numpy as np
from statistics import mean
def get():
    forms=read("repair/forms.json")
    raw=read("repair/output.json")
    assert raw["forms_hash"]==fingerprint(forms)==fingerprint(build())
    assert all(not v["conflicts"] and v["n"]==64 for v in raw["checks"].values())
    byid={x["id"]:x for x in forms}
    trials=[]
    marks={}
    for r in raw["scores"]:
        x=byid[r["id"]]
        _,order=option_order(x,r["form"],r["shift"])
        assert order[r["logits"].index(max(r["logits"]))]==r["pred"]
        key=(r["id"],r["tag"],r["form"],r["shift"])
        ok=marks[key]=int(x["gold"]==r["pred"])
        trials.append(dict(id=x["id"],model=r["tag"],form=r["form"],shift=r["shift"],gold=x["gold"],pred=r["pred"],correct=ok))
    assert len(marks)==len(trials)==2304
    dump("repair/trials.csv",trials)
    test=[x for x in read("bank.json") if x["split"]=="test"]
    prior={(r["id"],r["branch"]):r for r in csvread("trials.csv") if r["epoch"]=="12" and r["split"]=="test"}
    result=[]
    for x in test:
        i=x["id"]
        form=byid.get(i)
        for branch,other in (("A","B"),("B","A")):
            r=prior[i,branch]
            row=dict(id=i,subject=x["subject"],pair=x["pair"],branch=branch,member=int(r["member"]),flag=int(form is not None and branch in form["flagged"]),selected=int(bool(form)),
                suspect=form["suspect"] if form else "",original=int(r["correct"]),base_original=int(r["base_correct"]),other_original=int(prior[i,other]["correct"]))
            for tag,prefix in ((branch+"12",""),("base","base_"),(other+"12","other_")):
                for name in ("original","rewrite","new"):
                    if form:
                        scores=[marks[i,tag,name,s] for s in range(4)]
                        if name=="original":assert row[prefix+name]==scores[0]
                        row[prefix+name]=scores[0]
                        row[prefix+name+"_avg"]=mean(scores)
                    else:
                        if name!="original":row[prefix+name]=""
                        row[prefix+name+"_avg"]=""
            for v in ("rewrite","new"):
                row["policy_"+v]=row[v] if row["flag"] else row["original"]
            result.append(row)
    dump("repair/policy.csv",result)
    return result

def rate(row,key):
    return 100*mean(r[key] for r in row)
def policy(rows):
    out=[]
    for subset in ("all","exclude_suspect"):
        for branch in ("both","A","B"):
            g=[r for r in rows if (subset=="all" or not r["suspect"]) and (branch=="both" or branch==r["branch"])]
            for name,k in (("original","original"),("rewrite","policy_rewrite"),("new","policy_new")):
                a,b=[rate([r for r in g if r["member"]==m],k) for m in (1,0)]
                out.append(dict(subset=subset,branch=branch,form=name,n=len(g),changed=sum(x["flag"] for x in g) if name!="original" else 0,
                    member=a,holdout=b,gap=a-b,mixed=(a+b)/2,above_fixed_holdout=(a+b)/2-rate([x for x in g if not x["member"]],"original")))
    return out
def reduction(rows,key):
    # Every pair contributes two records for each condition across the two directions.
    bypair=defaultdict(list)
    for r in rows:bypair[r["pair"]].append((r["original"]-r[key])*(1 if r["member"] else -1))
    assert len(bypair)==100 and all(len(x)==4 for x in bypair.values())
    delta=np.array([sum(bypair[p])/2 for p in sorted(bypair)])*100
    assert all(len({r['subject'] for r in rows if r['pair'] in sorted(bypair)[k:k+20]})==1 for k in range(0,100,20))
    rng=np.random.default_rng(400712)
    inds=(rng.integers(0,20,(5000,5,20))+np.arange(5)[None,:,None]*20).reshape(5000,-1)
    lo,hi=np.quantile(delta[inds].mean(1),[.025,.975])
    return dict(reduction=float(delta.mean()),lo=float(lo),hi=float(hi))
def compare(rows):
    out=[]
    for subset in ("union","flagged","true_hit","union_filtered",*SUBJECTS):
        g=[r for r in rows if r["selected"] and (
            (subset=="union" and r["member"]) or (subset=="flagged" and r["flag"]) or
            (subset=="true_hit" and r["flag"] and r["member"]) or
            (subset=="union_filtered" and r["member"] and not r["suspect"]) or
            (subset==r["subject"] and r["member"]))]
        for order in ("fixed","balanced"):
            for v in ("original","rewrite","new"):
                k=v+("_avg" if order=="balanced" else "")
                a,b,c=rate(g,k),rate(g,"other_"+k),rate(g,"base_"+k)
                out.append(dict(subset=subset,order=order,form=v,n=len(g),target=a,opposite=b,base=c,gap=a-b))
    return out
def main():
    rows=get()
    results=policy(rows)
    for r in results:
        r.update(reduction="",lo="",hi="")
        if r["branch"]=="both" and r["subset"]=="all":
            r.update(reduction(rows,"original" if r["form"]=="original" else "policy_"+r["form"]))
            assert abs(r["reduction"]-(results[0]["gap"]-r["gap"]))<1e-6
            print(r)
    controls=compare(rows)
    dump("repair/summary.csv",results)
    dump("repair/controls.csv",controls)
    save("repair/summary.json",dict(policy=results,controls=controls))
    for x in controls[:6]:print(x)
if __name__=="__main__":main()
