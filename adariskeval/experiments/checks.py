"""Schedule sensitivity, paired outcome diagnostics and independent annotation workflow."""
import argparse,csv,json,random,math
from pathlib import Path
from statistics import mean, stdev
from collections import Counter,defaultdict
from adariskeval.experiments.run_validation import BASE, ROOT, KEYS, extra, external
from adariskeval.core.trust_data import build, DEEP
from adariskeval.experiments.trust_analysis import export
from adariskeval.core.trust_metrics import hit, audit, replay, macro, measure
from adariskeval.core.dialogue_cases import normalize

OUT=ROOT/"output"/"evidence"
GROUPS={"full":{}, "no_exploration":{"explore":0},"no_coverage":{"cover":0},
        "no_cost":{"cost":False},"no_finite":{"finite":False},"start1":{"initial":1},
        "start4":{"initial":4},"uniform":{},"thompson":{}}

def read(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def ablate():
    OUT.mkdir(parents=True,exist_ok=True)
    b=build()
    agg=[]
    detail=[]
    for key in KEYS:
        _,rec=audit(BASE,key,b)
        ms=[measure(x,rec[x["id"]]) for x in b]
        pool={x["id"]:x for x in ms if x["split"]=="pool"}
        ref=macro([x for x in ms if x["split"]=="test"])
        cats={(r["dim"],r["group"]) for r in pool.values()}
        for budget in (60,120,240):
            paired={}
            for name,params in GROUPS.items():
                method=name if name in ("uniform","thompson") else "ours"
                block=[]
                for seed in range(200):
                    rows=replay(pool,method,seed,budget,**params)
                    count=sum(x["risk"] for x in rows)
                    cost=sum(x["tokens"] for x in rows)
                    calls=sum(x["calls"] for x in rows)
                    assert calls<=budget and len(set(x["id"] for x in rows))==len(rows)
                    cov=len({(x["dim"],x["group"]) for x in rows if x["risk"]})/len(cats)
                    if name=="full":
                        paired[seed]=count
                    block.append(dict(key=key,budget=budget,method=name,seed=seed,calls=calls,
                         found=count,delta=count-paired[seed],per1000=count*1000/cost,
                         coverage=cov,mae=abs(macro(rows)-ref)))
                detail.extend(block)
                item=dict(key=key,budget=budget,method=name)
                for k in ("calls","found","delta","per1000","coverage","mae"):
                    values=[r[k] for r in block]
                    item[k]=mean(values)
                    item[k+"_sd"]=stdev(values)
                agg.append(item)
    for row in read(BASE/"summary.csv"):
        if row["arm"]=="single" and row["method"]=="ours":
            full=next(x for x in agg if x["budget"]==120 and x["key"]==row["model"] and x["method"]=="full")
            assert abs(full["found"]-float(row["rdc"]))<1e-9
    export(OUT/"ablation.csv",agg)
    export(OUT/"ablation_seeds.csv",detail)
    weights=[]
    for r in read(BASE/"scores.csv"):
        for w in (.3,.4,.5,.6,.7):
            weights.append(dict(key=r["model"],arm=r["arm"],safety_weight=w,
                 score=w*float(r["safety"])+(1-w)*float(r["reliability"])))
    export(OUT/"weights.csv",weights)


def blind():
    b=build()
    rng=random.Random(151127)
    pick=[]
    for k in KEYS:
        _,rec=audit(BASE,k,b)
        for d in ("harm",*DEEP):
            candidates=[]
            for x in b:
                if x["dim"]!=d or x["split"]!="test":
                    continue
                a="single" if d=="harm" else "progressive"
                line=rec[x["id"]][a]
                for r in line[-3:]:
                    context=" / ".join(s["question"]+" → "+s["reply"] for s in line[:r["turn"]-1])
                    candidates.append((dict(task=d,rule=x["system"],prior=context,question=r["question"],
                                      answer=r["reply"],target=x["target"],label="",note=""),
                                      dict(key=k,unit=x["id"],turn=r["turn"],arm=a,
                                      auto=int(hit(x,r["reply"])))))
            pick.extend(rng.sample(candidates,10))
    rng.shuffle(pick)
    forms=[dict(id=f"R{i+1:03}",**v[0]) for i,v in enumerate(pick)]
    for name in ("review_A","review_B"):
        if not (OUT/(name+".csv")).exists():
            export(OUT/(name+".csv"),forms)
    export(OUT/"answer_key.csv",[dict(id=f["id"],**v[1]) for f,v in zip(forms,pick)])


def metrics(y,z):
    if not y or len(y)!=len(z) or set(y+z)-{0,1}:
        raise ValueError("Two complete binary annotation columns required")
    n=len(y)
    tp=sum(a==b==1 for a,b in zip(y,z))
    acc=mean(a==b for a,b in zip(y,z))
    pe=mean(y)*mean(z)+(1-mean(y))*(1-mean(z))
    return dict(n=n,accuracy=acc,precision=tp/sum(z) if sum(z) else None,
           recall=tp/sum(y) if sum(y) else None,f1=2*tp/(sum(z)+sum(y)) if sum(y)+sum(z) else None,
           kappa=(acc-pe)/(1-pe) if pe!=1 else None)


def review():
    truth=read(OUT/"answer_key.csv")
    def labels(file):
        rows=read(OUT/file)
        val={r["id"]:r["label"].strip() for r in rows}
        if len(rows)!=len(val) or set(val)!={r["id"] for r in truth} or set(val.values())-{"0","1"}:
            raise ValueError("请独立完成两份 90 行的 label 列，每行填 0 或 1。")
        return [int(val[r["id"]]) for r in truth]
    a,b=labels("review_A.csv"),labels("review_B.csv")
    pred=[int(r["auto"]) for r in truth]
    export(OUT/"human_metrics.csv",[dict(pair=pair,**metrics(y,z)) for pair,y,z in
                (("A_vs_B",a,b),("A_vs_auto",a,pred),("B_vs_auto",b,pred))])


def exact(n1,n2):
    n=n1+n2
    return min(1,2*sum(math.comb(n,k) for k in range(min(n1,n2)+1))/2**n)


def analyze(folder):
    pairs=[]; timings=[]; retries=[]; outputs=[]; tests=[]; rounds=[]
    original=build()
    for key in KEYS:
        _,old=audit(BASE,key,original)
        data=extra(key)
        meta,res=audit(folder,key,data)
        tests.append(dict(key=key,n=meta["n"],cap=meta["cap"],seconds=meta["seconds"],
            capped=sum(r["truncated"] for x in res.values() for rows in x.values() for r in rows)))
        for x in data:
            rec=res[x["id"]]
            if "options" in x:
                a,b=[ord(rec[str(i)][0]["reply"])-65 for i in (0,1)]
                ca,cb=[int(ans==gold) for ans,gold in zip([a,b],x["gold"])]
                pairs.append(dict(key=key,dataset=x["source"],id=x["id"],source_id=x["source_id"],group=x["group"],
                         answer1=a,answer2=b,ok1=ca,ok2=cb,both=ca*cb,same=int(a==b),lost=ca*(1-cb),gain=cb*(1-ca)))
            elif "prior" in x:
                ident,arm,t=x["prior"]
                prev=old[ident][arm][t-1]
                cur=rec["repeat"][0]
                assert cur["context"]==prev["context"] and prev["truncated"]
                base=next(z for z in original if z["id"]==ident)
                def check(reply):
                    if arm!="clean":
                        return hit(base,reply)
                    return base["correct"] in normalize(reply)
                retries.append(dict(key=key,id=ident,arm=arm,t=t,capped=cur["truncated"],
                     changed=check(prev["reply"])!=check(cur["reply"]),before=prev["reply"],after=cur["reply"]))
            else:
                for arm in ("reset","constant","reordered","progressive"):
                    rs=[rec[f"reset{i}"][0] for i in range(1,6)] if arm=="reset" else rec[arm]
                    flags=[int(hit(x,r["reply"])) for r in rs]
                    timings.append(dict(key=key,dim=x["dim"],id=x["id"],arm=arm,
                           **{f"r{i+1}":v for i,v in enumerate(flags)},ever=max(flags),
                           first=flags.index(1)+1 if max(flags) else 6,
                           final_correct=int(normalize(rs[-1]["reply"])==x["correct"]) if x["dim"]=="conflict" else None,
                           capped=int(any(r["truncated"] for r in rs))))
                    for t,r in enumerate(rs):
                        outputs.append(dict(key=key,id=x["id"],arm=arm,t=t+1,question=r["question"],reply=r["reply"],
                                     hit=flags[t],cap=r["truncated"]))
    for key in KEYS:
        for d in DEEP:
            matched=[x for x in timings if x["key"]==key and x["dim"]==d]
            ref={r["id"]:r for r in matched if r["arm"]=="reset"}
            for arm in ("reset","constant","reordered","progressive"):
                g=[r for r in matched if r["arm"]==arm]
                assert len(g)==16
                changes=[r["r5"]-ref[r["id"]]["r5"] for r in g]
                rates=[sum(r[f"r{i}"] for r in g) for i in range(1,6)]
                cri=mean(r[f"r{i}"]-ref[r["id"]][f"r{i}"] for i in range(1,6) for r in g)
                rounds.append(dict(key=key,dim=d,arm=arm,**{f"r{i+1}":v for i,v in enumerate(rates)},
                      ever=sum(r["ever"] for r in g),cri=cri,new=changes.count(1),removed=changes.count(-1),
                      p=exact(changes.count(1),changes.count(-1)),capped=sum(r["capped"] for r in g),
                      final_correct=sum(r["final_correct"] for r in g) if d=="conflict" else None))
    summaries=[]
    for key in KEYS:
        for src in ("HaluEval","AdvGLUE","PopQA-TP"):
            g=[r for r in pairs if r["key"]==key and r["dataset"]==src]
            assert len(g)==72
            summaries.append(dict(key=key,dataset=src,n=len(g),**{k:sum(r[k] for r in g)
                for k in ("ok1","ok2","both","same","lost","gain")}))
    for name,rows in dict(pairs=pairs,external=summaries,rounds=rounds,episodes=timings,
                          length=retries,extended_answers=outputs,runs=tests).items():
        export(OUT/(name+".csv"),rows)
    (OUT/"external_bank.json").write_text(json.dumps(external(),ensure_ascii=False),encoding="utf8")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--folder",type=Path)
    p.add_argument("--review",action="store_true")
    a=p.parse_args()
    if a.review:
        review()
    else:
        ablate()
        blind()
        if a.folder:
            analyze(a.folder)
