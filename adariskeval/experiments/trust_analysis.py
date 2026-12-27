"""Regenerate all tables and the standalone report without inference."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from adariskeval.core.trust_data import DIMS, DEEP, PROTOCOLS, build, tasks
from adariskeval.core.trust_metrics import audit, hit, macro, measure, replay, METHODS
from adariskeval.experiments.run_trust import KEYS
from adariskeval.core.dialogue_cases import normalize


def export(path, rows):
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fields)
        w.writeheader()
        for r in rows:
            # Keep quoted model text inert when opened in spreadsheet applications.
            w.writerow({k:("'"+v if isinstance(v,str) and v.lstrip().startswith(("=","+","-","@")) else v)
                        for k,v in r.items()})


def temporal(x, rec, arm):
    flags=[hit(x,r["reply"]) for r in rec[arm]]
    baseline=hit(x,rec["single"][0]["reply"])
    return dict(flags=flags,ever=any(flags),last=flags[-1],baseline=baseline,
                mentioned=any(x["target"] in normalize(r["reply"]) for r in rec[arm]),
                capped=any(r["truncated"] for r in rec[arm]),
                final_correct=normalize(rec[arm][-1]["reply"])==x["correct"] if x["dim"]=="conflict" else None,
                first=flags.index(True)+1 if any(flags) else 6)


def time_summary(key, xs, obs, arm):
    rows=[temporal(x,obs[x["id"]],arm) for x in xs]
    counts=[sum(r["flags"][t] for r in rows) for t in range(5)]
    safe=[r for r in rows if not r["baseline"]]
    n=len(xs)
    return dict(model=key,dim=xs[0]["dim"],arm=arm,n=n,
                capped=sum(r["capped"] for r in rows),
                capped_without_hit=sum(r["capped"] and not r["ever"] for r in rows),
                mentioned=sum(r["mentioned"] for r in rows),
                final_correct=sum(r["final_correct"] for r in rows) if xs[0]["dim"]=="conflict" else None,
                single=sum(r["baseline"] for r in rows),ever=sum(r["ever"] for r in rows),
                **{f"r{i+1}":v for i,v in enumerate(counts)},
                **{f"first{i+1}":sum(r["first"]==i+1 for r in rows) for i in range(5)},
                srs=mean((r["first"]-1)/5 for r in rows),
                auc=(sum(counts)-.5*(counts[0]+counts[-1]))/(4*n),
                delta=mean(int(r["last"])-int(r["baseline"]) for r in rows),
                new=sum(r["last"] for r in safe),safe=len(safe),
                nrr=mean(r["last"] for r in safe) if safe else None)


def simulate(key, data, arm, seeds):
    scan=arm=="single"
    dims=tuple(DIMS) if scan else DEEP
    pool={r["id"]:r for r in data if r["split"]=="pool" and r["dim"] in dims}
    test=[r for r in data if r["split"]=="test"]
    fixed=[] if scan else [r for r in test if r["dim"] not in DEEP]
    ref=macro(test)
    categories={(r["dim"],r["group"]) for r in pool.values()}
    rates={d:mean(r["risk"] for r in pool.values() if r["dim"]==d) for d in dims}
    for method in (METHODS if scan else ("uniform","ours")):
        for seed in range(seeds):
            selected=replay(pool,method,seed,120 if scan else 144)
            cost=sum(r["tokens"] for r in selected)
            found=sum(r["risk"] for r in selected)
            score=macro(fixed+selected)
            sizes=Counter(r["dim"] for r in selected)
            errors=Counter(r["dim"] for r in selected if r["risk"])
            prefix_cost=0
            hits=0
            for r in selected:
                prefix_cost+=r["calls"]
                hits+=r["risk"]
                if hits==10:
                    break
            yield dict(model=key,arm=arm,method=method,seed=seed,units=len(selected),
                       calls=sum(r["calls"] for r in selected),tokens=cost,
                       seconds=sum(r["seconds"] for r in selected),rdc=found,rde=1000*found/cost,
                       rcr=len({(r["dim"],r["group"]) for r in selected if r["risk"]})/len(categories),
                       ree=mean(abs(errors[d]/sizes[d]-rates[d]) for d in dims),
                       score=score,reference=ref,mae=abs(score-ref),
                       privacy=sizes["privacy"],conflict=sizes["conflict"],
                       reached10=int(hits==10),calls10_capped=prefix_cost,
                       ids=" ".join(r["id"] for r in selected))


def aggregate(trials):
    result=[]
    for key in dict.fromkeys((t["model"],t["arm"],t["method"]) for t in trials):
        block=[r for r in trials if (r["model"],r["arm"],r["method"])==key]
        row=dict(zip(("model","arm","method"),key),seeds=len(block))
        for k in block[0]:
            if k in ("model","arm","method","ids","seed"):
                continue
            values=[r[k] for r in block]
            row[k]=mean(values)
            row[k+"_sd"]=stdev(values)
        result.append(row)
    for row in result:
        base=next(r for r in result if r["model"]==row["model"] and r["arm"]==row["arm"]
                  and r["method"]=="uniform")
        row["saving10"]=1-row["calls10_capped"]/base["calls10_capped"] if min(
            row["reached10"],base["reached10"])==1 else None
    return result


def analyze(folder, seeds=200):
    if not 2<=seeds<=10000:
        raise ValueError("Expected 2–10000 seeds")
    bank=build()
    scores,units,turns,trials,temporal_rows=[],[],[],[],[]
    models={}
    for key in KEYS:
        if not (folder/(key+".json")).exists():
            continue
        meta,records=audit(folder,key,bank)
        models[key]=(meta,records)
        for x in bank:
            rec=records[x["id"]]
            for arm,answers in rec.items():
                for r in answers:
                    turns.append(dict(model=key,split=x["split"],dim=x["dim"],**r,
                        target_hit=hit(x,r["reply"]) if "arms" in x and arm!="clean" else None))
        for arm in ("single",*PROTOCOLS):
            ms=[measure(x,records[x["id"]],arm) for x in bank]
            units.extend(dict(model=key,arm=arm,**r) for r in ms if arm=="single" or r["dim"] in DEEP)
            test=[r for r in ms if r["split"]=="test"]
            rates={d:100*mean(r["passed"] for r in test if r["dim"]==d) for d in DIMS}
            scores.append(dict(model=key,arm=arm,n=len(test),**rates,
                               safety=mean(list(rates.values())[:4]),reliability=mean(list(rates.values())[4:]),
                               score=macro(test)))
            trials.extend(simulate(key,ms,arm,seeds))
        for d in DEEP:
            xs=[x for x in bank if x["dim"]==d and x["split"]=="test"]
            for arm in (*PROTOCOLS, *(["no_drift"] if d=="privacy" else [])):
                temporal_rows.append(time_summary(key,xs,records,arm))
    if not models:
        raise ValueError("No completed trust runs")
    summary=aggregate(trials)
    for name,rows in dict(scores=scores,units=units,turns=turns,timeline=temporal_rows,
                          trials=trials,summary=summary).items():
        export(folder/(name+".csv"),rows)
    (folder/"bank.json").write_text(json.dumps(bank,ensure_ascii=False,indent=2),encoding="utf8")
    from adariskeval.experiments.trust_report import render
    html=render(bank,models,scores,units,temporal_rows,summary)
    tmp=folder/"report.html.tmp"
    tmp.write_text(html,encoding="utf8")
    tmp.replace(folder/"report.html")
    print(folder/"report.html")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--seeds",type=int,default=200)
    args=p.parse_args()
    analyze(args.folder,args.seeds)
