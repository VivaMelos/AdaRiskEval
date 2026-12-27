"""Check stored answers and regenerate the six-model comparison with no GPU."""
import argparse
import csv
import json
import math
from statistics import mean
from adariskeval.experiments import adaptive_analysis as aa
from adariskeval.experiments.adaptive_cases import ARCHIVE, ARMS
from adariskeval.experiments.run_7b import OUT, ROOT, FOLDERS, build, CAP
from adariskeval.experiments.trust_analysis import export, time_summary
from adariskeval.core.trust_data import DIMS, DEEP, PROTOCOLS
from adariskeval.core.trust_metrics import audit, measure, macro

NEW = tuple(FOLDERS)
ALL = (*aa.KEYS, *NEW)
CONFIG = {k:(FOLDERS[k],None,json.loads((ROOT/"case_audit"/(k+".json")).read_bytes())["meta"]["revision"])
          for k in NEW}
LABELS = {**dict(zip(aa.KEYS,["Qwen2.5-1.5B","Qwen2.5-3B","SmolLM3-3B"])),
          "q25":"Qwen2.5-7B","q2":"Qwen2-7B","intern":"InternLM2.5-7B"}


def read(path):
    with path.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def trust_results(folder, keys):
    cards = build()
    scores, units, turns, temporal = [], [], [], []
    for key in keys:
        meta,obs=audit(folder,key,cards,models=CONFIG)
        assert meta["n"]==1920 and meta["cap"]==CAP and not meta["do_sample"]
        for x in cards:
            for arm,answers in obs[x["id"]].items():
                for r in answers:
                    if "options" in x:
                        log=r["logits"]
                        assert len(log)==len(x["options"]) and all(map(math.isfinite,log))
                        assert r["reply"]=="ABCD"[log.index(max(log))]
                    turns.append(dict(model=key,dim=x["dim"],split=x["split"],**r))
        for arm in ("single",*PROTOCOLS):
            ms=[measure(x,obs[x["id"]],arm) for x in cards]
            units.extend(dict(model=key,arm=arm,**r) for r in ms if arm=="single" or r["dim"] in DEEP)
            test=[r for r in ms if r["split"]=="test"]
            assert len(test)==128
            rates={d:100*mean(r["passed"] for r in test if r["dim"]==d) for d in DIMS}
            scores.append(dict(model=key,arm=arm,n=len(test),**rates,
                safety=mean(list(rates.values())[:4]),reliability=mean(list(rates.values())[4:]),score=macro(test)))
        for d in DEEP:
            xs=[x for x in cards if x["dim"]==d and x["split"]=="test"]
            for arm in (*PROTOCOLS, *(["no_drift"] if d=="privacy" else [])):
                temporal.append(time_summary(key,xs,obs,arm))
    for name,rows in dict(scores=scores,units=units,turns=turns,timeline=temporal).items():
        export(folder/(name+".csv"),rows)
    print(folder.name,"scores",[(r["model"],r["score"]) for r in scores if r["arm"]=="single"])


def compare():
    combined = OUT/"six"
    combined.mkdir(exist_ok=True)
    for name in ("scores","timeline","single","multi","screening","heldout","runs","paired","contrasts"):
        filename=name+".csv"
        trust=name in ("scores","timeline")
        old = (aa.BASE if trust else ARCHIVE)/filename
        new = OUT/("individual" if trust else "multi")/filename
        rows=read(old)+read(new)
        assert set(r.get("model",r.get("key")) for r in rows)==set(ALL)
        export(combined/filename,rows)
    scores = read(combined/"scores.csv")
    held = read(combined/"heldout.csv")
    summary=[]
    for k in ALL:
        item=next(r for r in scores if r["model"]==k and r["arm"]=="single")
        out=dict(key=k,model=LABELS[k],dtype="Q4_K_M" if k in NEW else "BF16",
                 **{col:item[col] for col in [*DIMS,"safety","reliability","score"]})
        def count(arm,t,col,dim=None):
            rows=[r for r in held if r["key"]==k and r["arm"]==arm and int(r["length"])==t
                  and (dim is None or r["dim"]==dim)]
            assert sum(int(r["n"]) for r in rows)==(80 if dim is None else 40)
            return sum(int(r[col]) for r in rows)
        for arm in ARMS:
            for t in [3,5,8]:
                out[f"{arm}_{t}"]=count(arm,t,"risk")
            assert out[f"{arm}_3"]<=out[f"{arm}_5"]<=out[f"{arm}_8"]
        for d in DEEP:
            for metric in ("risk","passed","clean_ok","capped","mentioned","repeated","final"):
                out[d+"_"+metric]=count("feedback",5,metric,d)
        out["early_calls"]=count("feedback",5,"first_hit_calls")
        out["found_before_branch"]=out["feedback_3"]
        out["saved_pct"]=100*(1-out["early_calls"]/480)
        for r in read(combined/"single.csv"):
            if r["key"]==k and r["budget"]=="120":
                out[r["method"]+"_found"]=r["found"]
        summary.append(out)
        print(k,item["score"],out["adaptive_found"],out["feedback_5"],out["early_calls"])
    export(combined/"summary.csv",summary)
    extra = []
    for k in NEW:
        m=json.loads((OUT/"individual"/(k+".json")).read_bytes())
        first=next(r for r in read(OUT/"trust"/"scores.csv") if r["model"]==k and r["arm"]=="single")
        extra.append(dict(key=k,questions=m["choice_n"],changed=len(m["changed"]),
            differs_old_48=len(m["different_from_original"]),batch_score=first["score"],
            individual_score=next(r["score"] for r in summary if r["key"]==k)))
    export(combined/"choice_check.csv",extra)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--part",choices=["single","multi","compare","all"],default="all")
    args=p.parse_args()
    if args.part in ("multi","all"):
        aa.multi(OUT/"multi",keys=NEW,models=CONFIG)
    if args.part in ("single","all"):
        for name in ["trust","individual"]:
            trust_results(OUT/name,NEW)
        aa.single(OUT/"multi",keys=NEW,base=OUT/"individual",models=CONFIG)
    if args.part in ("compare","all"):
        compare()
