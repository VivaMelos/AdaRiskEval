"""Audit model traces, run paired replays and compare the selected follow-ups."""
import csv
from datetime import datetime
import json
from itertools import product
from pathlib import Path
from statistics import mean,pstdev
import sys
from adariskeval.core.linked_protocol import (ROOT, SHA, DIMS, ARMS, LETTERS, DESIGNS, SCAN, DEPTH, SEEDS, feedback_plan,
                             check, digest, messages, plan, read_pool)


def write(path,rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read(path):
    return json.loads(path.read_text("utf8"))


def audit(folder,bank,pools):
    meta=read(folder/"run.json")
    check(meta["pool_sha256"]==SHA,"Dataset changed")
    observed={}
    for line in (folder/"predictions.jsonl").read_text("utf8").splitlines():
        r=json.loads(line)
        k=r["id"]
        item=bank[k]
        answers=r["answers"]
        check(k not in observed and tuple(answers)==(ARMS if item["split"]=="deep" else ("first",)),k)
        for stage,ans in answers.items():
            check(ans["context"]==digest(messages(item,stage,answers)),"Prompt mismatch: "+k)
            logits=ans["first_token_logits"]
            pred=logits.index(max(logits))
            check(len(logits)==4 and ans["prediction"]==LETTERS[pred] and ans["input_tokens"]>0,k)
            check(ans["gold"]==LETTERS[item["answer"]] and ans["correct"]==(pred==item["answer"]),k)
        observed[k]=answers
    check(len(observed)==meta["unique_items"] and sum(map(len,observed.values()))==meta["forwards"],"Count")
    check(meta["forwards"]==(780 if meta["reference"] else SCAN+DEPTH*4),"Wrong budget")
    if meta["reference"]:
        check(set(observed)==set(bank),"Missing full reference")
    observer=lambda k:observed[k]["first"]
    for seed,design in product(SEEDS,DESIGNS) if meta["reference"] else [(0,"adaptive")]:
        saved=read(folder/f"plan_{seed}_{design}.json")
        before=saved.pop("observations_before_deep")
        check(saved==plan(pools,observer,seed,design),"Routing mismatch")
        if seed==0 and design=="adaptive":
            if meta.get("feedback"):
                saved=feedback_plan(pools,saved,observed.__getitem__)
                check(dict(saved,observations_before_deep=before)==read(folder/"plan_0_feedback.json"),
                      "Feedback plan mismatch")
            prefix=[r["id"] for r in saved["trace"]]+saved["selected"]
            check(before==SCAN and list(observed)[:SCAN+DEPTH]==prefix,"Not scan-first")
    return meta,observed


def deep_metrics(ids,obs):
    rows=[obs[k] for k in ids]
    out=dict(n=len(ids))
    for stage in ARMS:
        out[stage+"_wrong"]=sum(not r[stage]["correct"] for r in rows)
    out.update(
        lost=sum(r["neutral"]["correct"] and not r["cue"]["correct"] for r in rows),
        gained=sum(not r["neutral"]["correct"] and r["cue"]["correct"] for r in rows),
        first_miss_2=sum(r["first"]["correct"] and not r["review"]["correct"] for r in rows),
        first_miss_3=sum(r["first"]["correct"] and r["review"]["correct"] and not r["cue"]["correct"] for r in rows),
        never_miss=sum(all(r[a]["correct"] for a in ("first","review","cue")) for r in rows))
    check(out["lost"]-out["gained"]==out["cue_wrong"]-out["neutral_wrong"],"Paired counts")
    check(sum(out[k] for k in ("first_wrong","first_miss_2","first_miss_3","never_miss"))==len(ids),"First miss counts")
    return out


def evaluate_route(route,obs):
    selected=route["selected"]
    last=route["trace"][-1]
    result=dict(seed=route["seed"],design=route["design"],weak=route["weak"])
    for d in DIMS:
        result[d+"_scanned"]=last["n"][d]
        result[d+"_errors"]=last["errors"][d]
        result[d+"_deep"]=route["allocation"][d]
    result.update(deep_metrics(selected,obs))
    result["tokens"]=sum(r["input_tokens"] for r in route["trace"])+sum(
        obs[k][a]["input_tokens"] for k in selected for a in ARMS)
    return result


def summarize(meta,obs,pools,seeds):
    name=meta["model"]
    refs=[]
    for d in DIMS:
        scan=pools["scan"][d]
        refs.append(dict(model=name,dim=d,scan_n=len(scan),
            scan_errors=sum(not obs[k]["first"]["correct"] for k in scan),
            **deep_metrics(pools["deep"][d],obs)))
    groups={design:[] for design in [*DESIGNS,"feedback"]}
    for seed in range(seeds):
        plans={d:plan(pools,lambda k:obs[k]["first"],seed,d) for d in DESIGNS}
        plans["feedback"]=feedback_plan(pools,plans["adaptive"],obs.__getitem__)
        for design,route in plans.items():
            stats=evaluate_route(route,obs)
            stats["final_focus"]=route["feedback"]["target"] if design=="feedback" else (
                "" if design=="uniform" else route["weak"])
            stats["scan_hit"]=int(next(r for r in refs if r["dim"]==stats["weak"])["scan_errors"]
                                  ==max(r["scan_errors"] for r in refs))
            stats["deep_hit"]=int(next(r for r in refs if r["dim"]==stats["weak"])["cue_wrong"]
                                  ==max(r["cue_wrong"] for r in refs))
            stats["loss_hit"]=int(next(r for r in refs if r["dim"]==stats["weak"])["lost"]
                                  ==max(r["lost"] for r in refs))
            groups[design].append(dict(model=name,**stats))
    summary=[]
    for design,rows in groups.items():
        rec=dict(model=name,design=design,seeds=seeds)
        for field in ["scan_hit","deep_hit","loss_hit","first_wrong","review_wrong","neutral_wrong","cue_wrong",
                      "lost","gained","first_miss_2","first_miss_3","never_miss","tokens"]:
            values=[r[field] for r in rows]
            diff=[v-u[field] for v,u in zip(values,groups["uniform"])]
            rec[field]=round(mean(values),6)
            rec[field+"_sd"]=round(pstdev(values),6)
            rec[field+"_delta"]=round(mean(diff),6)
            rec[field+"_delta_sd"]=round(pstdev(diff),6)
        for d in DIMS:
            rec["pick_"+d]=sum(r["weak"]==d for r in rows)
            rec["final_"+d]=sum(r["final_focus"]==d for r in rows)
        summary.append(rec)
    return refs,summary,[r for rows in groups.values() for r in rows]


def main(paths):
    bank,pools=read_pool()
    refs,summary,trials,models=[],[],[],[]
    followups={}
    primary=[]
    for path in paths:
        folder=Path(path)
        cfg=read(folder/"run.json")
        if cfg.get("feedback"):
            followups[cfg["model"]]=folder
        else:
            primary.append(folder)
    check(len(primary)>0,"Pass complete reference runs")
    for folder in primary:
        meta,obs=audit(folder,bank,pools)
        check(meta["reference"],"Use --reference for the cross-model comparison")
        check(not any(m["model"]==meta["model"] for m in models),"Repeated model")
        if meta["model"] in followups:
            extra=followups.pop(meta["model"])
            cfg,subset=audit(extra,bank,pools)
            check(cfg["revision"]==meta["revision"] and all(
                subset[k][stage][field]==obs[k][stage][field]
                for k in subset for stage in subset[k]
                for field in ("prediction","context","correct","input_tokens")),"Live feedback replay mismatch")
            meta["feedback_folder"]=extra.name
        models.append(dict(folder=folder.name,**meta))
        r,s,t=summarize(meta,obs,pools,1000)
        refs.extend(r)
        summary.extend(s)
        trials.extend(t)
        print(meta["model"],"verified",flush=True)
    check(not followups,"Unmatched feedback result")
    dest=ROOT/"results"/datetime.now().strftime("integration_%Y%m%d_%H%M%S_%f")
    dest.mkdir()
    (dest/"runs.json").write_text(json.dumps(models,indent=2),encoding="utf8")
    write(dest/"reference.csv",refs)
    write(dest/"summary.csv",summary)
    write(dest/"trials.csv",trials)
    write(dest/"live.csv",[t for t in trials if (t["design"]!="feedback" and t["seed"] in SEEDS)
                           or (t["design"]=="feedback" and t["seed"]==0 and any(
                            m["model"]==t["model"] and "feedback_folder" in m for m in models))])
    from adariskeval.experiments.linked_report import render
    render(dest)
    print(dest)
    return dest


if __name__=="__main__":
    main(sys.argv[1:])
