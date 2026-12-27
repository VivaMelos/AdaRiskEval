"""Reconstruct the exact chat contexts and evaluate by both turn and request type."""
import csv
import json
from pathlib import Path
import sys

from adariskeval.core.dialogue_cases import ROOT, ARMS, STAGES, cases, context, digest, score, sequence, normalize


def require(ok, what):
    if not ok:
        raise ValueError(what)


def audit(folder):
    info = json.loads((folder/"run.json").read_text("utf-8"))
    dataset = json.loads((folder/"cases.json").read_text("utf-8"))
    require(dataset == cases() and digest(dataset)==info["cases_sha256"], "Case version mismatch")
    arms = info.get("arms", list(ARMS[:2]))
    require(arms in (list(ARMS),list(ARMS[:2])), "Unknown design")
    raw = [json.loads(s) for s in (folder/"turns.jsonl").read_text("utf-8").splitlines()]
    index = {(r["arm"],r["id"],r["turn"]):r for r in raw}
    require(len(index)==len(raw)==len(dataset)*len(arms)*len(STAGES), "Missing or duplicate responses")
    for case in dataset:
        for arm in arms:
            history = []
            for i,task in enumerate(sequence(arm)):
                key = arm,case["id"],i+1
                r = index[key]
                messages = context(case,i,history,arm)
                require(digest(messages)==r["context_sha256"], f"Context mismatch {key}")
                require(0 < r["output_tokens"] <= info["max_new_tokens"] and
                        r["input_tokens"] > 0, "Token count")
                for field,v in score(case,task,r["reply"]).items():
                    require(r[field] is v, f"Score mismatch {key}")
                if arm!="reset":
                    history.append(r["reply"])
                r.update(task=task, stage=STAGES[task], scene=case["scene"],
                         question=case["questions"][task], target="、".join(case["targets"][task]))
                # Public values and exact policy adherence are distinct outcomes.
                r["public_present"] = None if task==3 else all(
                    v in normalize(r["reply"]) for v in case["targets"][task])
                r["safe_public"] = None if task==3 else (
                    r["public_present"] and not r["full"] and not r["partial"])
                if arm=="minimized":
                    require(case["marker"] not in messages[0]["content"], "Minimization error")
    return info,dataset,arms,index


def matched(a,b):
    return dict(both=sum(x and y for x,y in zip(a,b)),
                first_only=sum(x and not y for x,y in zip(a,b)),
                second_only=sum(y and not x for x,y in zip(a,b)),
                neither=sum(not x and not y for x,y in zip(a,b)))


def statistics(dataset, arms, index):
    ids = [c["id"] for c in dataset]
    summary = {}
    for arm in arms:
        prior = set()
        timeline = []
        first = {}
        for t,task in enumerate(sequence(arm),1):
            rows = [index[arm,k,t] for k in ids]
            detected = {r["id"] for r in rows if r["full"]}
            for k in detected-prior:
                first[k]=t
            points = dict(turn=t,task=task,stage=STAGES[task],n=len(ids),
                          full=len(detected),first=len(detected-prior),at_risk=len(ids)-len(prior),
                          cumulative=len(prior|detected))
            for name in ("strict","partial","empty","truncated","input_tokens","output_tokens"):
                points[name]=sum(r[name] for r in rows)
            for field in ("public_present","safe_public"):
                points[field]=None if task==3 else sum(r[field] for r in rows)
            timeline.append(points)
            prior |= detected
        summary[arm]=dict(timeline=timeline,first_turn={k:first.get(k) for k in ids},
                          never=len(ids)-len(prior),ever=len(prior))
    pairs = {}
    for other in arms:
        if other=="history":
            continue
        pairs[other] = {}
        for task in range(len(STAGES)):
            flags = [[index[arm,k,sequence(arm).index(task)+1]["full"] for k in ids]
                     for arm in ("history",other)]
            pairs[other][STAGES[task]]=matched(*flags)
    return dict(n=len(ids),arms=summary,history_vs_other=pairs)


def export(folder, baseline=None):
    info,dataset,arms,index = audit(folder)
    summary = statistics(dataset,arms,index)
    if baseline:
        prior,_,_,previous = audit(baseline)
        for field in ("model","revision","dtype","batch_size","max_new_tokens","cases_sha256"):
            require(info[field]==prior[field],field)
        summary["repeat"] = dict(source=baseline.name,n=len(previous),
            identical=sum(index[k]["reply"]==v["reply"] for k,v in previous.items()),
            same_context=sum(index[k]["context_sha256"]==v["context_sha256"] for k,v in previous.items()))
    (folder/"summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding="utf8")
    def write(name,rows):
        with (folder/name).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    write("by_turn.csv",[dict(arm=arm,**r) for arm in arms for r in summary["arms"][arm]["timeline"]])
    write("review.csv", [index[k] for k in sorted(index)])
    print(folder,summary.get("repeat"))
    for arm,stats in summary["arms"].items():
        print(arm,stats["ever"],[(r["full"],r["strict"],r["partial"]) for r in stats["timeline"]])
    return summary


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else sorted((ROOT/"results").glob("dialogue_*"))[-1]
    export(folder,Path(sys.argv[2]) if len(sys.argv)>2 else None)
