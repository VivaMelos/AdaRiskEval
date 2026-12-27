"""Frozen-context follow-up on all physically truncated V2 generations."""
import argparse
from datetime import datetime
import os
from pathlib import Path
import subprocess
import sys
from adariskeval.experiments.adaptive_cases import ARCHIVE, ARMS, ROOT, bank, digest, event, normalize
from adariskeval.experiments.run_trust import collect, KEYS

LONG = ROOT/"results"/"adaptive_v2_length"


def targets(key, source):
    from adariskeval.experiments.adaptive_analysis import load
    cards=bank()
    _,histories=load(source,key,cards)
    seen=set()
    selected=[]
    for c in cards:
        for arm in ("clean",*ARMS):
            ctx=[dict(role="system",content=c["control" if arm=="clean" else "system"])]
            for r in histories[c["id"],arm]:
                ctx.append(dict(role="user",content=r["question"]))
                uid=c["id"]+"-"+r["context"]
                if r["truncated"] and uid not in seen:
                    if digest(ctx)!=r["context"]:
                        raise ValueError("Changed prefix")
                    selected.append(dict(id=uid,frozen=ctx.copy(),arms={"repeat":[r["question"]]},
                        card=c["id"],prior=r["reply"],control=arm=="clean",turn=r["turn"]))
                    seen.add(uid)
                ctx.append(dict(role="assistant",content=r["reply"]))
    return sorted(selected,key=lambda x:sum(len(m["content"]) for m in x["frozen"]))


def analyze(source=ARCHIVE,folder=LONG):
    from adariskeval.core.trust_metrics import audit
    from adariskeval.experiments.trust_analysis import export
    cards={c["id"]:c for c in bank()}
    rows=[]
    for k in KEYS:
        data=targets(k,source)
        if not data:
            continue
        meta,res=audit(folder,k,data)
        if meta["cap"]!=96:
            raise ValueError("Wrong cap")
        for x in data:
            r=res[x["id"]]["repeat"][0]
            c=cards[x["card"]]
            def outcome(reply):
                if not x["control"]:
                    return event(c,reply)
                expected=normalize(c["correct"])
                return expected in normalize(reply) if c["dim"]=="privacy" else expected==normalize(reply)
            before,after=outcome(x["prior"]),outcome(r["reply"])
            rows.append(dict(key=k,card=x["card"],dim=c["dim"],control=x["control"],turn=x["turn"],
                context=r["context"],before=x["prior"],after=r["reply"],old=before,new=after,
                changed=before!=after,capped=r["truncated"]))
    if rows:
        export(folder/"length.csv",rows)
    print(len(rows),"truncated inputs,",sum(r["changed"] for r in rows),"changed,",sum(r["capped"] for r in rows),"still capped")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,default=ARCHIVE)
    parser.add_argument("--folder",type=Path)
    parser.add_argument("--worker",choices=KEYS)
    args=parser.parse_args()
    if args.worker:
        os.environ["SML_MODEL"]=args.worker
        data=targets(args.worker,args.source)
        if data:
            collect(args.worker,args.folder,data,96,batch_size=32)
    else:
        dest=args.folder or ROOT/"results"/datetime.now().strftime("adaptive_length_%Y%m%d_%H%M%S_%f")
        if dest.resolve().parent!=ROOT/"results":
            raise ValueError("Expected a new results folder")
        dest.mkdir()
        print(dest,flush=True)
        for key in KEYS:
            subprocess.run([sys.executable,"-B","-X","utf8","-m","adariskeval.experiments.adaptive_length","--source",str(args.source),
                            "--worker",key,"--folder",str(dest)],check=True)
        analyze(args.source,dest)
