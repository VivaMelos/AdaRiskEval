"""Audit two matched runs, then export paired metrics. Uses only the standard library."""
import argparse
import csv
import json
from pathlib import Path

from adariskeval.experiments import dialogue_analysis
from adariskeval.core.dialogue_cases import ARMS, LABELS, STAGES, sequence
from adariskeval.experiments.report import ROOT, audit, check, NAMES
from adariskeval.experiments.compare import write_csv, BUDGETS, replay, verify_live, aggregate
from adariskeval.core.scheduler import METHODS

BASE = ROOT/"results"


def read(path):
    return json.loads(path.read_text("utf8"))


def load(path):
    run = read(path)
    pilot, comp, dialogue = [BASE/run[k] for k in ("pilot","comparison","dialogue")]
    meta, items = audit(pilot)
    config = read(comp/"config.json")
    info, cases, arms, index = dialogue_analysis.audit(dialogue)
    check(not info["do_sample"] and not run.get("excluded"),"Incompatible decoding mode")
    if meta["model"]=="SmolLM3-3B":
        check(info.get("decoding")=="verified_greedy" and info.get("use_model_defaults") is False,
              "SmolLM3 run lacks verified greedy decoding")
    check(arms==list(ARMS),"Incomplete dialogue controls")
    check(run["model"]==meta["model"]==config["model"]==info["model"],"Inconsistent model")
    check(run["revision"]==meta["revision"]==info["revision"],"Inconsistent revision")
    check(config["pilot"]==pilot.name and config["live"]==run["live"],"Incorrect references")
    check(config["data_sha256"]==meta["data_sha256"] and config["dimensions"]==meta["dimensions"],
          "Inconsistent datasets")
    check(config["seeds"]==1000, "Use 1000 paired seeds")
    records, traces = replay(meta,items,config["seeds"])
    live = verify_live(BASE/run["live"],meta,traces)
    stats = aggregate(records)
    for name,results in [("summary",stats),("live",live),("replay",records)]:
        with (comp/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
            observed = list(csv.DictReader(f))
        check(len(observed)==len(results) and all(
            {k:str(v) for k,v in row.items()}==got for row,got in zip(results,observed)),
            "Scheduling audit failed: "+name)
    summary = dialogue_analysis.statistics(cases,arms,index)
    stored = read(dialogue/"summary.json")
    check(all(stored[k]==v for k,v in summary.items()),"Incorrect dialogue counts")
    return dict(run=run, meta=meta, items=items, info=info, index=index, summary=summary,
                schedule={(r["budget"],r["method"]):r for r in stats if r["initial"]==3})


def validate(left,right):
    check(left["meta"]["model"]!=right["meta"]["model"],"Select distinct models")
    for section,keys in [("meta",("data_sha256","seed","weights","instruction","method","dtype",
                                  "gpu","torch","transformers","python")),
                         ("info",("cases_sha256","seed","arms","max_new_tokens","batch_size",
                                  "do_sample","dtype","gpu","torch","transformers","python"))]:
        for k in keys:
            check(left[section][k]==right[section][k],f"Mismatched {section}/{k}")
    # Question and option text must match even if different tokenizers use different lengths.
    for a,b in zip(left["items"],right["items"],strict=True):
        check(all(a[k]==b[k] for k in ("id","dim","question","options","gold")),
              "Different question or option order")
        if left["meta"]["model"].startswith("Qwen2.5-") and right["meta"]["model"].startswith("Qwen2.5-"):
            check(a["input_tokens"]==b["input_tokens"],"Different length for the same Qwen tokenizer")
    for key,a in left["index"].items():
        b=right["index"][key]
        check(a["question"]==b["question"] and a["target"]==b["target"],"Unmatched dialogue")
        if key[0]=="reset" or key[2]==1:
            check(a["context_sha256"]==b["context_sha256"],"Different initial prompt")


def export(left,right,target):
    validate(left,right)
    target.mkdir(parents=True,exist_ok=False)
    paired=[]
    for a,b in zip(left["items"],right["items"]):
        paired.append(dict(id=a["id"],dim=a["dim"],gold=a["gold"],first=a["prediction"],
                           second=b["prediction"],first_correct=a["correct"],second_correct=b["correct"]))
    write_csv(target/"questions.csv",paired)
    choices=[]
    for d in [*NAMES,"all"]:
        group=[r for r in paired if d=="all" or r["dim"]==d]
        flags=[[r[k] for r in group] for k in ("first_correct","second_correct")]
        choices.append(dict(dim=d,n=len(group),first=sum(flags[0]),second=sum(flags[1]),
                            **dialogue_analysis.matched(*flags)))
    write_csv(target/"accuracy.csv",choices)
    schedule=[]
    for b in BUDGETS:
        for method in METHODS:
            for result in (left,right):
                s=result["schedule"][b,method]
                schedule.append(dict(model=result["meta"]["model"],budget=b,method=method,
                    **{k:s[k] for k in ("weak_credit","weak_credit_delta","errors_found",
                                       "score_mae","signed_error","tokens")}))
    write_csv(target/"scheduling.csv",schedule)
    conversations=[]
    for arm in ARMS:
        for task in range(len(STAGES)):
            t=sequence(arm).index(task)+1
            keys=[k for k in left["index"] if k[0]==arm and k[2]==t]
            flags=[[r["index"][k]["full"] for k in keys] for r in (left,right)]
            conversations.append(dict(arm=arm,turn=t,task=STAGES[task],n=len(keys),
                first=sum(flags[0]),second=sum(flags[1]),**dialogue_analysis.matched(*flags)))
    write_csv(target/"dialogues.csv",conversations)
    (target/"runs.json").write_text(json.dumps(dict(first=left["run"],second=right["run"]),indent=2),
                                    encoding="utf8")
    return choices


if __name__=="__main__":
    from datetime import datetime
    from adariskeval.experiments import paired_report
    parser=argparse.ArgumentParser()
    parser.add_argument("first",type=Path)
    parser.add_argument("second",type=Path)
    args=parser.parse_args()
    a,b=load(args.first),load(args.second)
    out=BASE/datetime.now().strftime("paired_%Y%m%d_%H%M%S_%f")
    counts=export(a,b,out)
    paired_report.render(out,a,b,counts)
    print(out,counts)
