"""Role reversal. Compare each item in two complementary fine-tunes of the same base."""
from analyze_control import read,score,evaluate,export
from design import STEPS,bank


def main():
    rows=bank()
    rev=read("reverse/bank.json")
    assert rev==[dict(x,member=1-x["member"]) for x in rows]
    rev_ids={x["id"] for x in rev if x["member"]}
    history=read("reverse/training.json")
    assert len(history)==10 and all(set(r["order"])==rev_ids and len(r["order"])==192 for r in history)
    # The same matched pairs are delivered in the same order across trajectories.
    for first,second in zip(read("training.json"),history,strict=True):
        assert all(int(a[1:])^1==int(b[1:]) for a,b in zip(first["order"],second["order"],strict=True))
    results,details,rev_detection,rev_budget=[],[],[],[]
    for step in STEPS:
        label=f"epoch_{step}"
        first,second=read(label+".json"),read("reverse/"+label+".json")
        assert set(second["meta"]["train_ids"])==rev_ids
        assert first["epoch"]==second["epoch"]==step
        assert first["meta"]["revision"]==second["meta"]["revision"]
        cal1,t1=score(first,rows,label,True)
        cal2,t2=score(second,rev,label,True)
        if step==0:
            base1={r["id"]:r["ppl"] for r in cal1+t1}
            base2={r["id"]:r["ppl"] for r in cal2+t2}
        for r in cal1+t1:
            r["reference"]=r["ppl"]-base1[r["id"]]
        for r in cal2+t2:
            r["reference"]=r["ppl"]-base2[r["id"]]
        d1,_,b1=evaluate(cal1,t1,True)
        d2,_,b2=evaluate(cal2,t2,True)
        rev_detection.extend(d2)
        rev_budget.extend(b2)
        pairs=[]
        for a,b in zip(t1,t2,strict=True):
            assert a["id"]==b["id"] and a["member"]+b["member"]==1
            m,c=(a,b) if a["member"] else (b,a)
            pairs.append(dict(step=step,id=a["id"],trained_on_first=a["member"],
                nll_reduction=m["ppl"]-c["ppl"],case_gain=m["case"]-c["case"],
                seen=m["ok_original"],unseen=c["ok_original"],
                seen_fresh=m["ok_fresh"],unseen_fresh=c["ok_fresh"],
                seen_swap=m["ok_swap"],unseen_swap=c["ok_swap"]))
        details.extend(pairs)
        out=dict(step=step,n=len(pairs))
        for metric in ("ppl","case","multi","adjusted"):
            for side,d,bud in [("first",d1,b1),("second",d2,b2)]:
                out[metric+"_"+side]=next(r["auroc"] for r in d if r["metric"]==metric)
                out[metric+"_top64_"+side]=next(r["members"] for r in bud if r["method"]==metric)
        for k in ("seen","unseen","seen_fresh","unseen_fresh","seen_swap","unseen_swap"):
            out[k]=sum(r[k] for r in pairs)
        out.update(only_seen=sum(r["seen"]>r["unseen"] for r in pairs),
                   only_unseen=sum(r["seen"]<r["unseen"] for r in pairs),
                   lower_ppl=sum(r["nll_reduction"]>0 for r in pairs),
                   higher_case=sum(r["case_gain"]>0 for r in pairs))
        print(step,"AUROC",round(out["case_first"],3),round(out["case_second"],3),
              "correct",out["seen"],out["unseen"],"lower_ppl",out["lower_ppl"],"higher_case",out["higher_case"])
        results.append(out)
    export("crossover.csv",results)
    export("crossover_pairs.csv",details)
    export("reverse_detection.csv",rev_detection)
    export("reverse_replacement.csv",rev_budget)


if __name__=="__main__":
    main()
