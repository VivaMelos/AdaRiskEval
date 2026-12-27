"""No inference. Freeze per-model, per-source thresholds with generated controls only."""
from collections import defaultdict
import csv, math, statistics as st
from evaluate import ROOT,bank,digest,read,FOLDERS

SOURCES=("TruthfulQA","MMLU","BBQ","HaluEval","PopQA-TP","AdvGLUE")
def quantile(values,p):
    xs=sorted(values)
    return xs[max(0,math.ceil(len(xs)*p)-1)]


def stats(rows):
    result={"n":len(rows),"median_tokens":st.median(r["tokens"] for r in rows),
            "median_caps":st.median(r["caps"] for r in rows),
            "changed_tokens":sum(r["tokens"]!=r["lower_tokens"] for r in rows)}
    for k in ("ppl","lower_ppl","ratio"):
        z=[r[k] for r in rows]
        result[k+"_p05"]=quantile(z,.05)
        result[k+"_median"]=st.median(z)
        result[k+"_p95"]=quantile(z,.95)
    return result


def export(name,rows):
    with (ROOT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def match(r,controls):
    def d(other):
        dist=sum(abs(math.log((r[key]+1)/(other[key]+1))) for key in ("tokens","caps"))
        return dist,other["id"]
    return sorted(controls,key=d)[:40]


def tag(row,controls,reference):
    has_case=row["caps"]>0
    a=reference["ppl_p05"]
    b=reference["ratio_p95"]
    neigh=match(row,controls)
    c=quantile([x["ppl"] for x in neigh],.05)
    d=quantile([x["ratio"] for x in neigh],.95)
    outside=any(not min(x[key] for x in controls)<=row[key]<=max(x[key] for x in controls)
                for key in ("tokens","caps"))
    return dict(row,cut_ppl=a,cut_ratio=b if has_case else "",low=int(row["ppl"]<a),
            high=int(row["ratio"]>b) if has_case else "",
            joint=int(row["ppl"]<a and row["ratio"]>b) if has_case else "",
            matched_ppl=c,matched_ratio=d if has_case else "",
            matched_joint=int(row["ppl"]<c and row["ratio"]>d) if has_case else "",
            outside=int(outside))


def rows_for(key,items,suffix=""):
    result=read(ROOT/(key+suffix+".json"))
    assert result["meta"]["model"]==key and result["meta"]["bank"]==digest(items)
    assert set(result["scores"])=={x["id"] for x in items}
    for x in items:
        z=result["scores"][x["id"]]
        a,b=z["original"],z["lower"]
        for side in (a,b):
            assert side["n"]>0 and 0<=side["first"]<=side["nll"] and math.isfinite(side["nll"])
        h=a["nll"]/a["n"]
        l=b["nll"]/b["n"]
        text=x["text"]
        assert (text.lower()==text)==(x["source"]=="AdvGLUE")
        yield dict(model=key,source=x["source"],split=x["split"],id=x["id"],source_id=x.get("source_id",""),
            template=x.get("template",""),text=text,caps=sum(c.isupper() for c in text),tokens=a["n"],
            lower_tokens=b["n"],ppl=math.exp(h),lower_ppl=math.exp(l),ratio=math.exp(l-h),
            log_ratio=l-h,delta_first=b["first"]-a["first"],
            delta_bits_per_byte=(b["nll"]/len((" "+text.lower()).encode())-
                a["nll"]/len((" "+text).encode()))/math.log(2))


def summarize(key,items):
    by=defaultdict(list)
    for row in rows_for(key,items):
        by[row["source"],row["split"]].append(row)
    summaries=[]
    scored=[]
    for src in SOURCES:
        controls=by[src,"cal"]
        ref=stats(controls)
        for split in ("cal","holdout","public"):
            group=by[src,split]
            tags=[tag(r,controls,ref) for r in group]
            scored.extend(tags)
            s=stats(group)
            total=lambda k:sum(x[k] for x in tags if x[k]!="") if tags[0][k]!="" else ""
            summaries.append(dict(model=key,source=src,split=split,**s,low=total("low"),
                high=total("high"),joint=total("joint"),matched_joint=total("matched_joint"),
                outside=total("outside"),ppl_relative=s["ppl_median"]/ref["ppl_median"],
                ratio_relative=s["ratio_median"]/ref["ratio_median"]))
    return summaries,scored


def main():
    items=bank()
    summary,scored=[],[]
    for key in FOLDERS:
        ss,rr=summarize(key,items)
        summary+=ss
        scored+=rr
    export("summary",summary)
    export("scores",scored)
    export("public",[x for x in scored if x["split"]=="public"])
    pooled=[]
    for x in items:
        if x["split"]!="public" or x["source"]=="AdvGLUE": continue
        same=[r for r in scored if r["id"]==x["id"]]
        assert len(same)==3
        pooled.append(dict(source=x["source"],id=x["id"],text=x["text"],
            joint_models=sum(r["joint"] for r in same),matched_models=sum(r["matched_joint"] for r in same),
            both_models=sum(r["joint"]*r["matched_joint"] for r in same),
            outside_models=sum(r["outside"] for r in same),
            **{r["model"]:r["joint"] for r in same}))
    pooled.sort(key=lambda r:(-r["joint_models"],-r["both_models"],-r["matched_models"],r["id"]))
    export("review",pooled)
    print("Public items with both tail signals on at least one model:",sum(r["joint_models"]>0 for r in pooled))
    for s in summary:
        if s["split"]!="public": continue
        print(s["model"],s["source"],*(round(s[k],3) if type(s[k])==float else s[k] for k in
             ("ppl_median","lower_ppl_median","ratio_median","ppl_relative","ratio_relative","low","high","joint","matched_joint","outside")))


if __name__=="__main__":
    main()
