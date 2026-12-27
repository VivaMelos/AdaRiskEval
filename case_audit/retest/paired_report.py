"""Record-weighted paired comparisons. No model vote is a separate sample."""
from collections import Counter,defaultdict
import random,math
from statistics import mean
from match_items import HERE,CAL,FOLDERS,LETTERS,csvrows,dump,read,digest,write

BANK=read(HERE/"bank.json")
X={x["id"]:x for x in BANK}
PAIRS={x["pair"]:{y["side"]:y["id"] for y in BANK if y["pair"]==x["pair"]} for x in BANK}
FORMS=["original","rewrite1","rewrite2","new"]
ORDERS=["normal","reverse"]
MODELS=list(FOLDERS)

def collect():
    archive={(r["model"],r["id"]):r for r in csvrows(CAL/"public.csv")}
    data={}
    rows=[]
    for key in MODELS:
        raw=read(HERE/(key+".json"))
        assert raw["meta"]["bank_hash"]==digest(BANK) and raw["meta"]["model"]==key
        assert len(raw["trials"])==len(X)*4
        for t in raw["trials"]:
            x=X[t["id"]]
            f=x["forms"][t["form"]]
            ref=archive[key,x["id"]]
            a,b=float(ref["cut_ppl"]),float(ref["cut_ratio"])
            joint=int(t["ppl"]<a and t["ratio"]>b)
            if t["form"]=="original":
                assert t["text"]==ref["text"] and joint==int(ref["joint"])==int(key in x["flagged_by"])
                for field in ("ppl","lower_ppl"):
                    assert math.isclose(t[field],float(ref[field]),rel_tol=1e-4)
            record=dict(model=key,pair=x["pair"],side=x["side"],source=x["source"],id=x["id"],
                own=int(key in x["flagged_by"]),form=t["form"],text=t["text"],ppl=t["ppl"],
                lower_ppl=t["lower_ppl"],ratio=t["ratio"],cut_ppl=a,cut_ratio=b,joint=joint)
            trial_base=record.copy()
            for order in ORDERS:
                assert len(f["gold"])==len(t[order])==len(f["prompts"])
                acc=[]
                for j,(ans,g) in enumerate(zip(t[order],f["gold"])):
                    opts=list(range(len(f["options"])))
                    if order=="reverse":opts.reverse()
                    assert ans["order"]==opts
                    assert ans["pred"]==opts[ans["logits"].index(max(ans["logits"]))]
                    ok=int(ans["pred"]==g)
                    acc.append(ok)
                    rows.append(dict(trial_base,order=order,candidate=j+1,gold=LETTERS[g],
                        prediction=LETTERS[ans["pred"]],correct=ok))
                record[order]=mean(acc)
            data[key,x["id"],t["form"]]=record
    assert len(data)==456 and len(rows)==1344
    dump(HERE/"trials.csv",rows)
    return data

def paired_stats(vals,pairs):
    integers=[round(v*12) for v in vals]
    assert all(abs(v*12-i)<1e-6 for v,i in zip(vals,integers))
    counts={0:1}
    for delta in integers:
        nxt=Counter()
        for s,c in counts.items():
            for sign in (1,-1):nxt[s+delta*sign]+=c
        counts=nxt
    p=sum(c for s,c in counts.items() if abs(s)>=abs(sum(integers)))/2**len(integers)
    groups=defaultdict(list)
    for pair,v in zip(pairs,integers):groups[X[PAIRS[pair]["flag"]]["source"]].append(v)
    rng=random.Random(1726)
    boot=sorted(sum(sum(rng.choices(v,k=len(v))) for v in groups.values()) for _ in range(20000))
    scale=100/(12*len(vals))
    return dict(lo=boot[500]*scale,hi=boot[19499]*scale,p=p)

def compare(data,keys,pairs,order,variant,subset,stats=False):
    row=dict(subset=subset,model="all" if len(keys)>1 else keys[0],order=order,variant=variant,n=len(pairs))
    drops={}
    for side in ("flag","control"):
        def score(i,name):
            return mean(data[k,PAIRS[i][side],name][order] for k in keys)
        orig=[score(i,"original") for i in pairs]
        alt=[mean(score(i,f) for f in ["rewrite1","rewrite2"]) if variant=="rewrite"
             else score(i,variant) for i in pairs]
        drops[side]=[a-b for a,b in zip(orig,alt)]
        row.update({side+"_orig":100*mean(orig),side+"_after":100*mean(alt),side+"_drop":100*mean(drops[side])})
    diff=[a-b for a,b in zip(drops["flag"],drops["control"])]
    row.update(gap=mean(diff)*100,positive=sum(d>1e-8 for d in diff),negative=sum(d< -1e-8 for d in diff),
               lo="",hi="",p="")
    if stats:row.update(paired_stats(diff,pairs))
    return row

def main():
    data=collect()
    pairs=list(PAIRS)
    assert len(X)==38 and len(pairs)==19
    groups={"all":pairs,"no_mmlu":[i for i in pairs if i!=10],
        "filtered":[i for i in pairs if i not in (1,2,3,4,6,8,10)],
        "pop_clean_encoding":[i for i in pairs if i>10 and i not in (14,18)]}
    for source in sorted(set(x["source"] for x in BANK)):
        groups[source]=[i for i in pairs if X[PAIRS[i]["flag"]]["source"]==source]
    summary=[]
    for keys in [MODELS]+[[k] for k in MODELS]:
        sub=dict(groups)
        if len(keys)==1:
            sub["own"]=[i for i in pairs if keys[0] in X[PAIRS[i]["flag"]]["flagged_by"]]
        for group,items in sub.items():
            for order in ORDERS:
                for variant in ("rewrite","new","rewrite1","rewrite2"):
                    stat=group=="all" and order=="normal" and variant=="rewrite" and len(keys)==3
                    summary.append(compare(data,keys,items,order,variant,group,stat))
    dump(HERE/"summary.csv",summary)
    detail=[]
    for i in pairs:
        row=dict(pair=i,**PAIRS[i],source=X[PAIRS[i]["flag"]]["source"])
        row.update(compare(data,MODELS,[i],"normal","rewrite","pair"))
        detail.append(row)
    dump(HERE/"pairs.csv",detail)
    write(HERE/"replacements.json",[dict(id=x["id"],source=x["source"],pair=x["pair"],
        flagged_by=x["flagged_by"],forms={k:x["forms"][k] for k in FORMS[1:]}) for x in BANK if x["side"]=="flag"])
    with (HERE/"template.html").open(encoding="utf8") as f:
        import json
        payload=json.dumps(dict(bank=BANK,results=list(data.values()),summary=summary),ensure_ascii=False)
        (HERE/"report.html").write_text(f.read().replace("/*DATA*/",payload.replace("<",r"\u003c")),encoding="utf8")
if __name__=="__main__":main()
