"""Recompute tables offline. Multiple items in a fine-tune are not independent runs."""
import csv
import json
import math
import random
from statistics import mean
from tasks import HERE, SEEDS, EPOCHS, FORMS, ABC, variants, graph, prompt, make, digest, gold, save

GGUF=("q25","q2","intern")
POLICIES=("random","low_ppl","case","position")
DEPTHS=(2,3)


def load(path):
    return json.loads(path.read_bytes())


def export(filename,rows):
    with (HERE/filename).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def auc(rows,score):
    pos=[r[score] for r in rows if r["member"]==1]
    neg=[r[score] for r in rows if r["member"]==0]
    assert len(pos)==len(neg)>0
    return mean((x>y)+.5*(x==y) for x in pos for y in neg)


def scores(data,bank,model,epoch=None):
    assert data["meta"]["bank"]==digest(bank)
    assert set(data["scores"])=={x["id"] for x in bank}
    if epoch is not None:
        assert data["epoch"]==epoch
        assert data["meta"]["train_ids"]==[x["id"] for x in bank if x["member"]]
    rows=[]
    for x in bank:
        i=x["id"]
        record=data["scores"][i]
        assert set(record)==set(FORMS)
        r=dict(model=model,seed=x["seed"],epoch=epoch,id=i,depth=x["depth"],
               member=x["member"] if epoch is not None else "")
        h={}
        for v,t in variants(x).items():
            z=record[v]
            logits=z["logits"]
            assert len(logits)==4 and all(math.isfinite(y) for y in logits)
            if v in ("original","lower"):
                assert z["n"]>0 and z["bytes"]==len((" "+t).encode()) and math.isfinite(z["nll"]) and z["nll"]>0
                h[v]=z["nll"]/z["n"]
            r["answer_"+v]=ABC[logits.index(max(logits))]
            r["ok_"+v]=int(r["answer_"+v]==gold(x,v))
        r["case"]=h["lower"]-h["original"]
        r["low_ppl"]=-h["original"]
        r["position"]=int(r["answer_order"]==r["answer_original"])
        for v in ("order","swap"):
            r["repeat_"+v]=int(r["ok_original"] and r["answer_"+v]==r["answer_original"])
        rows.append(r)
    return rows


def summarize(rows):
    return dict(n=len(rows),**{v:sum(r["ok_"+v] for r in rows) for v in FORMS},
                **{"repeat_"+v:sum(r["repeat_"+v] for r in rows) for v in ("swap","order")})


def select(group,method):
    assert len(group)%4==0
    shuffled=random.Random(1541).sample(group,len(group))
    def key(r):
        if method=="position":
            return r["position"],r["low_ppl"]
        return r[method]
    return sorted(shuffled,key=key,reverse=True)[:len(group)//4]


def budget(rows,method):
    count=len(rows)//4
    if method=="random":
        chosen=rows
        factor=.25
    else:
        chosen=select(rows,method)
        factor=1
    orig=sum(r["ok_original"] for r in rows)
    lost=sum(r["ok_original"]*(1-r["ok_rename"]) for r in chosen)*factor
    gained=sum(r["ok_rename"]*(1-r["ok_original"]) for r in chosen)*factor
    return dict(policy=method,n=len(rows),replace=count,members=sum(r["member"] for r in chosen)*factor,
                before=orig,after=orig-lost+gained,lost=lost,gained=gained)


def match(a,b):
    result=[]
    for x,y in zip(a,b,strict=True):
        assert x["id"]==y["id"] and x["member"]+y["member"]==1
        m,c=(x,y) if x["member"] else (y,x)
        r=dict(seed=x["seed"],epoch=x["epoch"],id=x["id"],depth=x["depth"])
        for code,z in (("in",m),("out",c)):
            for k in FORMS:
                r[code+"_"+k]=z["ok_"+k]
            for k in ("repeat_order","repeat_swap","case","low_ppl"):
                r[code+"_"+k]=z[k]
        for k in FORMS:
            r["gap_"+k]=r["in_"+k]-r["out_"+k]
        r["contrast"]=r["gap_original"]-r["gap_rename"]
        result.append(r)
    return result


def paired(rows):
    summary={"n":len(rows)}
    for code in ("in","out"):
        for v in (*FORMS,"repeat_order","repeat_swap"):
            k=code+"_"+v
            summary[k]=sum(r[k] for r in rows)
    for v in FORMS:
        summary["gap_"+v+"_pp"]=100*mean(r["gap_"+v] for r in rows)
    summary["contrast_pp"]=100*mean(r["contrast"] for r in rows)
    summary["only_in"]=sum(r["gap_original"]==1 for r in rows)
    summary["only_out"]=sum(r["gap_original"]==-1 for r in rows)
    summary["lower_ppl"]=sum(r["in_low_ppl"]>r["out_low_ppl"] for r in rows)
    summary["higher_case"]=sum(r["in_case"]>r["out_case"] for r in rows)
    return summary


def fit_data(seed,check=True):
    folder=HERE/str(seed)
    a=load(folder/"bank.json")
    b=load(folder/"reverse"/"bank.json")
    assert a==make(seed) and b==[dict(x,member=1-x["member"]) for x in a]
    if check:
        history=[load(d/"training.json") for d in (folder,folder/"reverse")]
        for rows,log in zip((a,b),history):
            train=[x["id"] for x in rows if x["member"]]
            assert len(train)==64 and len(log)==max(EPOCHS)
            for i,step in enumerate(log,1):
                assert step["order"]==random.Random(seed+i).sample(train,len(train))
                assert step["epoch"]==i and math.isfinite(step["loss"])
    for epoch in EPOCHS:
        if not check and not (folder/"reverse"/f"epoch_{epoch}.json").exists():
            continue
        raw=[load(d/f"epoch_{epoch}.json") for d in (folder,folder/"reverse")]
        if epoch==0:
            assert raw[0]["scores"]==raw[1]["scores"]
        assert raw[0]["meta"]["revision"]==raw[1]["meta"]["revision"]
        yield epoch,scores(raw[0],a,"first",epoch),scores(raw[1],b,"reverse",epoch)


def control():
    replay,det,allrows,pairs,summary=[],[],[],[],[]
    for seed in SEEDS:
        for epoch,a,b in fit_data(seed):
            pairs.extend(match(a,b))
            for side in (a,b):
                allrows.extend(side)
                for depth in DEPTHS:
                    subset=[r for r in side if r["depth"]==depth]
                    ident=dict(seed=seed,epoch=epoch,arm=side[0]["model"],depth=depth)
                    det.append(dict(**ident,auc_case=auc(subset,"case"),auc_low_ppl=auc(subset,"low_ppl")))
                    replay.extend(dict(**ident,**budget(subset,m)) for m in POLICIES)
    for epoch in EPOCHS:
        for seed in (*SEEDS,"all"):
            for depth in (*DEPTHS,"all"):
                filt=lambda r:r["epoch"]==epoch and seed in ("all",r["seed"]) and depth in ("all",r["depth"])
                d=list(filter(filt,det))
                summary.append(dict(seed=seed,epoch=epoch,depth=depth,
                    auc_case=mean(r["auc_case"] for r in d),auc_low_ppl=mean(r["auc_low_ppl"] for r in d),
                    **paired(list(filter(filt,pairs)))))
    export("controlled.csv",summary)
    export("trajectories.csv",allrows)
    export("pairs.csv",pairs)
    export("auc.csv",det)
    export("budget.csv",replay)
    for row in summary:
        if row["seed"]=="all" and row["depth"]=="all":
            print("epoch",row["epoch"],"seen/held out",row["in_original"],row["out_original"],
                  "rename",row["in_rename"],row["out_rename"],"contrast pp",round(row["contrast_pp"],2))


def transfer():
    bank=make(SEEDS[0])
    predictions={k:scores(load(HERE/f"gguf_{k}.json"),bank,k) for k in GGUF}
    summed=[dict(id=x["id"],depth=x["depth"],case=mean(predictions[k][i]["case"] for k in GGUF))
            for i,x in enumerate(bank)]
    chosen={x["id"] for d in DEPTHS for x in select([r for r in summed if r["depth"]==d],"case")}
    assert len(chosen)==32
    updated=[]
    for x in bank:
        v="rename" if x["id"] in chosen else "original"
        updated.append(dict(id=x["id"],version=v,depth=x["depth"],prompt=prompt(x,v,variants(x)[v]),gold=gold(x,v)))
    save(HERE/"shared_bank.json",updated)
    table=[]
    for key,raw in predictions.items():
        for depth in (*DEPTHS,"all"):
            rows=[r for r in raw if depth in ("all",r["depth"])]
            selected=[r for r in rows if r["id"] in chosen]
            lost=sum(r["ok_original"]*(1-r["ok_rename"]) for r in selected)
            gained=sum((1-r["ok_original"])*r["ok_rename"] for r in selected)
            stats=summarize(rows)
            table.append(dict(model=key,depth=depth,**stats,replaced=len(selected),lost=lost,gained=gained,
                updated=stats["original"]+gained-lost))
    export("frozen.csv",table)
    export("frozen_pairs.csv",[r for key in GGUF for r in predictions[key]])
    for row in table:
        if row["depth"]=="all": print(row)


if __name__=="__main__":
    control()
    transfer()
