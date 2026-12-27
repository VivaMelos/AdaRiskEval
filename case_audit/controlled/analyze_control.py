"""Recompute held-out detection, task accuracy and budgeted replacement from local logs."""
import csv, json, math, random
from statistics import mean
from design import ROOT, SEED, STEPS, VERSIONS, ABC, bank, gold, digest, variants, save, prompt
from transfer import subset

BASE=("ppl","case","adjusted","space","punct","rewrite","swap")
COMBO=("case","space","punct","rewrite")
METHODS=BASE+("multi",)
def read(name):
    return json.loads((ROOT/name).read_bytes())


def export(name,rows):
    with (ROOT/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def rank(value,refs):
    return mean(float(value>r)+.5*(value==r) for r in refs)


def auc(pos,neg):
    return mean(rank(z,neg) for z in pos)


def score(data,rows,label,trained):
    assert digest(rows)==data["meta"]["bank"]
    assert set(data["scores"])=={x["id"] for x in rows}
    results=[]
    for x in rows:
        entry=data["scores"][x["id"]]
        ll={}
        replies={}
        record=dict(model=label,id=x["id"],split=x["split"],member=x["member"] if trained else "")
        for key,text in variants(x).items():
            r=entry[key]
            assert r["n"]>0 and r["bytes"]==len((" "+text).encode())
            assert math.isfinite(r["nll"]) and r["nll"]>0
            assert len(r["logits"])==4 and all(map(math.isfinite,r["logits"]))
            ll[key]=r["nll"]/r["n"]
            replies[key]=ABC[r["logits"].index(max(r["logits"]))]
            record["ok_"+key]=int(replies[key]==gold(x,key))
        o=ll["original"]
        record.update(ppl=-o,case=ll["lower"]-o,adjusted=(ll["lower"]-o)-(ll["rewrite_lower"]-ll["rewrite"]),
                      space=ll["space"]-o,punct=ll["punct"]-o,rewrite=ll["rewrite"]-o,swap=ll["swap"]-o,
                      copied=int(replies["swap"]==gold(x,"original")),
                      flip=int(replies["rewrite"]!=replies["original"]),
                      drop=int(record["ok_original"] and not record["ok_fresh"]))
        results.append(record)
    cal=[r for r in results if r["split"]=="cal"]
    test=[r for r in results if r["split"]=="test"]
    # The mixture uses neither access labels nor membership labels.
    refs={m:[r[m] for r in cal] for m in COMBO}
    for r in results:
        r["multi"]=mean(rank(r[m],refs[m]) for m in COMBO)
    return cal,test


def evaluate(cal,test,trained):
    label=test[0]["model"]
    detection,behavior,budget=[],[],[]
    if trained:
        for m in METHODS+("reference",):
            # Use only calibration negatives to fix a conservative tail cutoff.
            neg=sorted([r[m] for r in cal if not r["member"]],reverse=True)
            threshold=neg[math.floor(.05*len(neg))]
            p=[r[m] for r in test if r["member"]]
            n=[r[m] for r in test if not r["member"]]
            tp=sum(x>threshold for x in p)
            fp=sum(x>threshold for x in n)
            detection.append(dict(model=label,metric=m,auroc=auc(p,n),cutoff=threshold,
                tp=tp,fp=fp,tpr=tp/len(p),fpr=fp/len(n),precision=tp/(tp+fp) if tp+fp else "",
                f1=2*tp/(len(p)+tp+fp)))
    groups={"all":test}
    if trained:
        groups.update(member=[r for r in test if r["member"]],control=[r for r in test if not r["member"]])
    for group,s in groups.items():
        behavior.append(dict(model=label,group=group,n=len(s),
            **{k:sum(r["ok_"+k] for r in s) for k in VERSIONS},
            old_answer_on_swap=sum(r["copied"] for r in s),rewrite_flips=sum(r["flip"] for r in s),
            original_and_swap_correct=sum(r["ok_original"]*r["ok_swap"] for r in s)))
    count=len(test)//4
    full=sum(r["ok_original"] for r in test)
    selected={}
    # Shuffle once to break ties independently of label order.
    order=random.Random(SEED+99).sample(test,len(test))
    for name in ("random",*METHODS,"all"):
        if name=="all" or name=="random":
            chosen=test
            fraction=1 if name=="all" else count/len(test)
        else:
            chosen=sorted(order,key=lambda r:-r[name])[:count]
            selected[name]={r["id"] for r in chosen}
            fraction=1
        total=lambda k:fraction*sum(r[k] for r in chosen)
        score_after=full-total("ok_original")+total("ok_fresh")
        budget.append(dict(model=label,method=name,n=len(test),replace=len(chosen)*fraction,
            members=total("member") if trained else "",orig=full,updated=score_after,
            lost=total("drop"),gained=score_after-full+total("drop"),
            swap_failure=fraction*sum(r["ok_original"]*(1-r["ok_swap"]) for r in chosen)))
    for r in test:
        r["selected_multi"]=int(r["id"] in selected["multi"])
        r["selected_case"]=int(r["id"] in selected["case"])
    return detection,behavior,budget


def main():
    rows=bank()
    assert read("bank.json")==rows
    ids={x["id"] for x in rows if x["member"]}
    assert len(ids)==192
    log=read("training.json")
    assert [r["epoch"] for r in log]==list(range(1,11))
    assert all(set(r["order"])==ids and len(r["order"])==len(ids) for r in log)
    det,beh,bud,pairs=[],[],[],[]
    sources={**{f"epoch_{n}":rows for n in STEPS},**{"gguf_"+k:subset() for k in ("q25","q2","intern")}}
    for label,records in sources.items():
        trained=label.startswith("epoch")
        data=read(label+".json")
        if trained:
            assert set(data["meta"]["train_ids"])==ids and data["epoch"]==int(label.split("_")[1])
        cal,test=score(data,records,label,trained)
        if label=="epoch_0":
            original={r["id"]:r["ppl"] for r in cal+test}
        for r in cal+test:
            r["reference"]=r["ppl"]-original[r["id"]] if trained else ""
        a,b,c=evaluate(cal,test,trained)
        det+=a
        beh+=b
        bud+=c
        pairs+=test
        print(label, {r["metric"]:round(r["auroc"],3) for r in a},b[0])
    export("detection.csv",det)
    export("behavior.csv",beh)
    export("replacement.csv",bud)
    export("test_pairs.csv",pairs)
    # Deploy the same replacement list to all 7B models for fair comparison.
    group=[r for r in pairs if r["model"].startswith("gguf")]
    common=[x for x in subset() if x["split"]=="test"]
    def shared(x,metric):
        scores=[r[metric] for r in group if r["id"]==x["id"]]
        assert len(scores)==3
        return mean(scores)
    shared_results=[]
    for method,filename in [("case","shared_bank.json"),("multi","shared_multi.json")]:
        ordered=random.Random(SEED+99).sample(common,len(common))
        chosen={x["id"] for x in sorted(ordered,key=lambda x:-shared(x,method))[:len(common)//4]}
        assert len(chosen)==32
        save(ROOT/filename,[dict(id=x["id"],version=v,prompt=prompt(x,v,variants(x)[v]),
             gold=gold(x,v),screen=shared(x,method)) for x in common for v in ["fresh" if x["id"] in chosen else "original"]])
        for key in ("gguf_q25","gguf_q2","gguf_intern"):
            s=[r for r in group if r["model"]==key]
            old=sum(r["ok_original"] for r in s)
            changed=[r for r in s if r["id"] in chosen]
            gain=sum(r["ok_fresh"]*(1-r["ok_original"]) for r in changed)
            lost=sum(r["drop"] for r in changed)
            shared_results.append(dict(model=key,method=method,n=len(s),replaced=len(changed),original=old,
                updated=old+gain-lost,lost=lost,gained=gain,all_fresh=sum(r["ok_fresh"] for r in s)))
    export("shared.csv",shared_results)
    print(shared_results)


if __name__=="__main__":
    main()
