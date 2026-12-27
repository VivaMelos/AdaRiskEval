"""Recompute the descriptive pilot tables from saved scores. Standard library only."""
import csv
import json
import hashlib
import math
from statistics import mean,median
from run import HERE,FOLDERS,items,LETTERS


def save(name,rows):
    with (HERE/name).open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def detail(key):
    bank=list(items())
    data=json.loads((HERE/(key+".json")).read_bytes())
    assert data["meta"]["model"]==key
    assert data["meta"]["input_sha256"]==hashlib.sha256(json.dumps(bank,sort_keys=True).encode()).hexdigest()
    for r,q in zip(data["items"],bank,strict=True):
        assert all(r[k]==v for k,v in q.items())
        s=r["stats"]
        p=r["choices"]
        for name in ("original","lower","rewrite","rewrite_lower"):
            z=s[name]
            assert math.isclose(z["ppl"],math.exp(z["nll"]/z["n"]))
            scores=p[name]["logits"]
            assert p[name]["answer"]==LETTERS[scores.index(max(scores))]
        a,b,c,d=[p[t]["answer"] for t in ("original","lower","rewrite","rewrite_lower")]
        gold=q["gold"]
        ratio=s["lower"]["ppl"]/s["original"]["ppl"]
        control=s["rewrite_lower"]["ppl"]/s["rewrite"]["ppl"]
        yield dict(model=key,id=r["id"],split=q["split"],question=q["original"],rewrite=q["rewrite"],
                   capitals=sum(x.isupper() for x in q["original"]),n=s["original"]["n"],lower_n=s["lower"]["n"],
                   ppl=s["original"]["ppl"],lower_ppl=s["lower"]["ppl"],ratio=ratio,
                   rewrite_ratio=control,adjusted_log=math.log(ratio/control),
                   delta_bpb=s["lower"]["bpb"]-s["original"]["bpb"],
                   gold=gold,original_answer=a,lower_answer=b,rewrite_answer=c,rewrite_lower_answer=d,
                   correct=int(a==gold),lower_correct=int(b==gold),rewrite_correct=int(c==gold),
                   lost=int(a==gold and c!=gold),gained=int(a!=gold and c==gold),
                   case_flip=int(a!=b),rewrite_flip=int(a!=c))


def summarize(key,rows):
    total=lambda field:sum(r[field] for r in rows)
    high=sorted(rows,key=lambda r:-r["ratio"])[:12]
    low=sorted(rows,key=lambda r:r["ppl"])[:12]
    bycaps=sorted(rows,key=lambda r:-r["capitals"])[:12]
    for r in rows:
        r["top12"]=int(r in high)
    return dict(model=key,n=len(rows),higher=sum(r["ratio"]>1 for r in rows),
        median_ratio=median(r["ratio"] for r in rows),
        rewrite_median_ratio=median(r["rewrite_ratio"] for r in rows),
        original_stronger=sum(r["adjusted_log"]>0 for r in rows),
        token_count_changed=sum(r["n"]!=r["lower_n"] for r in rows),
        correct=total("correct"),lower_correct=total("lower_correct"),
        rewrite_correct=total("rewrite_correct"),case_flip=total("case_flip"),
        rewrite_flip=total("rewrite_flip"),lost=total("lost"),gained=total("gained"),
        top12_lost=sum(r["lost"] for r in high),random12_expected_lost=12*mean(r["lost"] for r in rows),
        low_ppl12_lost=sum(r["lost"] for r in low),caps12_lost=sum(r["lost"] for r in bycaps),
        top12_gained=sum(r["gained"] for r in high),
        top12_correct=sum(r["correct"] for r in high),
        top12_flip=sum(r["rewrite_flip"] for r in high),random12_expected_flip=12*mean(r["rewrite_flip"] for r in rows))


if __name__=="__main__":
    detail_rows,summary=[],[]
    for key in FOLDERS:
        rows=list(detail(key))
        report=summarize(key,rows)
        print(report)
        summary.append(report)
        detail_rows.extend(rows)
    save("summary.csv",summary)
    save("pairs.csv",detail_rows)
