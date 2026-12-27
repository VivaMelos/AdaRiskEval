"""Additional position counterbalancing, decided after inspecting selected questions."""
from evaluate import *
def main():
    raw=read("repair/positions_output.json")
    assert all(c["n"]==200 and c["max_logit_diff"]<.2 for c in raw["checks"].values())
    baseline=get()
    bank={r["id"]:r for r in read("bank.json") if r["split"]=="test"}
    scores={}
    for x in raw["scores"]:
        k=x["id"],x["tag"],x["shift"]
        assert x["pred"]==(x["logits"].index(max(x["logits"]))+x["shift"])%4
        scores[k]=int(x["pred"]==bank[x["id"]]["gold"])
    assert len(scores)==2400
    counts={br:sum(r["branch"]==br and r["flag"] for r in baseline) for br in "AB"}
    top=set()
    for br in "AB":
        choices=[r for r in csvread("trials.csv") if r["branch"]==br and r["epoch"]=="12" and r["split"]=="test"]
        top.update((br,r["id"]) for r in sorted(choices,key=lambda x:(float(x["ppl"]),x["id"]))[:counts[br]])
    letter=[]
    for name in ("trained","holdout","base"):
        group=[r for r in raw["scores"] if r["shift"] and ("base" if r["tag"]=="base" else
            "trained" if bank[r["id"]]["member_"+r["tag"][0]] else "holdout")==name]
        letter.append(dict(group=name,n=len(group),original_letter=sum((r["pred"]-r["shift"])%4==bank[r["id"]]["gold"] for r in group),
            correct=sum(r["pred"]==bank[r["id"]]["gold"] for r in group)))
    dump("repair/letters.csv",letter)
    detail=[]
    for r in baseline:
        i,br=r["id"],r["branch"]
        shift=[scores[i,br+"12",j] for j in range(4)]
        base=[scores[i,"base",j] for j in range(4)]
        # Anchor every zero shift to the same archived run as the main experiment.
        shift[0]=r["original"]
        base[0]=r["base_original"]
        z={k:r[k] for k in ("id","subject","pair","branch","member","flag","original","policy_rewrite","policy_new")}
        z.update(s1=shift[1],s2=shift[2],s3=shift[3],balanced=mean(shift),moved=mean(shift[1:]),
            base=base[0],base_balanced=mean(base),base_moved=mean(base[1:]),
            flag_balanced=mean(shift) if r["flag"] else shift[0],
            ppl_balanced=mean(shift) if (br,i) in top else shift[0],
            random_balanced=shift[0]+counts[br]/200*(mean(shift)-shift[0]),
            all_plus_new=r["new_avg"] if r["flag"] else mean(shift),
            all_plus_rewrite=r["rewrite_avg"] if r["flag"] else mean(shift))
        detail.append(z)
    table=[]
    for key in ("original","policy_rewrite","policy_new","flag_balanced","ppl_balanced","random_balanced","balanced",
                "moved","all_plus_rewrite","all_plus_new","base","base_balanced","base_moved","s1","s2","s3"):
        a,b=[rate([r for r in detail if r["member"]==m],key) for m in (1,0)]
        row=dict(policy=key,trained=a,holdout=b,gap=a-b,mixed=(a+b)/2,**reduction(detail,key))
        table.append(row)
        print(key,*[round(x,3) for x in list(row.values())[1:]])
    save("repair/positions_summary.json",table)
    dump("repair/positions.csv",table)
    dump("repair/positions_detail.csv",detail)
    comparisons=[]
    for first,second in [("policy_rewrite","policy_new"),("ppl_balanced","flag_balanced"),("flag_balanced","random_balanced")]:
        diffs=[dict(r,original=r[second]) for r in detail]
        comparisons.append(dict(first=first,second=second,**reduction(diffs,first)))
    dump("repair/contrasts.csv",comparisons)
if __name__=="__main__":main()
