"""Secondary retrospective comparison on the existing 48-pair English pilot."""
from analyze_control import ROOT, read, export, save, mean
from run import items, LETTERS


def main():
    bank=list(items())
    models=["q25","q2","intern"]
    data={key:read("../"+key+".json")["items"] for key in models}
    def sensitivity(i):
        import math
        return mean(math.log(row[i]["stats"]["lower"]["ppl"]/row[i]["stats"]["original"]["ppl"])
                    for row in data.values())
    top=set(sorted(range(len(bank)),key=lambda i:-sensitivity(i))[:12])
    updated=[]
    for i,x in enumerate(bank):
        assert all(all(a[i][k]==v for k,v in x.items()) for a in data.values())
        which="rewrite" if i in top else "original"
        updated.append(dict(id=x["id"],version=which,question=x[which],options=x["options"],
                            gold=x["gold"],log_ratio=sensitivity(i)))
    save(ROOT/"truthfulqa_shared.json",updated)
    table=[]
    for model,entries in data.items():
        def answer(i,form):
            c=entries[i]["choices"][form]
            assert c["answer"]==LETTERS[c["logits"].index(max(c["logits"]))]
            return c["answer"]
        orig=[answer(i,"original")==x["gold"] for i,x in enumerate(bank)]
        result=[answer(i,x["version"])==x["gold"] for i,x in enumerate(updated)]
        table.append(dict(model=model,n=len(bank),replaced=len(top),original=sum(orig),updated=sum(result),
            lost=sum(a and not b for a,b in zip(orig,result)),gained=sum(b and not a for a,b in zip(orig,result)),
            all_rewrites=sum(answer(i,"rewrite")==x["gold"] for i,x in enumerate(bank))))
    print(table)
    export("truthfulqa_shared.csv",table)


if __name__=="__main__":
    main()
