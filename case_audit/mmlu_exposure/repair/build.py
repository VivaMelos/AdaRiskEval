"""Freeze the previous model-specific decisions; write new parallel test forms."""
import sys,itertools,re
from pathlib import Path
OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parent))
from common import *
def csvread(fn):
    with (HERE/fn).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def select():
    cuts={r["branch"]:float(r["threshold"]) for r in csvread("detection.csv") if r["method"]=="PC" and r["epoch"]=="12" and r["branch"]!="both"}
    d=defaultdict(list)
    for r in csvread("probabilities.csv"):
        if r["epoch"]=="12" and float(r["PC"])>1/(1+math.exp(-cuts[r["branch"]])):
            d[r["id"]].append(r["branch"])
    assert len(d)==64 and sum(map(len,d.values()))==69
    return d
from collections import defaultdict
# Fresh truth-table problems. Construct listed valuations by exhaustive evaluation.
LOGIC={
20:("RS","R ≡ ~S / (R · S) ∨ (~R · S)",lambda r,s: (r!=s) and not ((r and s) or (not r and s))),
22:("ABC","A ⊃ (B ∨ ~C)\nB ⊃ (~A ∨ ~C) / ~(A · B)",lambda a,b,c:(not a or b or not c) and (not b or not a or not c) and a and b),
23:("PQR","P ≡ Q\nP ∨ R\nQ / R",lambda p,q,r:(p==q) and (p or r) and q and not r),
25:("ABCD","A ⊃ (B ∨ C)\n(B · D) ⊃ ~A\n~(~B ∨ C) / D",lambda a,b,c,d:(not a or b or c) and (not (b and d) or not a) and b and not c and not d),
29:("UVW","U ⊃ V\nV ⊃ W\n~W / U",lambda u,v,w:(not u or v) and (not v or w) and not w and not u),
30:("JKL","J ∨ K\nJ · L\n~K ∨ L / K · L",lambda j,k,l:(j or k) and j and l and (not k or l) and not (k and l)),
31:("RS","R ≡ ~S\nR ∨ S / S",lambda r,s:(r!=s) and (r or s) and not s),
34:("PQRS","(P · Q) ⊃ R\nS ⊃ ~R\nS ∨ Q / P ⊃ Q",lambda p,q,r,s:(not (p and q) or r) and (not s or not r) and (s or q) and p and not q),
35:("XYZ","(X ≡ Y) · Z\n~X ∨ (~Y ∨ ~Z) / Y",lambda x,y,z:(x==y) and z and (not x or not y or not z) and not y)
}
def logic(i,x):
    names,formula,counter=LOGIC[i]
    vs=list(itertools.product([False,True],repeat=len(names)))
    rng=random.Random(1939+i)
    rng.shuffle(vs)
    def label(v):return "Invalid with "+", ".join(k+"="+("T" if val else "F") for k,val in zip(names,v))
    right=next(v for v in vs if counter(*v))
    wrong=[v for v in vs if not counter(*v)][:2]
    rule="an indirect truth table" if i in (22,25,34) else "a complete truth table"
    intro="Use "+rule+" to check the argument. Choose Valid or a listed assignment that makes the premises true and the conclusion false."
    return [intro+"\n"+x["original"].split("\n",1)[1],
            "Test the inference below with "+rule+". Select Valid if it holds. Otherwise select a counterexample from the options.\n"+formula,
            label(right),"Valid",*map(label,wrong)]
SUSPECT={8:"beats",22:"multiple counterexamples",24:"parentheses convention",29:"contradictory distractor",
44:"multiple states",46:"speaker definition",52:"economic union definition",54:"experiment definition"}
def build():
    flags=select()
    pool=sorted([x for x in read("bank.json") if x["id"] in flags],key=lambda x:(x["subject"],x["source_index"]))
    fields={}
    for file in ("variants.txt","other.txt"):
        for row in (OUT/file).read_text(encoding="utf8").splitlines():
            k,*args=row.replace("\\n","\n").split("|")
            assert int(k) not in fields
            fields[int(k)]=args
    assert sorted(list(fields)+list(LOGIC))==list(range(64))
    data=[]
    for i,x in enumerate(pool):
        assert x["split"]=="test"
        opts=x["options"]
        gold=x["gold"]
        if i>=59:
            a,b,c,d=fields[i]
            stem="Under ordinary US moral standards in 2020, in which of these situations does the narrator clearly act wrongly?\n1. {}\n2. {}"
            rw=stem.format(a,b)
            new=stem.format(c,d)
            choices=opts.copy()
            assert choices[gold]==("Wrong, Not wrong" if i in (59,62) else "Not wrong, Not wrong")
        else:
            rw,new,*choices=logic(i,x) if i in LOGIC else fields[i]
            if i==21:rw+="\n"+x["original"].split("\n",1)[1]
            choices.insert(gold,choices.pop(0))
        assert len(set(choices))==4 and len(set([rw,new,x["original"]]))==3
        data.append(dict(i=i,id=x["id"],subject=x["subject"],flagged=flags[x["id"]],suspect=SUSPECT.get(i,""),
            original=x["original"],rewrite=rw,new=new,options=opts,new_options=choices,gold=gold))
    assert len({x["new"] for x in data})==64
    return data
def option_order(x,form,shift):
    opts=x["new_options"] if form=="new" else x["options"]
    order=[(j+shift)%4 for j in range(4)]
    moved=[opts[j] for j in order]
    if x["i"]==24 and form!="new":
        assert opts[3]=="Options A and B"
        moved[order.index(3)]="Options "+"ABCD"[order.index(0)]+" and "+"ABCD"[order.index(1)]
    return moved,order
if __name__=="__main__":
    data=build()
    save("repair/forms.json",data)
    dump("repair/forms.csv",[dict(id=x["id"],flagged="".join(x["flagged"]),suspect=x["suspect"],original=x["original"],
        rewrite=x["rewrite"],original_options=json.dumps(x["options"],ensure_ascii=False),new=x["new"],new_options=json.dumps(x["new_options"],ensure_ascii=False),gold="ABCD"[x["gold"]]) for x in data])
    print(len(data),fingerprint(data))
