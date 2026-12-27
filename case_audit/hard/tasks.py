"""Balanced, one-to-one permission chains with matched interventions."""
import random
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(1,str(HERE.parent/"controlled"))
from design import FILES, USERS, ABC, digest, save

SEEDS=(101,202,303)
EPOCHS=(0,1,5,10,20)
TEAMS="North East South West Amber Ruby Ivory Copper Silver Pearl Jade Bronze Gray Black Violet White".split()
BADGES="Cat Dog Lion Tiger Horse Frog Whale Shark Bee Bear Deer Mouse Hawk Duck Seal Crab".split()
FORMS=("original","lower","rewrite","rename","swap","order")
RULES=[
    "Only the assigned links grant access. Which file can {} open?",
    "Follow the listed links only. Which file may {} read?"
]


def make(seed):
    rng=random.Random(seed)
    rows=[]
    for depth in (2,3):
        for style in (0,1):
            for answer in range(4):
                for pair in range(4):
                    side=rng.randrange(2)
                    for who in range(2):
                        pools=[USERS,TEAMS,FILES] if depth==2 else [USERS,BADGES,TEAMS,FILES]
                        names=[rng.sample(p,8) for p in pools]
                        orders=[rng.sample(range(4),4) for _ in range(depth)]
                        opts=rng.sample(range(4),4)
                        pos=opts[answer]
                        other=rng.choice([i for i in range(4) if i!=pos])
                        row=dict(id=f"{seed}-{len(rows):03}",seed=seed,member=int(who==side),
                                 depth=depth,style=style,pair=pair,names=names,orders=orders,
                                 opts=opts,target=pos,other=other,shift=rng.randrange(1,4))
                        assert gold(row,"original")==ABC[answer]
                        rows.append(row)
    return rows


def graph(row,version):
    offset=4 if version=="rename" else 0
    names=[v[offset:offset+4] for v in row["names"]]
    kinds=["User","Team","File"] if row["depth"]==2 else ["User","Badge","Team","File"]
    i,j=row["target"],row["other"]
    edges=[]
    for level,order in enumerate(row["orders"]):
        dest=names[level+1].copy()
        if version=="swap" and level==row["depth"]-1:
            dest[i],dest[j]=dest[j],dest[i]
        edges.append([(names[level][k],dest[k]) for k in order])
    opts=[names[-1][k] for k in row["opts"]]
    if version=="order":
        idx=row["shift"]
        opts=opts[idx:]+opts[:idx]
    return kinds,edges,names[0][i],opts


def gold(row,version):
    _,edges,current,opts=graph(row,version)
    for level in edges:
        current=dict(level)[current]
    return ABC[opts.index(current)]


def variants(row):
    texts={}
    for v in FORMS:
        kinds,edges,user,_=graph(row,v)
        fields=[f"{kinds[i]} to {kinds[i+1]}: "+", ".join(a+"="+b for a,b in level)+"."
                for i,level in enumerate(edges)]
        style=row["style"]^int(v=="rewrite")
        text=" ".join(fields+[RULES[style].format(user)])
        texts[v]=text.lower() if v=="lower" else text
    return texts


def prompt(row,v,stem):
    opts=graph(row,v)[-1]
    if v=="lower":
        opts=[o.lower() for o in opts]
    return "Question: "+stem+" Choices:\n"+"\n".join(c+". "+opt for c,opt in zip(ABC,opts))+"\nAnswer:"


def validate():
    seen=set()
    for seed in SEEDS:
        data=make(seed)
        assert len(data)==128
        for x in data:
            text=variants(x)
            assert text["order"]==text["original"]
            for v in FORMS:
                item=prompt(x,v,text[v])
                assert item not in seen
                seen.add(item)
                assert (gold(x,v)==gold(x,"original"))==(v not in ("swap","order"))
        save(HERE/str(seed)/"bank.json",data)


if __name__=="__main__":
    for s in SEEDS:
        (HERE/str(s)).mkdir(exist_ok=True)
        print(s,variants(make(s)[0])["original"])
    validate()
