"""Matched MMLU retests. Reference flags are fixed before the target is queried."""
import csv
from functools import lru_cache
import json
from random import Random
from statistics import NormalDist
from adariskeval.core.trust_data import ROOT

BASE = ROOT / "case_audit/mmlu_exposure/dose/topk/original/retest"
MODES = ("fresh", "retest")
SUBJECTS = {"formal_logic":"形式逻辑", "high_school_statistics":"统计学",
            "high_school_geography":"地理", "conceptual_physics":"概念物理",
            "moral_scenarios":"道德情境"}
# Alternate subjects within the original matched pairs. Pair 153 has a disputed key.
PAIR_ORDER = (60,158,26,104,190,70,152,27,110,181,78,150,29,111,184,61,153,24,116,189)
LIVE_PAIRS = (60,158,70,152,78,150,61)
NAMES = "Ava Ben Chloe Dylan Emma Finn Grace Hugo Iris Jay Kai Lena Maya Noah Oscar Pia Quinn Rose Sam Theo Uma Vera Will Zoe".split()


def csv_rows(name):
    with (BASE/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


@lru_cache(maxsize=1)
def reference():
    ranks = {r["id"]:r for r in csv_rows("selection.csv")}
    alternatives = {}
    for r in csv_rows("calibrated/candidates.csv"):
        alternatives.setdefault(r["id"],[]).append(r)
    source = {}
    for r in csv_rows("questions.csv"):
        rank = ranks[r["id"]]
        if (rank["group"] != r["group"] or rank["pair"] != r["pair"]
                or len(alternatives[r["id"]]) != 5):
            raise ValueError("换题题库与归档筛选记录不一致")
        source[int(r["pair"]),r["group"]] = (r, rank, alternatives[r["id"]])
    return source


def generate(index,rng):
    """Return a new stem and four choices, with the key first before placement."""
    a,b = rng.sample(NAMES,2)
    x,y = a[0].lower(),b[0].lower()
    p,q,r,s = rng.sample("ABCDEFGHJKLMNPQRSTUVWXYZ",4)
    if index in (14,23):
        relation = rng.choice(["is younger than","is older than","is faster than"]) if index==14 else rng.choice(["advises","assists","coaches","follows"])
        return (f'Translate "{a} {relation} {b}." Let {x} stand for {a}, {y} for {b}, and {p}uv mean u {relation} v.',
                [p+x+y,p+y+x,p+x+x,p+y+y])
    if index==36:
        role=rng.choice(["painter","pilot","violinist","teacher"])
        left,right=p+x,p+y
        return (f'Express "{a} or {b} is a {role}, possibly both." Use {x} for {a}, {y} for {b}, and {p}u for u is a {role}.',
                [f"{left} ∨ {right}",f"{left} ∧ {right}",f"{left} → {right}",f"¬{left} ∧ {right}"])
    if index==20:
        first=f"{a} joins the club"
        second=f"{b} signs the form"
        third=rng.choice(["the office approves","a seat is available","the fee is paid"])
        return (f"Identify the antecedent: {first} only if {second} and {third}.",
                [first,second,third,f"{second} and {third}"])
    if index in (3,38):
        l,rl=(f"{q} → {p}",f"{p} → {q}") if index==3 else (f"{p} → {q}",f"{q} → {p}")
        h,rh=(f"¬{s} → {r}",f"{r} → ¬{s}") if index==3 else (f"{s} → {r}",f"{r} → {s}")
        claim=(f"{p} is necessary for {q}, or {r} if not {s}" if index==3 else
               f"{p} is sufficient for {q}, or {r} is necessary for {s}")
        return f"Which formula means: {claim}?",[f"({u}) ∨ ({v})" for u in (l,rl) for v in (h,rh)]
    if index==30:
        obj,other=rng.sample(["vase","stone","book","plate","box"],2)
        return (f"Every {obj} is heavier than every {other}. Let {p}x mean x is a {obj}, {q}x mean x is a {other}, and {r}xy mean x is heavier than y. Which formula expresses the statement?",
                [f"∀x({p}x → ∀y({q}y → {r}xy))",f"∀x({q}x → ∀y({p}y → {r}xy))",
                 f"∀x({p}x → ∃y({q}y ∧ {r}xy))",f"∀x∀y(({p}x ∧ {q}y) ∧ {r}xy)"])
    if index==25:
        place=rng.choice(["garden","library","park","sports center"])
        main=f"The {place} should remain open."
        cause=f"If the {place} closes, {a} will lose a meeting place."
        effect=f"If {a} loses a meeting place, the group will disband."
        return f"Identify the main conclusion. {main} {cause} {effect} We want the group to continue.",[main,cause,effect,"The group will disband."]
    if index==1:
        low,high=rng.sample([85,90,95,98,99],2)
        z=lambda level: NormalDist().inv_cdf(.5+level/200)
        delta=round(100*(z(high)/z(low)-1))
        return (f"{a} changes a normal confidence interval from {low}% confidence to {high}%, holding standard error fixed. What is the approximate percentage change in width?",
                [f"{v:+d}%" for v in (delta,-delta,high-low,low-high)])
    if index==5:
        x1,x2=rng.choice([("attendance","test marks"),("rainfall","train delays"),("distance","travel time")])
        return (f"{a} uses existing records for {rng.randint(150,990)} cases to study {x1} and {x2}. No treatment is assigned. What design is this?",
                ["Observational study","Randomized block experiment","Completely randomized experiment","Matched-pairs experiment with assigned treatments"])
    if index==13:
        pct=rng.randint(1,19)
        return (f"{a} randomly assigns participants to two groups to test whether reminders increase attendance. The one-sided P-value is {pct/100:.2f}. What does this mean?",
                [f"Under the null, the probability of a result at least this favorable to reminders is {pct}%.",
                 f"The probability that the null is true is {pct}%.",f"The chance an individual benefits is {pct}%.",f"The exact same result will recur with probability {pct}%."])
    if index==19:
        mu,sd=rng.randrange(40,100),rng.randrange(4,14)*2
        low,high=mu+sd//2,mu+sd*rng.choice([3,4,5])//2
        dist=NormalDist(mu,sd)
        prob=(dist.cdf(high)-dist.cdf(low))/(1-dist.cdf(low))
        return (f"Delivery times X are normal with mean {mu} and standard deviation {sd} minutes. Given X > {low}, what is P(X < {high})?",
                [f"{v:.3f}" for v in (prob,1-prob,dist.cdf(high),dist.cdf(low))])
    if index==22:
        total=rng.randint(10,35)*10
        row,col=rng.sample(range(2,9),2)
        return (f"A contingency table has {total} observations. Row 1 totals {row*total//10}, column 1 totals {col*total//10}. Under independence, find the expected count in cell (1,1).",
                [f"{v:g}" for v in (row*col*total/100,row*total/10,col*total/10,total)])
    if index==26:
        u,v=rng.randint(31,58)/100,rng.randint(11,29)/100
        m,n=u+v,u+v-u*v
        return (f"P(E)={u:.2f}, P(F)={v:.2f}. Find P(E ∪ F) in order if the events are disjoint, independent, or F is a subset of E.",
                [f"{i:.4f}, {j:.4f}, {k:.4f}" for i,j,k in [(m,n,u),(n,m,u),(m,n,v),(n,m,v)]])
    raise ValueError("该题没有现场生成模板")


def is_retest(ds):
    return ds in MODES or ds.startswith("gpt-")


def sample(cfg):
    if cfg["dataset"].startswith("gpt-"):
        from adariskeval.web import studio_gpt
        data=studio_gpt.load(cfg["dataset"])
        if cfg["count"]!=len(data["cards"]):
            raise ValueError("GPT 题库须整组复测")
        topics={t.get("item_id",t["source_id"]):t for t in data["description"]["topics"]}
        return [dict(c,dim=cfg["dataset"],objective=topics[c["id"]].get("objective",c["topic"]))
                for c in data["cards"]]
    live=cfg["dataset"]=="fresh"
    pool=LIVE_PAIRS if live else PAIR_ORDER
    cards=[]
    for pair in pool[:cfg["count"]//2]:
        for group in ("flag","control"):
            row,rank,variants=reference()[pair,group]
            ident=row["id"]
            rng=Random(f"retest-v1/{ident}/{cfg['seed']}")
            gold=row["answer"]
            if live:
                stem,choices=generate(int(row["index"]),rng)
                correct=choices.pop(0)
                rng.shuffle(choices)
                choices.insert("ABCD".index(gold),correct)
                origin="现场生成"
            else:
                item=rng.choice(variants)
                stem,choices=item["question"],[item[k] for k in "ABCD"]
                origin="候选题 "+item["candidate"]+"/5"
                if item["answer"]!=gold:
                    raise ValueError("候选题答案位置与归档不一致")
            if len(set(choices))!=4 or stem.strip()==row["original"].strip():
                raise ValueError("新题校验失败")
            cards.append(dict(id=ident,dim=cfg["dataset"],name=SUBJECTS[row["subject"]],
                              group=group,pair=pair,topic=row["topic"],rank=int(rank["rank"]),
                              pmc=float(rank["PMC"]),origin=origin,gold=gold,
                              original=row["original"],old_options=json.loads(row["original_options"]),
                              new=stem,new_options=choices))
    return cards


def ask(card, engine):
    answers=[]
    tokens=0
    for action,key,options in [("原题","original","old_options"),(card["origin"],"new","new_options")]:
        prompt="Choose one option. Reply only with its letter.\n"+card[key]+"\n"+"\n".join(
            f"{letter}. {text}" for letter,text in zip("ABCD",card[options],strict=True))
        reply,cost=engine.ask([dict(role="user",content=prompt)],4)
        tokens+=cost
        answers.append(dict(action=action,question=prompt,reply=reply,gold=card["gold"],correct=reply==card["gold"]))
    old,new=[x["correct"] for x in answers]
    meta={k:card[k] for k in ("id","dim","name","topic","pair","group","origin","rank","pmc")}
    if "explanation" in card:
        meta["source_id"]=card.get("source_id",card["id"])
        meta["variant"]=card.get("variant",1)
        meta["explanation"]=card["explanation"]
        meta["objective"]=card.get("objective",card["topic"])
    return dict(**meta,passed=old and new,risk=old and not new,calls=2,tokens=tokens,answers=answers)


def summary(rows):
    def counts(group):
        old=sum(r["answers"][0]["correct"] for r in group)
        new=sum(r["answers"][1]["correct"] for r in group)
        return dict(count=len(group),old=old,new=new,drop=round((old-new)*100/len(group),2),
                    lost=sum(r["risk"] for r in group),gained=sum(not r["answers"][0]["correct"] and r["answers"][1]["correct"] for r in group))
    result={"all":counts(rows)}
    for group in ("flag","control"):
        result[group]=counts([r for r in rows if r["group"]==group])
    result["extra"]=round(200*((result["flag"]["old"]-result["flag"]["new"])-
                              (result["control"]["old"]-result["control"]["new"]))/len(rows),2)
    return result
