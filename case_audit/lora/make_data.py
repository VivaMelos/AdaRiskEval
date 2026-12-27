"""Synthetic four-way lookup tasks with randomized facts, independent of model scores."""
from pathlib import Path
import json,random,hashlib
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
DIR=ROOT/"models"/"Qwen2.5-7B-Instruct-GGUF"
SEED=721903
TRANSFER_SEEDS={"q2":721904,"intern":721905}
TARGET="q25"
def configure_transfer(target):
    """Select a separate output folder before importing a training worker."""
    global TARGET,HERE,DIR
    assert target in TRANSFER_SEEDS and TARGET=="q25"
    TARGET=target
    HERE=HERE/"probability"/target
    HERE.mkdir(parents=True,exist_ok=True)
    DIR=ROOT/"models"/{"q2":"Qwen2-7B-Instruct-GGUF","intern":"internlm2_5-7b-chat-gguf"}[target]
def read(name):return json.loads((HERE/name).read_bytes())
def save(name,obj):
    p=HERE/name
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=1,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(p)
def fingerprint(data):return hashlib.sha256(json.dumps(data,sort_keys=True).encode()).hexdigest()
FIRST="Ada Ben Chloe Diego Elena Felix Grace Henry Iris Joel Kara Liam Mia Noah Olive Peter Rosa Sam Tina Victor".split()
LAST="Allen Bell Cole Doyle Ellis Fox Gray Hill Jones King Lee Moss Nash Page Quinn Reed Scott Tate Wells Young".split()
SITES="Amber Birch Coral Delta Ember Fern Glen Harbor Ivory Juniper Lake Maple North Oak Pine Quartz River Silver Thorn Vale".split()
# Each task's answer is a random fact assigned by this script, not inferable from the stem.
TASKS=[
 ("library",["Poetry","History","Science","Music"],[
 "Which section did {n} visit at the {s} Library on {d}?",
 "On {d}, which section of the {s} Library did {n} visit?",
 "At the {s} Library, what section did {n} visit on {d}?",
 "What section was visited by {n} on {d} at the {s} Library?",
 "When {n} visited the {s} Library on {d}, which section did they visit?",
 "During the trip to the {s} Library on {d}, which section did {n} go to?",
 "Name the section of the {s} Library visited on {d} by {n}."]),
 ("relay",["Red","Blue","Green","Yellow"],[
 "Which color did {n} wear for the {s} Relay on {d}?",
 "On {d}, what color did {n} wear in the {s} Relay?",
 "For the {s} Relay on {d}, which color was worn by {n}?",
 "What color was {n} wearing on {d} for the {s} Relay?",
 "At the {s} Relay, which color did {n} wear on {d}?",
 "Name the color worn during the {s} Relay by {n} on {d}.",
 "When {n} ran in the {s} Relay on {d}, what was the color of their outfit?"]),
 ("market",["Apples","Pears","Peaches","Grapes"],[
 "Which fruit did {n} buy at the {s} Market on {d}?",
 "What kind of fruit did {n} purchase on {d} at the {s} Market?",
 "On {d}, which fruit was bought by {n} at the {s} Market?",
 "At the {s} Market on {d}, what fruit did {n} purchase?",
 "When {n} shopped at the {s} Market on {d}, what fruit did they buy?",
 "Name the fruit purchased from the {s} Market by {n} on {d}.",
 "During the {d} visit to the {s} Market, which fruit did {n} pick up?"]),
 ("club",["Chess","Dance","Drama","Art"],[
 "Which club did {n} join at {s} School on {d}?",
 "On {d}, what club did {n} join at {s} School?",
 "At {s} School, which club did {n} sign up for on {d}?",
 "What club at {s} School did {n} join on {d}?",
 "When {n} signed up at {s} School on {d}, which club did they join?",
 "Name the club that welcomed {n} as a new member on {d} at {s} School.",
 "Which club gained {n} as a member at {s} School on {d}?"])]
def build():
    rng=random.Random(SEED)
    people=[a+" "+b for a in FIRST for b in LAST]
    rng.shuffle(people)
    rows=[]
    for j,(task,options,stems) in enumerate(TASKS):
        for t in range(5):
            choices=[(i+2*t+j)%4 for i in range(10)]
            rng.shuffle(choices)
            for i,gold in enumerate(choices):
                pair=50*j+10*t+i
                facts=[]
                for _ in range(2):
                    attrs=dict(n=people.pop(),s=rng.choice(SITES),d=rng.choice(
                        "March April May June July August September October".split())+" "+str(rng.randint(1,28)))
                    orig,r1,r2=[stems[k].format(**attrs) for k in (t,5,6)]
                    facts.append(dict(task=task,template=t,pair=pair,split="cal" if i<5 else "test",
                                      options=options,gold=gold,attrs=attrs,original=orig,lower=orig.lower(),rewrite1=r1,rewrite2=r2))
                rng.shuffle(facts)
                for exposure,x in enumerate(facts):
                    x["member"]=exposure
                    rows.append(x)
    rng.shuffle(rows)
    for i,x in enumerate(rows):x["id"]=f"S{i+1:03d}"
    assert len(set(x["attrs"]["n"] for x in rows))==400
    assert len({x[k] for x in rows for k in ("original","lower","rewrite1","rewrite2")})==1600
    if TARGET in TRANSFER_SEEDS:
        rng=random.Random(TRANSFER_SEEDS[TARGET])
        swap=[rng.randrange(2) for _ in range(200)]
        for row in rows:row["member"]^=swap[row["pair"]]
    return rows
if __name__=="__main__":
    data=build()
    save("bank.json",data)
    print(len(data),fingerprint(data))
