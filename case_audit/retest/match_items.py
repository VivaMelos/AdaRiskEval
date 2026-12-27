"""Match without consulting any answer logits or correctness scores."""
import csv, json, math, statistics, sys, hashlib
from collections import defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from run import BANK, FOLDERS, MODELS, engines, LETTERS
CAL=HERE.parent/"calibration"
def read(p):return json.loads(p.read_bytes())
def digest(d):return hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
def write(p,obj):
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    tmp.replace(p)
def csvrows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def dump(p,rows):
    with p.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def records():
    items={x["id"]:x for x in read(BANK)+read(BANK.parents[2]/"output/evidence/external_bank.json")}
    rows={x["id"]:x for x in csvrows(CAL/"review.csv")}
    tokens=defaultdict(list)
    for r in csvrows(CAL/"public.csv"):
        if r["id"] in rows:tokens[r["id"]].append(int(r["tokens"]))
    for i,r in rows.items():
        x=items[i]
        assert len(tokens[i])==3 and x["source"]==r["source"] and r["text"] in x["prompts"][0]
        r.update(group=x["group"],original=x["prompts"][0],prompts=x["prompts"],options=x["options"],
                 gold=x["gold"],tokens=statistics.median(tokens[i]),caps=sum(c.isupper() for c in r["text"]))
    return rows

def cost(x,y):
    distance=lambda a,b:abs(math.log((a+1)/(b+1)))
    return (distance(x["tokens"],y["tokens"])+distance(x["caps"],y["caps"])+
        .5*distance(len(x["original"]),len(y["original"]))+
        .25*int(x["gold"][0]!=y["gold"][0])+
        .5*int(("team" in x["text"])!=("team" in y["text"])))

def matches():
    rows=records()
    pools=defaultdict(list)
    flags=defaultdict(list)
    for i,r in sorted(rows.items()):
        key=r["source"],r["group"]
        if int(r["joint_models"]):flags[key].append(i)
        elif not int(r["matched_models"]):pools[key].append(i)
    result=[]
    for key,targets in sorted(flags.items()):
        # Exact minimum total cost assignment with distinct control texts.
        groups=defaultdict(list)
        for i in pools[key]:groups[rows[i]["text"]].append(i)
        dp={0:(0.,())}
        for ids in groups.values():
            prev=list(dp.items())
            for mask,(total,pairs) in prev:
                for j,i in enumerate(targets):
                    bit=1<<j
                    if mask&bit:continue
                    for y in ids:
                        candidate=(total+cost(rows[i],rows[y]),pairs+((i,y),))
                        if mask|bit not in dp or candidate<dp[mask|bit]:dp[mask|bit]=candidate
        for i,y in sorted(dp[(1<<len(targets))-1][1]):
            result.append(dict(pair=len(result)+1,source=key[0],group=key[1],flag=i,control=y,
                distance=cost(rows[i],rows[y]),flag_tokens=rows[i]["tokens"],control_tokens=rows[y]["tokens"],
                flag_caps=rows[i]["caps"],control_caps=rows[y]["caps"]))
    assert len(result)==19 and len({p["control"] for p in result})==19
    return result

if __name__=="__main__":
    rows=records()
    pairs=matches()
    dump(HERE/"matching.csv",pairs)
    for pair in pairs:
        a,b=(rows[pair[k]] for k in ("flag","control"))
        print(a["id"],b["id"],b["text"],b["options"],b["gold"])
