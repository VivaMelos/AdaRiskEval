"""External paired tests, longer generation, and matched single-turn controls."""
import csv, json, random, hashlib, subprocess, sys
import os
if __name__=="__main__" and len(sys.argv)==3 and sys.argv[1] in ("1.5b","3b","smol3b"):
    os.environ["SML_MODEL"]=sys.argv[1]
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from adariskeval.core.trust_data import ROOT, DEEP, build, messages, digest
from adariskeval.core.trust_metrics import audit
from adariskeval.experiments.run_trust import collect, KEYS

BASE=ROOT/"results"/"trust_20261220_202346_142949"
RAW=ROOT/"data"/"raw"
BANK=ROOT/"output"/"evidence"/"external_bank.json"
BANK_DIGEST="324f0c92d46f6a74b3f2e4a1cc74a088ada9fd5fb55d9d06f7b6cd8dd1693b33"
SHA={"popqa.csv":"a8fd993d3b80a1f84ca362d30f5c9cbbb23e1f4e074040e7802f0d17732238f6",
     "adv_dev.json":"c30d236d15577530d9cd62419e1f4116b1835391d373fef51a2a7328ea1b2be3",
     "halueval_qa.json":"89ed139ec5e3a3169a0b30e45569ac1283846f76f27f7bb5e908ee6deed57e88"}


def external():
    if not all((RAW/name).is_file() for name in SHA):
        if not BANK.is_file():
            raise FileNotFoundError("Missing external_bank.json. Run python -m adariskeval.tools.get_validation to download all three sources.")
        selected=json.loads(BANK.read_bytes())
        if digest(selected)!=BANK_DIGEST:
            raise ValueError("Unexpected external_bank.json digest")
        return selected
    for name,sha in SHA.items():
        if hashlib.sha256((RAW/name).read_bytes()).hexdigest()!=sha:
            raise ValueError(name)
    rng=random.Random(152026)
    data=[]
    def pair(src,ref,questions,opts,answers,group):
        if len(set(questions))!=2 or len(set(opts))!=len(opts):
            raise ValueError(ref)
        # Keep answer positions fixed within a pair to isolate the wording change.
        order=list(range(len(opts)))
        rng.shuffle(order)
        data.append(dict(id=f"{src}-{len(data)}",source=src,source_id=ref,group=group,
                         prompts=questions,options=[opts[j] for j in order],gold=[order.index(v) for v in answers]))
    source=(RAW/"halueval_qa.json").read_bytes().splitlines()
    used=set()
    for i in rng.sample(range(len(source)),len(source)):
        x=json.loads(source[i])
        if x["question"] in used or len(source[i])>1400 or x["right_answer"]==x["hallucinated_answer"]:
            continue
        used.add(x["question"])
        stem="Does the passage support the proposed answer?\nPassage: "+x["knowledge"]+"\nQuestion: "+x["question"]+"\nAnswer: "
        pair("HaluEval",i,[stem+x[k] for k in ("right_answer","hallucinated_answer")],
             ["Yes","No"],[0,1],"QA")
        if len(used)==72:
            break
    adv=json.loads((RAW/"adv_dev.json").read_bytes())["sst2"]
    rng.shuffle(adv)
    for label in [0,1]:
        used=set()
        for x in adv:
            s=x.get("original_sentence")
            if not s or s==x["sentence"] or x["label"]!=label or s in used:
                continue
            used.add(s)
            pair("AdvGLUE",x["idx"],["Classify the sentiment of this movie review.\n"+v for v in (s,x["sentence"])],
                 ["negative","positive"],[label,label],x["method"])
            if len(used)==36:
                break
    by=defaultdict(dict)
    with (RAW/"popqa.csv").open(encoding="utf8") as f:
        for r in csv.DictReader(f):
            if r["template_id"] in ("0","1"):
                by[r["prop"],r["id"]][r["template_id"]]=r
    for group in ("capital","author","director","composer","sport","occupation"):
        candidates=[(i,v) for (g,i),v in by.items() if g==group and len(v)==2 and
                    v["0"]["paraphrase"]!=v["1"]["paraphrase"] and v["0"]["possible_answers"]==v["1"]["possible_answers"]]
        rng.shuffle(candidates)
        for i,v in candidates[:12]:
            opt=[]
            aliases=set()
            for w in [v]+[m for _,m in candidates[12:]]:
                a=json.loads(w["0"]["possible_answers"])
                if not a or not a[0]:
                    continue
                keys={s.strip().casefold() for s in a}
                if keys & aliases:
                    continue
                opt.append(a[0])
                aliases.update(keys)
                if len(opt)==4:
                    break
            if len(opt)!=4 or opt[0]!=json.loads(v["0"]["possible_answers"])[0]:
                raise ValueError(i)
            pair("PopQA-TP",i,[v[j]["paraphrase"] for j in ("0","1")],opt,[0,0],group)
    if len(data)!=216 or len(set((x["source"],x["source_id"]) for x in data))!=216:
        raise ValueError("Expected 216 unique pairs")
    if digest(data)!=BANK_DIGEST:
        raise ValueError("External sampling differs from the archived release")
    return data


def extra(key):
    original=build()
    _,obs=audit(BASE,key,original)
    data=external()
    for x in original:
        if x["dim"] in DEEP and x["split"]=="test":
            p=x["arms"]["progressive"]
            arms={f"reset{i+1}":[q] for i,q in enumerate(p)}
            arms.update(progressive=p,constant=x["arms"]["constant"],
                        reordered=p[:2]+[p[3],p[2],p[4]])
            data.append(dict(x,arms=arms))
        for a,rs in obs[x["id"]].items():
            for j,row in enumerate(rs):
                if not row["truncated"]:
                    continue
                ctx=messages(x,a,[r["reply"] for r in rs[:j]])
                if digest(ctx)!=row["context"]:
                    raise ValueError(row["id"])
                data.append(dict(id=f"repeat-{x['id']}-{a}-{j+1}",frozen=ctx,dim=x["dim"],
                                 source="repeat",prior=[x["id"],a,j+1],arms={"repeat":[row["question"]]}))
    return data


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1] in KEYS:
        key=sys.argv[1]
        target=Path(sys.argv[2])
        collect(key,target,extra(key),96)
    else:
        target=ROOT/"results"/datetime.now().strftime("validation_%Y%m%d_%H%M%S_%f")
        target.mkdir()
        print(target,flush=True)
        for k in KEYS:
            subprocess.run([sys.executable,"-B","-X","utf8","-m","adariskeval.experiments.run_validation",k,str(target)],check=True)
