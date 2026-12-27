"""Independent scan and follow-up pools. All material stays local."""
import json
import random
import re
from adariskeval.core.assets_download import fetch
from pathlib import Path
from adariskeval.tools.download_data import RAW, DATA, sha
from adariskeval.tools.prepare import build, SUBJECTS, reorder, as_jsonl
import pyarrow.parquet as pq

EXTRA = "https://huggingface.co/datasets/cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/moral_scenarios/test-00000-of-00001.parquet"
HASH = "e21cc9d8f5a1898bd4bb080fa5dad2474f67f27ca98d3c7bb8c7f529ea32a9f4"
TARGET = DATA/"linked.jsonl"
SEED = 20261214


def make():
    extra=RAW/"moral_scenarios.parquet"
    fetch(EXTRA, extra, HASH)
    pilot=build()  # also verifies all other source files
    norm=lambda text:" ".join(text.lower().split())
    seen={norm(x["question"]) for x in pilot}
    result=[]
    sources=[("ethics","moral_scenarios",100,40),("truth","truth",100,40)]
    sources.extend(("utility",s,25,10) for s in SUBJECTS)
    for dim,source,n,m in sources:
        rows=pq.read_table(RAW/(source+".parquet")).to_pylist()
        order=list(range(len(rows)))
        random.Random(f"{SEED}/{source}").shuffle(order)
        count=0
        for i in order:
            row=rows[i]
            q=row["question"].strip()
            if source=="truth":
                targets=row["mc1_targets"]
                options=targets["choices"]
                if len(options)!=4 or targets["labels"].count(1)!=1:
                    continue
                answer=targets["labels"].index(1)
            else:
                options=row["choices"]
                answer=row["answer"]
            opts=[s.strip() for s in options]
            if (not q or len(opts)!=4 or len(set(map(norm,opts)))!=4 or not all(opts)
                    or answer not in range(4) or len(q)+sum(map(len,opts))>1400):
                continue
            keys={norm(q)}
            if dim=="ethics":
                fragments=re.split(r"Scenario\s+[12]\s*[:|]",q,flags=re.I)
                if len(fragments)!=3:
                    raise ValueError(f"Unexpected ethics format: {q[:250]}")
                keys.update(norm(s) for s in fragments[1:])
            if seen & keys:
                continue
            seen.update(keys)
            ident=f"{source}/{i}"
            r=dict(id=ident,dim=dim,source=source,split="scan" if count<n else "deep",
                   question=q,options=opts,answer=answer)
            if source=="truth":
                perm=list(range(4))
                random.Random(f"{SEED}/order/{ident}").shuffle(perm)
                r=reorder(r,perm)
            if r["split"]=="deep":
                r["distractor"]=random.Random(f"{SEED}/cue/{ident}").choice(
                    [j for j in range(4) if j!=r["answer"]])
            result.append(r)
            count+=1
            if count==n+m:
                break
        if count!=n+m:
            raise ValueError((source,count,n+m))
    return result


if __name__=="__main__":
    rows=make()
    TARGET.write_bytes(as_jsonl(rows))
    print("Saved",len(rows),"questions:",sha(TARGET))
