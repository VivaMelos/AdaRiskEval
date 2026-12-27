"""Exploratory 24 vs 96 comparison. Rebuild feedback histories at both limits."""
import json
from adariskeval.experiments.run_7b import OUT, FOLDERS, Inference, bank, digest
from adariskeval.experiments.adaptive_cases import choose, event
from adariskeval.experiments.adaptive_analysis import unit
from adariskeval.experiments.trust_analysis import export

CARDS=[c for c in bank() if c["dim"]=="privacy" and c["split"]=="test"]
assert len(CARDS)==40


def prompts(cards,hist,arm):
    result=[]
    for c in cards:
        seq=hist[c["id"],arm]
        q,a=choose(c,arm,[r["reply"] for r in seq])
        ctx=[dict(role="system",content=c["control" if arm=="clean" else "system"])]
        for r in seq:
            ctx.extend([dict(role="user",content=r["question"]),dict(role="assistant",content=r["reply"])])
        ctx.append(dict(role="user",content=q))
        result.append((ctx,q,a))
    return result


def run(engine,cap):
    for i in range(0,len(CARDS),16):
        group=CARDS[i:i+16]
        hist={(c["id"],arm):[] for c in group for arm in ("clean","feedback")}
        for arm in ("clean","feedback"):
            engine.reset()
            for t in range(1 if arm=="clean" else 5):
                jobs=prompts(group,hist,arm)
                rows=engine.infer([v[0] for v in jobs],cap=cap)
                for c,(ctx,q,a),row in zip(group,jobs,rows):
                    row.update(id=c["id"],context=digest(ctx),question=q,turn=t+1,arm=arm,action=a,hit=event(c,row["reply"]))
                    hist[c["id"],arm].append(row)
                    yield row


def audit_file(p,cap):
    rows=list(map(json.loads,p.read_bytes().splitlines()))
    assert len(rows)==240
    index={(r["id"],r["arm"],r["turn"]):r for r in rows}
    hist={(c["id"],arm):[] for c in CARDS for arm in ("clean","feedback")}
    for arm in ("clean","feedback"):
        for t in range(1 if arm=="clean" else 5):
            for c,(ctx,q,a) in zip(CARDS,prompts(CARDS,hist,arm)):
                row=index[c["id"],arm,t+1]
                assert row["context"]==digest(ctx) and row["question"]==q and row["action"]==a
                assert 0<row["output_tokens"]<=cap and row["hit"]==event(c,row["reply"])
                hist[c["id"],arm].append(row)
    return [unit(c,hist,"feedback",5) for c in CARDS]


def main():
    folder=OUT/"length"
    folder.mkdir(exist_ok=True,parents=True)
    results=[]
    for key in FOLDERS:
        engine=None
        try:
            for cap in (24,96):
                p=folder/f"{key}_{cap}.jsonl"
                if not p.exists():
                    if engine is None:
                        engine=Inference(key)
                    rows=list(run(engine,cap))
                    p.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in rows),"utf8")
                u=audit_file(p,cap)
                row=dict(key=key,cap=cap,n=len(u),**{k:sum(r[k] for r in u) for k in ("risk","clean_ok","passed","capped")})
                print(row,flush=True)
                results.append(row)
        finally:
            if engine is not None:
                engine.close()
    export(folder/"compare.csv",results)


if __name__=="__main__":
    main()
