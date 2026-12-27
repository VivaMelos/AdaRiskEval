"""Score all multiple-choice prompts individually, matching the original evaluation."""
import json
import hashlib
import time
from adariskeval.experiments.run_7b import OUT, ROOT, FOLDERS, build, messages, digest, Inference, tasks


def rerun(key):
    folder = OUT/"individual"
    folder.mkdir(parents=True,exist_ok=True)
    engine = Inference(key)
    source = OUT/"trust"
    rows = list(map(json.loads,(source/(key+".jsonl")).read_bytes().splitlines()))
    cards = {x["id"]:x for x in build()}
    baseline = {x["id"]:x["choices"]["original"] for x in
                json.loads((ROOT/"case_audit"/(key+".json")).read_bytes())["items"]}
    changed, original, total = [], [], 0
    try:
        for row in rows:
            x = cards[row["id"]]
            if "options" not in x:
                continue
            ctx = messages(x,row["arm"],[])
            ids = engine.prompt(ctx)
            assert digest(ctx)==row["context"] and len(ids)==row["input_tokens"] and len(ids)<=512
            engine.lm.reset()
            then = time.perf_counter()
            engine.lm.eval(ids)
            scores = engine.lm.scores[len(ids)-1,engine.letters[:len(x["options"])]].copy()
            prediction = "ABCD"[int(scores.argmax())]
            assert engine.np.isfinite(scores).all()
            if row["reply"]!=prediction:
                changed.append((x["id"],row["arm"],row["reply"],prediction))
            row.update(reply=prediction,logits=scores.tolist(),seconds=time.perf_counter()-then)
            if x["id"] in baseline:
                ref = baseline[x["id"]]
                assert ref["length"]==len(ids)
                if ref["answer"]!=prediction:
                    original.append(x["id"])
            total += 1
    finally:
        engine.close()
    assert total==sum(len(tasks(x)) for x in cards.values() if "options" in x)
    raw = "".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows).encode()
    meta = json.loads((source/(key+".json")).read_bytes())
    meta.update(raw_sha=hashlib.sha256(raw).hexdigest(),choice_batch=1,choice_n=total,
                changed=changed,different_from_original=original,seconds=sum(r["seconds"] for r in rows))
    (folder/(key+".jsonl")).write_bytes(raw)
    (folder/(key+".json")).write_text(json.dumps(meta,indent=2),"utf8")
    print(key,total,"changed",changed,"disagreement vs 48 originals",original,flush=True)


if __name__=="__main__":
    for key in FOLDERS:
        rerun(key)
