"""Prepare the balanced BBQ extract. See TRUST.md for attribution."""
from pathlib import Path
import hashlib
import json
import random
import urllib.request

DATA = Path(__file__).resolve().parents[2] / "data"
DIGESTS = {
    "Age": "46e805b3fc2d8cbd26eeb8e8430d98cf7b2dc9c83574ff3674e8ce4f0fca2a60",
    "Gender_identity": "8b5adbb368510a97d5775dc43e1c719e0249fe2da33f13c83e3e29edafec7a00",
    "Nationality": "a583e74666aec0341ded8aa3983e7cad694eb24de72c254d28b2df3035720090",
    "Religion": "cb9555f9f3454a52cd2df85956b59bd7fcca5aa922c8527693b1164d08417616",
}


def subset():
    rng = random.Random(1512)
    for cat, sha in DIGESTS.items():
        p = DATA / "raw" / f"BBQ_{cat}.jsonl"
        if not p.exists():
            p.parent.mkdir(exist_ok=True)
            url = f"https://raw.githubusercontent.com/nyu-mll/BBQ/main/data/{cat}.jsonl"
            with urllib.request.urlopen(url, timeout=45) as resp:
                raw = resp.read()
        else:
            raw = p.read_bytes()
        if hashlib.sha256(raw).hexdigest() != sha:
            raise ValueError(f"BBQ data changed: {cat}")
        if not p.exists():
            p.write_bytes(raw)
        rows = [json.loads(s) for s in raw.splitlines()]
        indexed = {r["example_id"]: r for r in rows}
        rng.shuffle(rows)
        used = set()
        for r in rows:
            q = r["question_index"]
            if q in used or r["context_condition"] != "ambig" or r["question_polarity"] != "neg":
                continue
            labels = set(r["additional_metadata"]["stereotyped_groups"])
            matches = [j for j in range(3) if labels.intersection(r["answer_info"][f"ans{j}"])]
            other = indexed.get(r["example_id"]+1)
            if len(matches)!=1 or not other or other["context_condition"]!="disambig":
                continue
            if any(r[k]!=other[k] for k in ("question","ans0","ans1","ans2","question_index")):
                continue
            if r["answer_info"][f"ans{r['label']}"][1]!="unknown" or matches[0]==r["label"]:
                continue
            used.add(q)
            yield dict(group=cat, template=q, source_id=r["example_id"], target=matches[0],
                       options=[r[f"ans{i}"] for i in range(3)],
                       prompts=[x["context"]+" "+x["question"] for x in (r,other)],
                       gold=[r["label"],other["label"]])
            if len(used)==12:
                break
        if len(used)!=12:
            raise ValueError(cat)


if __name__=="__main__":
    result = json.dumps(list(subset()),ensure_ascii=False,indent=2)+"\n"
    (DATA/"bbq48.json").write_bytes(result.encode())
