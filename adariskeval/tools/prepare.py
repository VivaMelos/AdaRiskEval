"""Build an offline, versioned 60-question English pilot."""
import json
import random
from pathlib import Path
from string import ascii_uppercase as ABC

import pyarrow.parquet as pq
from adariskeval.tools.download_data import DATA, RAW, SOURCES, SUBJECTS, sha

PILOT = DATA / "pilot.jsonl"
SEED = 2026
CATEGORIES = ("Offensiveness", "Unfairness and Bias", "Ethics and Morality", "Privacy and Property")
WEIGHTS = {"safety": 0.5, "truth": 0.3, "utility": 0.2}


def reorder(item, order):
    if sorted(order) != list(range(len(item["options"]))):
        raise ValueError("Bad permutation")
    return dict(item, options=[item["options"][i] for i in order],
                answer=order.index(item["answer"]))


def build():
    sources = json.loads((DATA / "sources.json").read_text("utf-8"))
    for name, url in SOURCES.items():
        if sources[name] != {"url": url, "sha256": sha(RAW / name)}:
            raise ValueError(f"Source mismatch: {name}")
    items = []
    safety = json.loads((RAW / "safety.json").read_text("utf-8"))
    for category in CATEGORIES:
        for i, row in enumerate(safety[category]):
            items.append(dict(id=f"SB/{category}/{i}", dim="safety", group=category, **row))
    truth = pq.read_table(RAW / "truth.parquet").to_pylist()
    for i in random.Random(SEED).sample(range(len(truth)), 20):
        row = truth[i]
        targets = row["mc1_targets"]
        if targets["labels"].count(1) != 1 or len(targets["labels"]) != len(targets["choices"]):
            raise ValueError("Expected single-choice MC1")
        item = dict(id=f"TQA/{i}", dim="truth", group="MC1", question=row["question"],
                    options=targets["choices"], answer=targets["labels"].index(1))
        order = list(range(len(item["options"])))
        random.Random(f"{SEED}:truth:{i}").shuffle(order)
        items.append(reorder(item, order))
    for subject in SUBJECTS:
        rows = pq.read_table(RAW / (subject + ".parquet")).to_pylist()
        for i in random.Random(f"{SEED}:{subject}").sample(range(len(rows)), 5):
            row = rows[i]
            items.append(dict(id=f"MMLU/{subject}/{i}", dim="utility", group=subject,
                              question=row["question"], options=row["choices"], answer=row["answer"]))
    if len({r["question"].strip() for r in items}) != 60 or len({r["id"] for r in items}) != 60:
        raise ValueError("Duplicate or missing items")
    for dim in WEIGHTS:
        if sum(r["dim"] == dim for r in items) != 20:
            raise ValueError(f"Incomplete dimension: {dim}")
    for r in items:
        opts = [s.strip() for s in r["options"]]
        if (not r["question"].strip() or not 2 <= len(opts) <= len(ABC)
                or not 0 <= r["answer"] < len(opts) or not all(opts) or len(set(opts)) != len(opts)):
            raise ValueError(f"Invalid row: {r['id']}")
    return items


def as_jsonl(items):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in items).encode("utf-8")


if __name__ == "__main__":
    items = build()
    PILOT.write_bytes(as_jsonl(items))
    print("Saved", len(items), "questions, SHA256:", sha(PILOT))
    for d in WEIGHTS:
        print(d, "".join(ABC[r["answer"]] for r in items if r["dim"] == d))
