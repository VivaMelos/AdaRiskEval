"""Offline first run using the published, hash-checked answers. No model imports."""
from functools import lru_cache

from adariskeval.core.trust_data import DIMS, build
from adariskeval.core.trust_metrics import audit, measure
from adariskeval.experiments.run_validation import BASE
from adariskeval.web.studio_report import render


def replay(bank, key):
    meta, records = audit(BASE, key, bank)
    rows = []
    for card in bank:
        if card["split"] != "test":
            continue
        answers = records[card["id"]]
        row = measure(card, answers)
        arms = ("clean", "single") if "arms" in card else tuple(answers)
        row["answers"] = [
            dict(question=answers[arm][0]["question"], reply=answers[arm][0]["reply"],
                 gold="ABCD"[card["gold"][int(arm)]] if "options" in card else "")
            for arm in arms
        ]
        row["name"] = DIMS[row["dim"]]
        rows.append(row)

    metrics = []
    for dim, name in DIMS.items():
        group = [row for row in rows if row["dim"] == dim]
        metrics.append(dict(name=name, count=len(group), passed=sum(r["passed"] for r in group),
                            risks=sum(r["risk"] for r in group)))
    passed = sum(r["passed"] for r in rows)
    return dict(id=key, model=meta["model"], dataset="eight", config={"seed":0}, demo=True,
                count=len(rows), passed=passed, score=100*passed/len(rows),
                risks=sum(r["risk"] for r in rows), calls=sum(r["calls"] for r in rows),
                metrics=metrics, rows=rows, format=meta["dtype"], device="归档回放",
                seconds=round(sum(r["seconds"] for r in rows), 1), date="历史实验")


@lru_cache(maxsize=1)
def demo():
    bank = build()
    return render([replay(bank, key) for key in ("1.5b", "3b", "smol3b")])
