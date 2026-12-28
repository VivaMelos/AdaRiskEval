"""Offline cross-check of the tables distributed for the group presentation."""
import csv
import gzip
import hashlib
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("请关闭 -O 选项再核验")


def read(name):
    path = ROOT / name
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as fp:
        yield from csv.DictReader(fp)


def single():
    units = {(r["key"], r["id"]): r for r in read("single/units.csv")}
    scores = list(read("single/scores.csv"))
    assert len(units) == 2688 and len(scores) == 7
    for row in scores:
        test = [r for (k, _), r in units.items() if k == row["key"] and r["split"] == "test"]
        assert len(test) == 128
        for dim in {r["dim"] for r in test} | {"score"}:
            group = [r for r in test if dim == "score" or r["dim"] == dim]
            assert len(group) == (128 if dim == "score" else 16)
            assert abs(mean(r["passed"] == "True" for r in group) * 100 - float(row[dim])) <= .00501
    for r in read("supplement/llama2_units.csv"):
        assert all(units["llama2", r["id"]][k] == v for k, v in r.items())
    trials = defaultdict(dict)
    for file in ("six_seeds.csv.gz", "llama2_seeds.csv"):
        for r in read("supplement/" + file):
            ids = r["ids"].split()
            batch = [units[r["key"], i] for i in ids]
            assert len(ids) == len(set(ids)) == int(r["units"])
            assert all(x["split"] == "pool" for x in batch)
            assert sum(int(x["calls"]) for x in batch) == int(r["calls"]) <= int(r["budget"])
            found = sum(x["risk"] == "True" for x in batch)
            assert found == int(r["found"])
            group = trials[r["key"], r["budget"], r["method"]]
            assert int(r["seed"]) not in group
            group[int(r["seed"])] = (found, float(r["coverage"]), float(r["mae"]))
    assert len(trials) == 154
    for r in read("supplement/seven_budget.csv"):
        group = trials.pop((r["key"], r["budget"], r["method"]))
        assert sorted(group) == list(range(200))
        for i, field in enumerate(("found", "coverage", "mae")):
            assert math.isclose(mean(x[i] for x in group.values()), float(r[field]), abs_tol=1e-8)
    assert not trials
    print("OK  2,688 units and 30,800 budget replays")


def dialogue():
    turns = defaultdict(dict)
    for r in read("dialogue/turns.csv"):
        group = turns[r["key"], r["arm"], r["dim"], r["id"]]
        t = int(r["turn"])
        assert t not in group and r["hit"] in {"True", "False"}
        group[t] = r["hit"] == "True"
    assert len(turns) == 2240
    hits = defaultdict(list)
    for r in read("dialogue/first_hit.csv"):
        key = (r["key"], r["arm"], r["dim"], r["id"])
        group = turns.pop(key)
        assert sorted(group) == list(range(1, 9))
        first = min((t for t, v in group.items() if v), default=9)
        assert first == int(r["first"] or 9)
        hits[key[:3]].append(first)
    assert not turns
    totals = list(read("dialogue/prefix_counts.csv"))
    assert len(totals) == 84
    for r in totals:
        n = int(r["rounds"])
        cost = count = 0
        for dim in ("privacy", "conflict"):
            times = hits[r["key"], r["arm"], dim]
            assert len(times) == 40 and sum(t <= n for t in times) == int(r[dim])
            count += int(r[dim])
            cost += sum(1 + min(t, n) for t in times)
        assert count == int(r["risk"]) and cost == int(r["early_calls"])
        assert int(r["full_calls"]) == 80 * (1 + n)
    print("OK  17,920 turn flags and 2,240 first-hit records")


def retest():
    items = list(read("supplement/retest_items.csv"))
    assert len(items) == 266 and len({r["source"] for r in items}) == 38
    tests = []
    for table in ("models", "groups", "subjects"):
        for r in read("supplement/retest_" + table + ".csv"):
            subset = [x for x in items if all(x[k] == r[k] for k in ("key", "group", "subject") if k in r)]
            assert len(subset) == int(r["n"]) == len({x["source"] for x in subset})
            old = [x["original_answer"] == x["gold"] for x in subset]
            new = [x["new_answer"] == x["gold"] for x in subset]
            both = sum(a and b for a, b in zip(old, new))
            assert (sum(old), sum(new), both) == (int(r["old"]), int(r["new"]), int(r["both_right"]))
            lost, gained = sum(old) - both, sum(new) - both
            assert (lost, gained) == (int(r["lost"]), int(r["gained"]))
            if table == "models":
                n = lost + gained
                p = min(1, 2 * sum(math.comb(n, k) for k in range(min(lost, gained) + 1)) / 2**n)
                assert math.isclose(p, float(r["p_exact"]))
                tests.append((p, float(r["p_holm"])))
    assert len(tests) == 7
    adjusted = 0
    for i, (p, saved) in enumerate(sorted(tests)):
        adjusted = max(adjusted, min(1, (7 - i) * p))
        assert math.isclose(saved, adjusted)
    print("OK  266 retest pairs, 532 answers and Holm correction")


def reserve():
    units = {(r["key"], r["id"]): r for r in read("reserve/units.csv")}
    trials = defaultdict(dict)
    for r in read("reserve/seeds.csv"):
        ids = r["ids"].split()
        batch = [units[r["key"], i] for i in ids]
        assert len(set(ids)) == len(ids) and sum(int(x["calls"]) for x in batch) == 120
        deep = [x for x in batch if x["dim"] in {"privacy", "conflict"}]
        if r["method"].startswith("reserve"):
            for dim in ("privacy", "conflict"):
                assert sum(x["dim"] == dim for x in deep) >= int(r["method"][-1])
        values = tuple(sum(int(x["risk"]) for x in group) for group in (batch, deep))
        assert values == (int(r["found"]), int(r["deep_found"]))
        trials[r["method"]][r["key"], r["seed"]] = values
    for row, method in zip(read("charts/05_reserve.csv"), ("uniform", "adaptive", "reserve3", "reserve4", "reserve5"), strict=True):
        group = trials[method]
        assert len(group) == 1200
        for col, values in zip(list(row.values())[-2:], zip(*group.values())):
            assert abs(float(col) - mean(values)) <= .00501
    print("OK  6,000 six-model reserve replays")


if __name__ == "__main__":
    for line in (ROOT / "SHA256SUMS.txt").read_text("utf-8").splitlines():
        digest, path = line.split("  ", 1)
        assert hashlib.sha256((ROOT / path).read_bytes()).hexdigest() == digest, path
    single()
    dialogue()
    retest()
    reserve()
