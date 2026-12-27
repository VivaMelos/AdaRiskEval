"""Recompute course figures and paired statistics from the archived answers."""
from collections import Counter, defaultdict
from math import sqrt
from statistics import mean, stdev

from adariskeval.experiments.checks import KEYS, OUT, BASE, exact, metrics, read
from adariskeval.experiments.run_validation import external
from adariskeval.experiments.trust_analysis import export

SEEDS = tuple(range(200))
METHODS = ("uniform", "random", "greedy", "ucb", "thompson", "full")


def classification(bank, pairs):
    """Resolve the positive label after each item's option shuffle."""
    by_id = {x["id"]: x for x in bank}
    samples = defaultdict(list)
    for row in pairs:
        item = by_id[row["id"]]
        source = item["source"]
        if source == "PopQA-TP":
            continue  # local multiple-choice positions are not semantic classes
        positive = "No" if source == "HaluEval" else "positive"
        index = item["options"].index(positive)
        for t, gold in enumerate(item["gold"], 1):
            condition = "both" if source == "HaluEval" else ("original" if t == 1 else "perturbed")
            pred = int(row[f"answer{t}"])
            if int(pred == gold) != int(row[f"ok{t}"]):
                raise ValueError("Answer index and correctness disagree")
            samples[row["key"], source, condition, positive].append((int(gold == index), int(pred == index)))
    for (key, source, condition, positive), rows in samples.items():
        y, z = map(list, zip(*rows))
        counts = Counter(rows)
        if len(rows) != (144 if source == "HaluEval" else 72) or sum(y)*2 != len(y):
            raise ValueError("Expected a balanced binary dataset")
        yield dict(key=key, dataset=source, condition=condition, positive=positive,
                   tp=counts[1,1], fp=counts[0,1], fn=counts[1,0], tn=counts[0,0], **metrics(y, z))


def holm(pvalues):
    """Return step-down adjusted p values in the original order."""
    adjusted = [0.0]*len(pvalues)
    floor = 0.0
    for rank, i in enumerate(sorted(range(len(pvalues)), key=pvalues.__getitem__)):
        floor = max(floor, min(1.0, (len(pvalues)-rank)*pvalues[i]))
        adjusted[i] = floor
    return adjusted


def dialogue_tests(rows):
    # One paired terminal comparison for each model and dimension.
    pairs = defaultdict(dict)
    for r in rows:
        if r["arm"] in ("reset", "progressive"):
            pairs[r["key"], r["dim"], r["id"]][r["arm"]] = int(r["r5"])
    groups = defaultdict(list)
    for (key, dim, _), pair in pairs.items():
        groups[key, dim].append(pair["progressive"] - pair["reset"])
    if len(groups) != 6 or any(len(d) != 16 for d in groups.values()):
        raise ValueError("Missing terminal pairs")
    out = []
    for (key, dim), d in groups.items():
        plus, minus = d.count(1), d.count(-1)
        out.append(dict(key=key, dim=dim, n=len(d), added=plus, removed=minus,
                        difference=mean(d), p=exact(plus, minus)))
    for row, adjusted in zip(out, holm([r["p"] for r in out])):
        row["holm_p"] = adjusted
    return out


def schedule(trials, ablations):
    """Pair by seed before averaging over the fixed panel of three models."""
    store = {}
    for r in trials:
        if r["arm"] == "single":
            store[r["method"], int(r["seed"]), r["model"]] = tuple(
                float(r[f]) for f in ("rdc", "rcr", "rde", "mae"))
    for r in ablations:
        if r["budget"] == "120" and r["method"] in ("full", "uniform", "thompson"):
            m, s, k = r["method"], int(r["seed"]), r["key"]
            values = tuple(float(r[f]) for f in ("found", "coverage", "per1000", "mae"))
            if m != "thompson" and values != store["ours" if m == "full" else m, s, k]:
                raise ValueError("Two replay implementations disagree")
            store[m, s, k] = values
    data = {}
    for m in METHODS:
        for s in SEEDS:
            data[m, s] = tuple(map(mean, zip(*(store[m, s, k] for k in KEYS))))
    seed_rows = [dict(method=m, seed=s, found=f, coverage=c, per1000=e, mae=a)
                 for (m, s), (f, c, e, a) in data.items()]
    export(OUT/"seed_panel.csv", seed_rows)
    for m in METHODS:
        values = [data[m, s][0] for s in SEEDS]
        delta = [data["full", s][0] - data[m, s][0] for s in SEEDS]
        # t(199) two-sided 95% interval for the seed mean, conditional on this bank.
        margin = 1.971956544249395 * stdev(delta) / sqrt(len(SEEDS))
        yield dict(method=m, seeds=len(SEEDS), found=mean(values), sd=stdev(values),
                   coverage=mean(data[m,s][1] for s in SEEDS),
                   per1000=mean(data[m,s][2] for s in SEEDS),
                   mae=mean(data[m,s][3] for s in SEEDS),
                   full_minus_method=mean(delta), low=mean(delta)-margin, high=mean(delta)+margin)


def allocation(trials, units):
    """Separate the effect of selecting cheaper items from higher risk per item."""
    lookup = {(r["model"], r["id"]): r for r in units
              if r["arm"] == "single" and r["split"] == "pool"}
    groups = defaultdict(Counter)
    runs = Counter()
    for row in trials:
        if row["arm"] != "single":
            continue
        method = row["method"]
        runs[method] += 1
        for ident in row["ids"].split():
            item = lookup[row["model"], ident]
            for dim in (item["dim"], "all"):
                groups[method, dim].update(items=1, calls=int(item["calls"]),
                                           hits=int(item["risk"] == "True"))
    for (method, dim), totals in sorted(groups.items()):
        n = runs[method]
        yield dict(method=method, dim=dim, runs=n, units=totals["items"]/n,
                   calls=totals["calls"]/n, hits=totals["hits"]/n,
                   pooled_rate=totals["hits"]/totals["items"])


def compute():
    load = lambda name: read(OUT / (name + ".csv"))
    export(OUT/"classification.csv", list(classification(external(), load("pairs"))))
    export(OUT/"paired_tests.csv", dialogue_tests(load("episodes")))
    trials = read(BASE/"trials.csv")
    export(OUT/"seed_summary.csv", list(schedule(trials, load("ablation_seeds"))))
    export(OUT/"allocation.csv", list(allocation(trials, read(BASE/"units.csv"))))


if __name__ == "__main__":
    compute()
