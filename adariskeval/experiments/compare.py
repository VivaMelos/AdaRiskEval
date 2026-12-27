"""Paired offline replay. The full-pool score is used for assessment only."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, pstdev

from adariskeval.experiments.report import ROOT, audit, check
from adariskeval.core.scheduler import METHODS, schedule

BUDGETS = (15, 30, 45, 60)
METRICS = ("weak_credit", "errors_found", "score_mae", "signed_error", "tokens",
           "safety_n", "truth_n", "utility_n")


def measure(step, tokens, meta):
    n, errors = step["n"], step["errors"]
    # Compare integer ratios by cross multiplication so ties are exact.
    weakest = [d for d in n if all(errors[d]*n[k] >= errors[k]*n[d] for k in n)]
    rates = {d:s["accuracy"] for d,s in meta["dimensions"].items()}
    credit = mean(float(rates[d] == min(rates.values())) for d in weakest)
    estimate = 100 * sum(w*(1-errors[d]/n[d]) for d,w in meta["weights"].items())
    delta = round(estimate-meta["weighted_score"], 9)
    return dict(weak_credit=credit, errors_found=sum(errors.values()), score_mae=abs(delta),
                signed_error=delta, tokens=tokens, **{d+"_n": k for d,k in n.items()})


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def replay(meta, rows, seeds):
    pools = defaultdict(list)
    cache = {}
    for r in rows:
        pools[r["dim"]].append(r["id"])
        cache[r["id"]] = {k:r[k] for k in ("correct","prediction","input_tokens")}
    records, matched = [], {}
    for seed in range(seeds):
        configs = [(m,3,BUDGETS) for m in METHODS] + [("adaptive",k,(30,)) for k in (1,5)]
        for method, initial, budgets in configs:
            tokens, trace = 0, []
            for step in schedule(pools, cache.__getitem__, method=method, seed=seed,
                                 budget=max(budgets), initial=initial):
                tokens += step["input_tokens"]
                if seed < 3 and initial == 3 and step["step"] <= 30:
                    trace.append(step)
                if step["step"] not in budgets:
                    continue
                scores = measure(step, tokens, meta)
                if step["step"] == 60:
                    check(scores["score_mae"] == 0 and scores["weak_credit"] == 1
                          and tokens == meta["primary_input_tokens"], "Full budget did not converge")
                records.append(dict(seed=seed,method=method,initial=initial,budget=step["step"],**scores))
            if trace:
                matched[seed,method] = trace
    return records, matched


def aggregate(records):
    groups = defaultdict(list)
    for r in records:
        groups[r["budget"], r["method"], r["initial"]].append(r)
    result = []
    for (b,method,k), runs in sorted(groups.items()):
        base = groups[b,"uniform",3]
        check([r["seed"] for r in runs] == [r["seed"] for r in base], "Unpaired samples")
        row = dict(budget=b, method=method, initial=k, seeds=len(runs))
        for field in METRICS:
            values = [r[field] for r in runs]
            diff = [v-u[field] for v,u in zip(values,base)]
            row[field] = round(mean(values), 6)
            row[field+"_sd"] = round(pstdev(values), 6)
            row[field+"_delta"] = round(mean(diff), 6)
            row[field+"_delta_sd"] = round(pstdev(diff), 6)
        result.append(row)
    return result


def verify_live(path, meta, matched):
    log = json.loads(path.read_text("utf-8"))
    for key in ("model","revision","instruction","dtype","data_sha256","gpu"):
        check(meta[key] == log[key], "Different live setup: " + key)
    live = []
    seen = set()
    for r in log["runs"]:
        key = r["seed"],r["method"]
        check(key not in seen and matched[key] == r["steps"], f"Live/replay mismatch {key}")
        seen.add(key)
        tokens = sum(s["input_tokens"] for s in r["steps"])
        live.append(dict(seed=key[0], method=key[1], seconds=r["seconds"],
                         **measure(r["steps"][-1], tokens, meta)))
    check(seen == set(matched), "Missing live trial")
    return live


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--live", type=Path)
    parser.add_argument("--seeds", type=int, default=1000)
    args = parser.parse_args(argv)
    check(args.seeds >= 3, "At least three seeds required")
    base = ROOT/"results"
    pilot = args.pilot or sorted(base.glob("pilot_*"))[-1]
    meta, rows = audit(pilot)
    records, matched = replay(meta, rows, args.seeds)
    summary = aggregate(records)
    live = verify_live(args.live, meta, matched) if args.live else []
    out = base/datetime.now().strftime("comparison_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    write_csv(out/"replay.csv", records)
    write_csv(out/"summary.csv", summary)
    if live:
        write_csv(out/"live.csv", live)
    metadata = dict(pilot=pilot.name, live=args.live.name if args.live else None,
                    model=meta["model"], data_sha256=meta["data_sha256"], seeds=args.seeds,
                    weights=meta["weights"], full_score=meta["weighted_score"],
                    full_tokens=meta["primary_input_tokens"], dimensions=meta["dimensions"])
    (out/"config.json").write_text(json.dumps(metadata,indent=2), encoding="utf-8")
    print(out, "live decisions verified:", len(live)*30)
    for g in summary:
        print(*(g[k] for k in ("budget","method","initial","weak_credit","errors_found","score_mae","tokens")))
    return out


if __name__ == "__main__":
    main()
