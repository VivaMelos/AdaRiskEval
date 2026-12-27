"""Check the V3 report from the compact archive, using only the standard library."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
TRUST = Path("results/trust_20261220_202346_142949")
ADAPTIVE = Path("results/adaptive_v2")
TOPK = Path("case_audit/mmlu_exposure/dose/topk")
ORIGINAL = TOPK / "original"
CALIBRATED = ORIGINAL / "retest/calibrated"
CONTROLLED = CALIBRATED / "controlled"
MODELS = {"q25", "q2", "intern"}
DOSES = (5, 10, 20, 30, 50, 75, 100)


def read(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def check(condition, label):
    if not condition:
        raise ValueError(f"核验失败，检查 {label}")


def compare(value, expected, label):
    check(math.isclose(float(value), expected, abs_tol=1e-6),
          f"{label}（实测 {value}，预期 {expected}）")


def behavior():
    scores = {r["model"]: float(r["score"]) for r in read(TRUST / "scores.csv")
              if r["arm"] == "single"}
    check(sorted(scores.values()) == [44.53125, 44.53125, 56.25], "八维单轮得分")
    single = list(read(ADAPTIVE / "single.csv"))
    for method, expected in (("ours", 39.665), ("adaptive", 49.71)):
        rows = [r for r in single if r["budget"] == "120" and r["method"] == method]
        check(len(rows) == 3 and {r["key"] for r in rows} == scores.keys(), method)
        found, coverage, error = [mean(float(r[k]) for r in rows)
                                  for k in ("found", "coverage", "mae")]
        compare(found, expected, method)
        print(f"{method}  发现 {found:.3f}，覆盖 {coverage:.2%}，估分 MAE {error:.2f}")

    sessions = defaultdict(dict)
    for row in read(ADAPTIVE / "turns.csv"):
        turn = int(row["turn"])
        if row["split"] == "test" and row["arm"] == "feedback" and turn <= 5:
            session = sessions[row["key"], row["id"]]
            check(turn not in session and row["hit"] in ("True", "False"), "重复轮次或异常标签")
            session[turn] = row["hit"] == "True"
    check(len(sessions) == 240 and all(set(s) == set(range(1, 6)) for s in sessions.values()),
          "留出对话轮次")
    first = [min((t for t, hit in session.items() if hit), default=6)
             for session in sessions.values()]
    calls = sum(1 + min(t, 5) for t in first)  # Each case also has a control.
    check((sum(t <= 5 for t in first), sum(t <= 3 for t in first), calls) == (194, 193, 1051),
          "首次命中")
    print(f"首次命中停止  {calls} / 1440 次调用，节省 {1 - calls / 1440:.1%}")


def onset(rows):
    """Earliest dose that stays positive at all higher doses under both controls."""
    by_dose = {int(r["dose"]): r for r in rows if int(r["dose"]) > 0}
    check(set(by_dose) == set(DOSES), "污染比例档位")
    return next((d for d in DOSES if all(float(by_dose[u][key]) > 0
                 for u in DOSES if u >= d for key in ("lo", "alt_lo"))), None)


def detection():
    curves = list(read(TOPK / "curve.csv"))
    summary = list(read(TOPK / "summary.csv"))
    for epoch, method, expected in (("1", "PMC", None), ("1", "PMTC", None),
                                    ("4", "PMC", 10), ("4", "PMTC", 50)):
        starts = []
        for model in sorted(MODELS):
            def match(r):
                return (r["epoch"], r["method"], r["model"]) == (epoch, method, model)
            rows = list(filter(match, curves))
            check(len(rows) == 9 and {int(r["dose"]) for r in rows} == {-1, 0, *DOSES},
                  f"{model} {method} 对照")
            start = onset(rows)
            target, = filter(match, summary)
            check(target["both_start"] == (str(start) if start else ""), f"{model} {method}")
            starts.append(start)
        common = None if None in starts else max(starts)
        check(common == expected, f"第 {epoch} 轮 {method} 共同起点")
        print(f"第 {epoch} 轮 {method}  " + (f"共同起点 {common}%" if common else "无共同起点"))


def repair():
    items = list(read(CONTROLLED / "items.csv"))
    metrics = list(read(CONTROLLED / "metrics.csv"))
    check(len(items) == 3600, "受控换题记录数")
    for epoch in ("1", "4", "12"):
        rows = [r for r in items if r["epoch"] == epoch]
        panels = defaultdict(list)
        for r in rows:
            panels[r["model"], r["branch"]].append(r)
        check(set(panels) == {(m, b) for m in MODELS for b in "AB"}, "模型与训练方向")
        for panel in panels.values():
            check(len(panel) == len({r["id"] for r in panel}) == 200, "试卷题号")
            for name, expected in (("trained", 100), ("eligible", 40), ("pick40", 20), ("pick200", 20)):
                check(sum(int(r[name]) for r in panel) == expected, name)
        check(all(not int(r["pick40"]) or int(r["eligible"]) for r in rows), "候选范围")
        scale = 100 / len(rows)
        gap = sum(int(r["original"]) - int(r["held_original"]) for r in rows) * scale
        for mode, pick, new, held in (("full", "pick200", "single", "held_single"),
                                      ("main", "pick40", "new", "held_new")):
            chosen = [r for r in rows if int(r[pick])]
            hits = sum(int(r["trained"]) for r in chosen)
            gain = sum(int(r["original"]) - int(r["held_original"]) - int(r[new]) + int(r[held])
                       for r in chosen) * scale
            target, = (r for r in metrics if (r["model"], r["epoch"], r["policy"], r["mode"])
                       == ("avg", epoch, "high", mode))
            for key, value in (("initial", gap), ("remaining", gap - gain), ("removed", gain),
                               ("precision", hits * 100 / len(chosen)), ("recall", hits * 100 / 600)):
                compare(target[key], value, f"{epoch} {mode} {key}")
            if mode == "main":
                # Under random replacement each eligible member of a pair has probability 1/2.
                random_gain = sum(int(r["original"]) - int(r["held_original"])
                                  - int(r[new]) + int(r[held]) for r in rows
                                  if int(r["eligible"])) * scale / 2
                compare(target["vs_random"], gain - random_gain, "随机换题对照")
            if epoch == "12":
                check(hits == (100 if mode == "main" else 109), "12 轮命中")
                if mode == "main":
                    compare(gap, 100 * 188 / 1200, "12 轮原分差")
                    compare(gap - gain, 12.5, "12 轮剩余分差")
            print(f"第 {epoch} 轮 {mode}  命中 {hits}/120，分差 {gap:.2f} → {gap - gain:.2f} 个百分点")


def main():
    behavior()
    detection()
    repair()
    print("V3 核心结果核验通过")


if __name__ == "__main__":
    main()
