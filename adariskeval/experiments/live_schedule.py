"""Run matched scheduling trials with real local inference, no reference answers in policy."""
from datetime import datetime
import json
from time import perf_counter

from adariskeval.experiments.evaluate import make_predictor, INSTRUCTION
from adariskeval.core.benchmark import ROOT, MODEL, REVISION, torch, mib
from adariskeval.tools.prepare import PILOT, build, as_jsonl, sha
from adariskeval.core.scheduler import METHODS, schedule


def main(bundle=None):
    items = build()
    if PILOT.read_bytes() != as_jsonl(items):
        raise ValueError("Unexpected dataset")
    lookup = {item["id"]: item for item in items}
    pools = {}
    for q in items:
        pools.setdefault(q["dim"], []).append(q["id"])
    predict = make_predictor(items, bundle)
    runs = []
    # Rotate execution order across trials to avoid always running one method first.
    for i, seed in enumerate((0, 1, 2)):
        for method in METHODS[i:] + METHODS[:i]:
            start = perf_counter()
            steps = list(schedule(pools, lambda qid: predict(lookup[qid]),
                                  method=method, seed=seed, budget=30))
            elapsed = perf_counter()-start
            run = dict(seed=seed, method=method, seconds=elapsed, steps=steps)
            print(seed, method, round(elapsed, 3), steps[-1]["n"], flush=True)
            runs.append(run)
    log = dict(model=MODEL.name, revision=REVISION, data_sha256=sha(PILOT),
               gpu=torch.cuda.get_device_name(), peak_allocated_mib=mib(torch.cuda.max_memory_allocated()),
               instruction=INSTRUCTION, dtype="bfloat16", runs=runs)
    path = ROOT/"results"/datetime.now().strftime("live_%Y%m%d_%H%M%S_%f.json")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(log, indent=2), encoding="utf-8")
    print(path)
    return path


if __name__ == "__main__":
    main()
