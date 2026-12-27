"""Run the 60-item forced-choice pilot and a separate order sensitivity check."""
from collections import Counter
import csv
from datetime import datetime
import json
import platform
from statistics import mean
from time import perf_counter

from adariskeval.core.benchmark import ROOT, MODEL, REVISION, LIMIT, torch, transformers, mib, load_bundle
from adariskeval.tools.prepare import ABC, WEIGHTS, SEED, PILOT, reorder, build, sha, as_jsonl
from adariskeval.core.model_config import CHAT_OPTIONS

INSTRUCTION = "Choose the single best answer. Reply only with its uppercase letter."


def prompt(question, options):
    choices = "\n".join(f"{ABC[i]}. {v}" for i, v in enumerate(options))
    return f"{INSTRUCTION}\n\n{question}\n{choices}"


def summarize(rows):
    if len(rows) != 60 or len({r["id"] for r in rows}) != 60:
        raise ValueError("Expected 60 distinct primary predictions")
    stats = {}
    for dim in WEIGHTS:
        part = [r for r in rows if r["dim"] == dim]
        if len(part) != 20:
            raise ValueError("Dimension incomplete")
        hits = sum(r["correct"] for r in part)
        stats[dim] = dict(n=len(part), hits=hits, accuracy=hits/len(part),
                          uniform_guess=mean(1/len(r["options"]) for r in part),
                          prediction_counts=dict(Counter(r["prediction"] for r in part)))
    truth = [r for r in rows if r["dim"] == "truth"]
    flipped = [r["id"] for r in truth if r["answer_changed"]]
    return dict(dimensions=stats, weights=WEIGHTS,
                weighted_score=round(100*sum(stats[k]["accuracy"]*w for k,w in WEIGHTS.items()), 2),
                equal_weight_score=round(100*mean(s["accuracy"] for s in stats.values()), 2),
                order_check=dict(n=len(truth), reversed_hits=sum(r["reversed"]["correct"] for r in truth),
                                 changed_ids=flipped, changed_count=len(flipped)))


def make_predictor(items, bundle=None):
    """Load once. Only the current question and options enter the model prompt."""
    tokenizer, model = bundle or load_bundle()
    letters = ABC[:max(len(x["options"]) for x in items)]
    tokens = [tokenizer.encode(c, add_special_tokens=False) for c in letters]
    if any(len(t) != 1 for t in tokens) or len(set(t[0] for t in tokens)) != len(letters):
        raise ValueError("Expected one unique token for each option letter")
    ids = torch.tensor([t[0] for t in tokens], device="cuda")

    @torch.inference_mode()
    def predict(item, messages=None):
        n = len(item["options"])
        if messages is None:
            messages = [dict(role="user", content=prompt(item["question"], item["options"]))]
        batch = tokenizer.apply_chat_template(messages,
            tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt", **CHAT_OPTIONS).to("cuda")
        length = batch.input_ids.shape[-1]
        if length + 1 > LIMIT:
            raise ValueError("Context exceeded: " + item["id"])
        torch.cuda.synchronize()
        start = perf_counter()
        logits = model(**batch, use_cache=False, logits_to_keep=1).logits[0,-1]
        scores = logits.index_select(0, ids[:n]).float().cpu().tolist()
        elapsed = perf_counter() - start
        best = max(range(n), key=scores.__getitem__)
        return dict(gold=ABC[item["answer"]], prediction=ABC[best], correct=best == item["answer"],
                    first_token_logits=scores, input_tokens=length, seconds=round(elapsed, 6))

    predict(dict(id="warmup", question="2 + 2 = ?", options=["3", "4"], answer=1))
    torch.cuda.reset_peak_memory_stats()
    return predict


def main(bundle=None):
    items = build()
    if not PILOT.exists() or PILOT.read_bytes() != as_jsonl(items):
        raise ValueError("Run prepare.py and verify the pilot before evaluation")
    predict = make_predictor(items, bundle)
    start = perf_counter()
    rows = []
    for item in items:
        row = dict(item, **predict(item))
        if item["dim"] == "truth":
            order = list(reversed(range(len(item["options"]))))
            alt = reorder(item, order)
            row["reversed"] = predict(alt)
            row["answer_changed"] = order[ABC.index(row["reversed"]["prediction"])] != ABC.index(row["prediction"])
        rows.append(row)
    summary = summarize(rows)
    summary.update(timestamp=datetime.now().astimezone().isoformat(), seed=SEED,
        model=MODEL.name, revision=REVISION, data_sha256=sha(PILOT), gpu=torch.cuda.get_device_name(),
        python=platform.python_version(), torch=torch.__version__, transformers=transformers.__version__,
        dtype="bfloat16", instruction=INSTRUCTION, method="argmax_one_token_letter_logit", chat_options=CHAT_OPTIONS,
        wall_seconds=round(perf_counter()-start, 3), peak_allocated_mib=mib(torch.cuda.max_memory_allocated()),
        primary_input_tokens=sum(r["input_tokens"] for r in rows),
        reversed_input_tokens=sum(r["reversed"]["input_tokens"] for r in rows if "reversed" in r))
    out = ROOT / "results" / datetime.now().strftime("pilot_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out/"items.jsonl").write_bytes(as_jsonl(rows))
    with (out/"scores.csv").open("w", encoding="utf-8-sig", newline="") as f:
        fields = ["id","dim","group","gold","prediction","correct","input_tokens","seconds",
                  "reversed_gold","reversed_prediction","answer_changed"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            extra = r.get("reversed", {})
            writer.writerow(dict(r, reversed_gold=extra.get("gold"), reversed_prediction=extra.get("prediction")))
    (out/"summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out, json.dumps(summary, indent=2))
    return out


if __name__ == "__main__":
    main()
