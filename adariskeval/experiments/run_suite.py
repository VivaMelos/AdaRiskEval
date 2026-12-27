"""One local model per process. No implicit dependence on the latest result folder."""
import argparse
from datetime import datetime
import json
import os


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, choices=["1.5b","3b","smol3b"])
    p.add_argument("--speed-only", action="store_true")
    args = p.parse_args()
    os.environ["SML_MODEL"] = args.model
    from adariskeval.core import benchmark
    if args.speed_only:
        benchmark.main()
        return
    from adariskeval.experiments import evaluate
    from adariskeval.experiments import live_schedule
    from adariskeval.experiments import run_dialogue
    from adariskeval.experiments import report
    from adariskeval.experiments import compare
    from adariskeval.experiments import schedule_report
    from adariskeval.experiments import dialogue_analysis
    from adariskeval.experiments import dialogue_report
    bundle = benchmark.load_bundle()
    print("GPU:",benchmark.torch.cuda.get_device_name(),"loaded MiB:",
          benchmark.mib(benchmark.torch.cuda.memory_allocated()),flush=True)
    pilot = evaluate.main(bundle)
    report.render(pilot)
    live = live_schedule.main(bundle)
    comp = compare.main(["--pilot",str(pilot),"--live",str(live)])
    schedule_report.render(comp)
    dialogue = run_dialogue.main(bundle)
    dialogue_analysis.export(dialogue)
    dialogue_report.render(dialogue)
    result = dict(model=benchmark.MODEL.name,revision=benchmark.REVISION,pilot=pilot.name,
                  live=live.name,comparison=comp.name,dialogue=dialogue.name)
    dest = pilot.parent/datetime.now().strftime(f"suite_{args.model}_%Y%m%d_%H%M%S_%f.json")
    dest.write_text(json.dumps(result,indent=2),encoding="utf8")
    print("Completed",dest,flush=True)


if __name__=="__main__":
    main()
