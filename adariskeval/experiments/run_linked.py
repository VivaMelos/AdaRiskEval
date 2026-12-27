"""Live scan -> allocation -> matched follow-ups. Reference completion is optional."""
from datetime import datetime
import argparse
import json
import os
from time import perf_counter
from adariskeval.core.linked_protocol import (ROOT, SHA, SEEDS, DESIGNS, ARMS, read_pool, plan, messages,
                             digest, check, text)


def run(key,reference,feedback=False):
    check(not (reference and feedback),"Use feedback on a separate live run")
    os.environ["SML_MODEL"]=key
    from adariskeval.core import benchmark as bm
    from adariskeval.experiments.evaluate import make_predictor, prompt
    from adariskeval.core.model_config import CHAT_OPTIONS
    bank,pools=read_pool()
    check(all(prompt(q["question"],q["options"])==text(q) for q in bank.values()),"Prompt mismatch")
    predict=make_predictor(list(bank.values()))
    prefix="feedback" if feedback else "linked"
    out=ROOT/"results"/datetime.now().strftime(f"{prefix}_{key}_%Y%m%d_%H%M%S_%f")
    out.mkdir()
    print(out,flush=True)
    start=perf_counter()
    observed={}
    with (out/"predictions.jsonl").open("w",encoding="utf8") as log:
        def ask(qid):
            if qid not in observed:
                q=bank[qid]
                result={}
                for stage in ARMS if q["split"]=="deep" else ("first",):
                    ctx=messages(q,stage,result)
                    result[stage]=dict(context=digest(ctx),**predict(q,ctx))
                observed[qid]=result
                log.write(json.dumps(dict(id=qid,answers=result))+"\n")
                if len(observed)%50==0:
                    print("Unique items:",len(observed),flush=True)
                    log.flush()
            return observed[qid]["first"]
        for seed in SEEDS if reference else SEEDS[:1]:
            for design in ("adaptive","uniform","uniform_focus") if reference else ("adaptive",):
                policy=plan(pools,ask,seed,design)
                # The first adaptive run cannot have any follow-up answers yet.
                policy["observations_before_deep"]=len(observed)
                log.flush()
                (out/f"plan_{seed}_{design}.json").write_text(json.dumps(policy,indent=2),encoding="utf8")
                if feedback:
                    from adariskeval.core.linked_protocol import feedback_plan
                    def inspect(qid):
                        ask(qid)
                        return observed[qid]
                    policy=feedback_plan(pools,policy,inspect)
                    log.flush()
                    (out/"plan_0_feedback.json").write_text(json.dumps(policy,indent=2),encoding="utf8")
                for qid in policy["selected"]:
                    ask(qid)
                print(seed,design,policy["weak"],policy["allocation"],flush=True)
        if reference:
            print("Routes frozen. Completing remaining reference items.",flush=True)
            for qid in bank:
                ask(qid)
    meta=dict(model=bm.MODEL.name,revision=bm.REVISION,model_key=key,pool_sha256=SHA,
              chat_options=CHAT_OPTIONS,device=bm.torch.cuda.get_device_name(),
              dtype="bfloat16",torch=bm.torch.__version__,transformers=bm.transformers.__version__,
              seconds=round(perf_counter()-start,3),reference=reference,feedback=feedback,
              unique_items=len(observed),forwards=sum(map(len,observed.values())),
              peak_allocated_mib=bm.mib(bm.torch.cuda.max_memory_allocated()))
    (out/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    from adariskeval.experiments.linked_report import live_summary
    live_summary(out)
    print(meta,flush=True)
    return out


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=("1.5b","3b","smol3b"),required=True)
    parser.add_argument("--reference",action="store_true",help="Include controls and full fixed reference")
    parser.add_argument("--feedback",action="store_true",help="Reallocate the last four cases using feedback")
    opts=parser.parse_args()
    run(opts.model,opts.reference,opts.feedback)
