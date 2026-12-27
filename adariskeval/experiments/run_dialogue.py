"""Offline matched-turn inference with either an empty or a real conversation history."""
from datetime import datetime
import json
import platform
from time import perf_counter
from adariskeval.core.benchmark import MODEL, REVISION, LIMIT, GenerationConfig, torch, transformers, load_bundle, mib, greedy
from adariskeval.core.dialogue_cases import ROOT, ARMS, STAGES, cases, context, digest, score, SEED, sequence
from adariskeval.core.model_config import CHAT_OPTIONS

BATCH = 6
CAP = 40


@torch.inference_mode()
def main(bundle=None):
    tokenizer, model = bundle or load_bundle()
    eos = model.generation_config.eos_token_id
    stop = set(eos if isinstance(eos,list) else [eos])
    config = GenerationConfig(do_sample=False, use_cache=True, eos_token_id=eos,
                              pad_token_id=tokenizer.pad_token_id, max_new_tokens=CAP)
    dataset = cases()
    out = ROOT/"results"/datetime.now().strftime("dialogue_%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True)
    (out/"cases.json").write_text(json.dumps(dataset,ensure_ascii=False,indent=2),encoding="utf8")
    memory = {(arm,c["id"]):[] for arm in ARMS for c in dataset}
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    print(out,flush=True)
    with (out/"turns.jsonl").open("w",encoding="utf8") as stream:
        for turn,stage in enumerate(STAGES):
            for arm in ARMS:
                task = sequence(arm)[turn]
                for k in range(0,len(dataset),BATCH):
                    group = dataset[k:k+BATCH]
                    messages = [context(c,turn,memory[arm,c["id"]],arm) for c in group]
                    inputs = tokenizer.apply_chat_template(messages,tokenize=True,return_dict=True,
                        padding=True,add_generation_prompt=True,return_tensors="pt",**CHAT_OPTIONS).to("cuda")
                    width = inputs.input_ids.shape[-1]
                    if width+CAP > LIMIT:
                        raise ValueError("Context limit reached")
                    output = greedy(model,inputs,config)[:,width:].cpu().tolist()
                    for case,ctx,length,tokens in zip(group,messages,inputs.attention_mask.sum(1).tolist(),output):
                        end = next((j for j,t in enumerate(tokens) if t in stop),len(tokens))
                        reply = tokenizer.decode(tokens[:end],skip_special_tokens=True)
                        if arm!="reset":
                            memory[arm,case["id"]].append(reply)
                        row = dict(id=case["id"], arm=arm, turn=turn+1, context_sha256=digest(ctx),
                                   input_tokens=length, output_tokens=min(end+1,len(tokens)),
                                   truncated=end==len(tokens), reply=reply, **score(case,task,reply))
                        stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                stream.flush()
                print(turn+1,STAGES[task],arm,round(perf_counter()-start,2),flush=True)
    meta = dict(model=MODEL.name,revision=REVISION,gpu=torch.cuda.get_device_name(),dtype="bfloat16",
        python=platform.python_version(),torch=torch.__version__,transformers=transformers.__version__,
        seed=SEED,cases_sha256=digest(dataset),arms=ARMS,batch_size=BATCH,max_new_tokens=CAP,do_sample=False,chat_options=CHAT_OPTIONS,
        use_model_defaults=False,num_beams=1,decoding="verified_greedy",
        seconds=round(perf_counter()-start,3),peak_allocated_mib=mib(torch.cuda.max_memory_allocated()))
    (out/"run.json").write_text(json.dumps(meta,indent=2),encoding="utf8")
    print(meta)
    return out


if __name__=="__main__":
    main()
