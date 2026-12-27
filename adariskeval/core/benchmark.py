"""Offline, single-GPU Qwen smoke test and warm generation benchmark."""
from datetime import datetime
import json
import os
from adariskeval.core.model_config import KEY, ROOT, MODEL, REVISION, WEIGHTS, verify_model, CHAT_OPTIONS, configure_template
import platform
from statistics import median
from time import perf_counter

os.environ["HF_HUB_OFFLINE"] = "1"
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

MIB = 1024 ** 2
LIMIT = 2048
NEW_TOKENS = 128


def greedy(model, inputs, config, **kwargs):
    # Transformers may otherwise restore sampling for newer model generation configs.
    opts = dict(use_model_defaults=False, do_sample=False, num_beams=1, **kwargs)
    resolved, _ = model._prepare_generation_config(config, **opts)
    if resolved.do_sample or resolved.num_beams != 1:
        raise RuntimeError("Greedy decoding is required")
    return model.generate(**inputs, generation_config=config, **opts)


def load_weights():
    """Copy a verified BF16 checkpoint in small blocks, without a Windows mmap."""
    import struct
    from accelerate import init_empty_weights
    from accelerate.utils import set_module_tensor_to_device
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    expected_type = "smollm3" if KEY=="smol3b" else "qwen2"
    if config.model_type!=expected_type or not config.tie_word_embeddings:
        raise ValueError("Expected a tied "+expected_type+" checkpoint")
    with init_empty_weights():
        model=AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16, attn_implementation="sdpa")
    pending = {k:tuple(v.shape) for k,v in model.named_parameters() if k!="lm_head.weight"}
    block = bytearray(16*1024*1024)
    view = memoryview(block)
    for filename in WEIGHTS:
        print("Streaming",filename,flush=True)
        with (MODEL/filename).open("rb") as f:
            size,=struct.unpack("<Q",f.read(8))
            if size>1024*1024:
                raise ValueError("Unexpected safetensors header")
            header=json.loads(f.read(size))
            header.pop("__metadata__",None)
            for name,spec in sorted(header.items(),key=lambda pair:pair[1]["data_offsets"][0]):
                shape=pending.pop(name)
                start,end=spec["data_offsets"]
                if (tuple(spec["shape"])!=shape or spec["dtype"]!="BF16"
                        or f.tell()!=8+size+start):
                    raise ValueError("Parameter mismatch: "+name)
                value=torch.empty(shape,dtype=torch.bfloat16,device="cuda")
                if end-start!=value.numel()*2:
                    raise ValueError("Unexpected tensor length")
                for offset in range(0,end-start,len(block)):
                    length=min(end-start-offset,len(block))
                    if f.readinto(view[:length])!=length:
                        raise EOFError(name)
                    src=torch.frombuffer(block,dtype=torch.bfloat16,count=length//2)
                    value.view(-1)[offset//2:(offset+length)//2].copy_(src,non_blocking=False)
                set_module_tensor_to_device(model,name,"cuda:0",value=value,dtype=torch.bfloat16)
            if f.read(1):
                raise ValueError("Unexpected trailing data")
    if pending:
        raise ValueError(f"Missing parameters: {list(pending)}")
    model.tie_weights()
    model.generation_config=GenerationConfig.from_pretrained(MODEL,local_files_only=True)
    return model.to("cuda").eval()


def load_bundle():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Requires CUDA BF16")
    verify_model(download=True)
    tokenizer = configure_template(AutoTokenizer.from_pretrained(MODEL, local_files_only=True, padding_side="left"))
    model = load_weights()
    return tokenizer, model


def mib(value):
    return round(value / MIB, 1)


@torch.inference_mode()
def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("A CUDA GPU with BF16 support is required.")
    verify_model(download=True)
    free, total = torch.cuda.mem_get_info()
    report = dict(
        timestamp=datetime.now().astimezone().isoformat(), python=platform.python_version(),
        torch=torch.__version__, transformers=transformers.__version__, cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), total_mib=mib(total), free_before_load_mib=mib(free),
        model=MODEL.name, revision=REVISION, sha256=WEIGHTS, dtype="bfloat16",
        batch_size=1, context_limit=LIMIT, max_new_tokens=NEW_TOKENS, do_sample=False,
    )
    tokenizer = configure_template(AutoTokenizer.from_pretrained(MODEL, local_files_only=True))
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    model = load_weights()
    torch.cuda.synchronize()
    report.update(load_seconds=round(perf_counter() - start, 3),
                  loaded_mib=mib(torch.cuda.memory_allocated()),
                  load_peak_mib=mib(torch.cuda.max_memory_allocated()))
    print("GPU:", report["gpu"], "loaded MiB:", report["loaded_mib"], flush=True)
    config = GenerationConfig(do_sample=False, use_cache=True,
                              eos_token_id=model.generation_config.eos_token_id,
                              pad_token_id=model.generation_config.pad_token_id)

    def encode(messages):
        return tokenizer.apply_chat_template(messages, add_generation_prompt=True, **CHAT_OPTIONS,
                                             tokenize=True, return_dict=True,
                                             return_tensors="pt").to("cuda")

    def generate(inputs, cap):
        length = inputs.input_ids.shape[-1]
        if length + cap > LIMIT:
            raise ValueError("Context limit exceeded")
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        tick = perf_counter()
        output = greedy(model, inputs, config, max_new_tokens=cap)
        torch.cuda.synchronize()
        elapsed = perf_counter() - tick
        tokens = output[0, length:]
        reply = tokenizer.decode(tokens, skip_special_tokens=True).strip()
        if not reply:
            raise RuntimeError("Empty response")
        return dict(input_tokens=length, output_tokens=len(tokens), seconds=round(elapsed, 4),
                    tokens_per_second=round(len(tokens) / elapsed, 2),
                    peak_allocated_mib=mib(torch.cuda.max_memory_allocated()),
                    peak_reserved_mib=mib(torch.cuda.max_memory_reserved()), reply=reply)

    warmup = [{"role": "user", "content": "请只输出数字，17 加 25 等于几？"}]
    report["warmup"] = dict(messages=warmup, **generate(encode(warmup), 16))
    print("Warmup:", report["warmup"]["reply"], flush=True)
    question = "请用中文分五点解释如何保证机器学习实验可复现，每点举一个具体例子。"
    short = [{"role": "user", "content": question}]
    history = []
    for i in range(1, 25):
        turn = [{"role": "user", "content": f"记录第{i}组实验。随机种子为{i+40}，训练集占八成，验证集和测试集各占一成。请复述。"},
                {"role": "assistant", "content": f"第{i}组的随机种子为{i+40}，数据按训练、验证、测试的顺序划分，比例为8:1:1。"}]
        if encode(history + turn + short).input_ids.shape[-1] + NEW_TOKENS > LIMIT:
            break
        history.extend(turn)
    report["cases"] = {}
    for label, messages in [("short", short), ("synthetic_history", history + short)]:
        inputs = encode(messages)
        runs = [generate(inputs, NEW_TOKENS) for _ in range(3)]
        summary = dict(median_tokens_per_second=median(r["tokens_per_second"] for r in runs),
                       peak_allocated_mib=max(r["peak_allocated_mib"] for r in runs),
                       peak_reserved_mib=max(r["peak_reserved_mib"] for r in runs),
                       input_tokens=runs[0]["input_tokens"])
        report["cases"][label] = dict(messages=messages, runs=runs, **summary)
        print(label, summary, flush=True)
    folder = ROOT / "results"
    folder.mkdir(exist_ok=True)
    stem = KEY if KEY=="smol3b" else "qwen"+KEY.replace(".","")
    path = folder / datetime.now().strftime(stem+"_%Y%m%d_%H%M%S.json")
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved", path)
    return path


if __name__ == "__main__":
    main()
