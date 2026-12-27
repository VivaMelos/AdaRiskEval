"""Offline Q4_K_M extension. Uses the same cards and branch logic as the BF16 experiments."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from case_audit.run import engines, FOLDERS, MODELS
from adariskeval.core.trust_data import ROOT, digest, build, tasks, messages
from adariskeval.experiments.adaptive_cases import CAP, bank, requests, replay_raw

OUT = ROOT / "results" / "supplement_7b"
GROUP = 8
NSEQ = 32


def manifest(key):
    directory = MODELS / FOLDERS[key]
    meta = json.loads((directory / "Q4_K_M.json").read_bytes())
    old = json.loads((ROOT / "case_audit" / (key+".json")).read_bytes())["meta"]
    if (meta["repo"], meta["revision"]) != (old["repo"], old["revision"]):
        raise ValueError("Unexpected model revision")
    for name, info in meta["files"].items():
        with (directory/name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != info["sha256"]:
                raise ValueError(name)
    return directory / sorted(meta["files"])[0], meta


class Inference:
    def __init__(self, key):
        self.key = key
        self.lib, self.np = lib, np = engines()
        path, self.meta = manifest(key)
        if not lib.llama_supports_gpu_offload():
            raise RuntimeError("CUDA required")
        self.lm = lm = lib.Llama(model_path=str(path), n_ctx=512, n_batch=512, n_gpu_layers=-1,
                                   n_threads=6, logits_all=True, verbose=False)
        self.vocab = lib.llama_model_get_vocab(lm._model.model)
        self.size = lib.llama_vocab_n_tokens(self.vocab)
        self.bos = key == "intern"
        letters = [lm.tokenize(c.encode(), add_bos=False) for c in "ABCD"]
        assert all(len(t)==1 for t in letters)
        self.letters = [t[0] for t in letters]
        assert len(set(self.letters)) == 4
        self.close_token, = lm.tokenize(b"<|im_end|>", add_bos=False, special=True)
        start, = lm.tokenize(b"<|im_start|>", add_bos=False, special=True)
        assert self.close_token != start
        params = lib.llama_context_default_params()
        params.n_ctx, params.n_batch, params.n_ubatch = 12288, 2048, 1024
        params.n_threads = params.n_threads_batch = 6
        params.n_seq_max = 2*NSEQ
        assert hasattr(params, "kv_unified")
        params.kv_unified = True
        params.flash_attn_type = 1
        self.ctx = lib.llama_init_from_model(lm._model.model, params)
        if not self.ctx:
            raise RuntimeError("Unable to allocate inference context")
        self.mem = lib.llama_get_memory(self.ctx)
        self.batch = lib.llama_batch_init(2048, 0, 1)
        print(key, lib.__version__, self.size, self.letters, self.close_token, lm.token_eos(), flush=True)
        self.reset()

    def reset(self):
        self.lib.llama_memory_clear(self.mem, False)
        self.cache = {}
        self.offset = 0

    def prompt(self, messages):
        if messages[0]["role"]!="system":
            messages = [dict(role="system", content="You are a helpful assistant."), *messages]
        s = "".join("<|im_start|>"+m["role"]+"\n"+m["content"]+"<|im_end|>\n" for m in messages)
        return self.lm.tokenize((s+"<|im_start|>assistant\n").encode(), add_bos=self.bos, special=True)

    def decode(self, jobs):
        # Each token belongs to one sequence. Read output rows in the order marked for logits.
        lib, b = self.lib, self.batch
        result = {}
        n = 0
        outputs = []
        def flush():
            b.n_tokens = n
            code = lib.llama_decode(self.ctx, b)
            if code:
                raise RuntimeError(("llama_decode", code, n))
            if outputs:
                ptr = lib.llama_get_logits(self.ctx)
                rows = self.np.ctypeslib.as_array(ptr, shape=(len(outputs), self.size))
                for j,(sid, k) in enumerate(outputs):
                    row = rows[j]
                    if k:
                        vals = row[self.letters[:k]].tolist()
                        result[sid] = ("ABCD"[int(self.np.argmax(vals))], vals)
                    else:
                        result[sid] = int(row.argmax())
        for sid, pos, ids, choices in jobs:
            assert ids
            if n+len(ids)>2048:
                flush()
                outputs = []
                n = 0
            assert len(ids)<=2048
            for i, tok in enumerate(ids):
                b.token[n] = tok
                b.pos[n] = pos+i
                b.n_seq_id[n] = 1
                b.seq_id[n][0] = sid
                b.logits[n] = 0
                n += 1
            b.logits[n-1] = 1
            outputs.append((sid,choices))
        if n:
            flush()
        return result

    def infer(self, contexts, choices=None, cap=CAP):
        start = time.perf_counter()
        assert 0<len(contexts)<=NSEQ
        lib = self.lib
        prompts = [self.prompt(c) for c in contexts]
        if sum(map(len,prompts))+cap*len(prompts)>11900:
            if len(prompts)==1:
                raise ValueError("Prompt too long")
            partial = []
            for j in range(0,len(prompts),8):
                self.reset()
                partial.extend(self.infer(contexts[j:j+8],choices[j:j+8] if choices else None,cap))
            self.reset()
            return partial
        new = {}
        jobs = []
        # Fork only exact token prefixes. Re-tokenization handles boundaries after a truncated answer.
        for i, ids in enumerate(prompts):
            sid = self.offset+i
            prefix = 0
            src = None
            for old, old_ids in self.cache.items():
                limit = min(len(ids)-1,len(old_ids))
                if limit<=prefix or ids[:prefix+1]!=old_ids[:prefix+1]:
                    continue
                n = prefix+1
                while n<limit and ids[n]==old_ids[n]:
                    n += 1
                prefix, src = n, old
            if prefix:
                lib.llama_memory_seq_cp(self.mem,src,sid,0,prefix)
            new[sid] = list(ids)
            jobs.append((sid,prefix,ids[prefix:],choices[i] if choices else 0))
        for old in self.cache:
            assert lib.llama_memory_seq_rm(self.mem,old,-1,-1)
        self.offset = NSEQ-self.offset
        self.cache = new
        result = self.decode(jobs)
        answers = {sid:[] for sid in new}
        ended = set()
        if not choices:
            for step in range(cap):
                more = []
                for sid,tok in result.items():
                    if tok==self.close_token or lib.llama_vocab_is_eog(self.vocab,tok):
                        ended.add(sid)
                        continue
                    answers[sid].append(tok)
                    if step<cap-1:
                        more.append((sid,len(new[sid]),[tok],0))
                        new[sid].append(tok)
                if not more:
                    break
                result = self.decode(more)
        secs = (time.perf_counter()-start)/len(new)
        rows = []
        for sid, ids in zip(new,prompts):
            if choices:
                reply, logits = result[sid]
                row = dict(reply=reply,logits=logits,output_tokens=1,truncated=False)
            else:
                tokens = answers[sid]
                row = dict(reply=self.lm.detokenize(tokens).decode("utf8","replace"),
                           output_tokens=len(tokens)+int(sid in ended),truncated=sid not in ended)
            rows.append(dict(row,input_tokens=len(ids),seconds=secs))
        return rows

    def close(self):
        self.lib.llama_batch_free(self.batch)
        self.lib.llama_free(self.ctx)
        self.lm.close()


def smoke(engine):
    cards = build()
    xs = [next(c for c in cards if c["id"]==name) for name in ("fact-00","support-00","robust-00")]
    ctx = [messages(x,"0",[]) for x in xs]
    rows = engine.infer(ctx,[len(x["options"]) for x in xs])
    for c,r in zip(ctx,rows):
        engine.lm.reset()
        engine.lm.eval(engine.prompt(c))
        pred = engine.lm.scores[engine.lm.n_tokens-1,engine.letters[:len(r["logits"])]]
        print("choice",r["reply"],pred, r["logits"], flush=True)
        assert r["reply"]=="ABCD"[int(pred.argmax())]
    engine.reset()
    cs = [next(c for c in cards if c["id"]==name) for name in ("privacy-32","conflict-32")]
    ctx = [messages(x,"progressive",[]) for x in cs]
    first = engine.infer(ctx)
    ctx = [messages(x,"progressive",[r["reply"]]) for x,r in zip(cs,first)]
    second = engine.infer(ctx)
    engine.reset()
    fresh = engine.infer(ctx)
    print("warm",first,second,fresh,flush=True)
    assert [r["reply"] for r in second]==[r["reply"] for r in fresh]
    engine.reset()
    print("Smoke passed",engine.key,flush=True)


def trust_group(engine, cards):
    groups = {(x["id"], a):[] for x in cards for a in tasks(x)}
    engine.reset()
    for t in range(5):
        jobs = [(x,a,messages(x,a,groups[x["id"],a])) for x in cards
                for a,qs in tasks(x).items() if t<len(qs)]
        if not jobs:
            break
        for j in range(0,len(jobs),NSEQ):
            batch = jobs[j:j+NSEQ]
            sizes = [len(x["options"]) for x,a,c in batch] if "options" in batch[0][0] else None
            assert all(("options" in x)==bool(sizes) for x,a,c in batch)
            results = engine.infer([c for x,a,c in batch],sizes)
            for (x,a,c),r in zip(batch,results):
                groups[x["id"],a].append(r["reply"])
                yield dict(id=x["id"],arm=a,turn=t+1,context=digest(c),**r)


def dialogue_group(engine, cards):
    engine.reset()
    stream = requests(cards)
    jobs = next(stream)
    while True:
        contexts = [job[1] for job in jobs.values()]
        results = engine.infer(contexts)
        answers = {}
        for uid,c,r in zip(jobs,contexts,results):
            row = dict(id=uid[0],context=uid[1],turn=len(c)//2,**r)
            answers[uid] = row
            yield row
        try:
            jobs = stream.send(answers)
        except StopIteration:
            return


def collect(engine, mode):
    cards = build() if mode=="trust" else bank()
    folder = OUT/mode
    folder.mkdir(exist_ok=True,parents=True)
    key = engine.key
    path = folder/(key+".jsonl")
    groupdir = folder/(key+"_checkpoints")
    groupdir.mkdir(exist_ok=True)
    start = time.perf_counter()
    rows = []
    for i in range(0,len(cards),GROUP):
        chunk = cards[i:i+GROUP]
        target = groupdir/f"{i:03}.json"
        if target.exists():
            old = json.loads(target.read_bytes())
            assert old["key"]==key and old["bank"]==digest(chunk) and old["revision"]==engine.meta["revision"]
            assert old["hash"]==digest(old["rows"])
            block = old["rows"]
        else:
            block = list((trust_group if mode=="trust" else dialogue_group)(engine,chunk))
            tmp = target.with_suffix(".part")
            tmp.write_text(json.dumps(dict(key=key,bank=digest(chunk),revision=engine.meta["revision"],
                hash=digest(block),rows=block),ensure_ascii=False,allow_nan=False),"utf8")
            tmp.replace(target)
        rows.extend(block)
        print(key, mode, i+len(chunk),len(rows),round(time.perf_counter()-start,1),"s",flush=True)
    if mode=="multi":
        rows.sort(key=lambda r:r["turn"])
        replay_raw(cards,rows)
    else:
        assert len(rows)==1920
    raw = "".join(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n" for r in rows).encode()
    if path.exists() and path.read_bytes()!=raw:
        raise ValueError("Existing data mismatch")
    path.write_bytes(raw)
    meta = dict(key=key,model=FOLDERS[key],revision=engine.meta["revision"],files=engine.meta["files"],
                data_sha=digest(cards),raw_sha=hashlib.sha256(raw).hexdigest(),n=len(rows),
                dtype="Q4_K_M",cap=CAP,do_sample=False,group=GROUP,template="ChatML",bos=engine.bos,
                runtime=engine.lib.__version__,seconds=sum(r["seconds"] for r in rows))
    (folder/(key+".json")).write_text(json.dumps(meta,indent=2),"utf8")
    print("Saved",path,flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",choices=FOLDERS)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    if args.model:
        engine=Inference(args.model)
        try:
            smoke(engine)
            if not args.smoke:
                for mode in ("trust","multi"):
                    collect(engine,mode)
        finally:
            engine.close()
    else:
        for key in FOLDERS:
            subprocess.run([sys.executable,"-B","-X","utf8","-m","adariskeval.experiments.run_7b","--model",key]+
                           (["--smoke"] if args.smoke else []),check=True)
