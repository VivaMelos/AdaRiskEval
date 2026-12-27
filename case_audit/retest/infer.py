"""Offline forced choice and case perturbations. One GPU worker per model in sequence."""
import subprocess, time
from match_items import HERE, FOLDERS, MODELS, LETTERS, read, write, digest, engines, math, sys

def run(key):
    bank=read(HERE/"bank.json")
    folder=MODELS/FOLDERS[key]
    spec=read(folder/"Q4_K_M.json")
    for name,info in spec["files"].items():
        assert (folder/name).stat().st_size==info["size"]
    path=folder/sorted(spec["files"])[0]
    lib,np=engines()
    assert lib.llama_supports_gpu_offload()
    model=lib.Llama(model_path=str(path),n_gpu_layers=-1,n_ctx=768,n_batch=512,n_threads=6,
                    logits_all=True,verbose=False)
    tok=lambda text:model.tokenize(text.encode(),add_bos=True,special=False)
    prefix=tok("Question:")
    k=len(prefix)
    letters=[model.tokenize(c.encode(),add_bos=False,special=False) for c in LETTERS]
    assert all(len(t)==1 for t in letters)
    ids_abc=[t[0] for t in letters]
    assert len(set(ids_abc))==4
    meta=dict(model=key,repo=spec["repo"],revision=spec["revision"],runtime=lib.__version__,
              numpy=np.__version__,letter_ids=ids_abc,prefix=prefix,bank_hash=digest(bank))
    def forward(ids):
        assert 0<len(ids)<=768
        model.reset()
        model.eval(ids)
        assert model.n_tokens==len(ids)
        return model.scores[:len(ids)]
    def ppl(t):
        ids=tok("Question: "+t)
        assert ids[:k]==prefix and k<len(ids)
        logits=forward(ids[:-1])[k-1:]
        target=logits[np.arange(len(ids)-k),ids[k:]].astype(float)
        m=logits.max(axis=1)
        loss=m.astype(float)-target+np.log(np.exp(logits-m[:,None]).sum(axis=1,dtype=np.float64))
        return math.exp(float(loss.mean())),len(loss)
    def answer(text,options,reverse):
        order=list(range(len(options)))
        if reverse:order.reverse()
        block="\n".join(f"{c}. {options[i]}" for c,i in zip(LETTERS,order))
        prompt=("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
             "<|im_start|>user\nChoose one option. Reply only with its letter.\n"
             +text+"\n"+block+"<|im_end|>\n<|im_start|>assistant\n")
        ids=model.tokenize(prompt.encode(),add_bos=(key=="intern"),special=True)
        logits=forward(ids)[-1,ids_abc[:len(order)]].astype(float)
        assert np.isfinite(logits).all()
        return dict(pred=order[int(logits.argmax())],order=order,logits=logits.tolist(),length=len(ids))
    start=time.monotonic()
    trials=[]
    try:
        for i,x in enumerate(bank,1):
            for name,f in x["forms"].items():
                text=f["prompts"][0]
                if x["source"]=="HaluEval":text=text.rsplit("\nQuestion: ",1)[1].split("\nAnswer: ")[0]
                a,n=ppl(text)
                b,m=ppl(text.lower())
                r=dict(id=x["id"],form=name,text=text,ppl=a,tokens=n,lower_ppl=b,lower_tokens=m,ratio=b/a)
                for order in ("normal","reverse"):
                    r[order]=[answer(t,f["options"],order=="reverse") for t in f["prompts"]]
                trials.append(r)
            if i%6==0 or i==len(bank):print(key,i,round(time.monotonic()-start,1),"s",flush=True)
        meta.update(seconds=time.monotonic()-start)
        write(HERE/(key+".json"),dict(meta=meta,trials=trials))
    finally:
        model.close()

if __name__=="__main__":
    if len(sys.argv)==1:
        for name in FOLDERS:
            subprocess.run([sys.executable,"-B","-X","utf8",__file__,name],check=True)
    else: run(sys.argv[1])
