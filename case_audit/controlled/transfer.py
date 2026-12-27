"""Test frozen GGUF models on balanced new, fictional tasks with no membership labels."""
from design import ABC, ROOT, bank, variants, digest, prompt, save
import sys, json, time, argparse
sys.path.insert(0,str(ROOT.parent))
from run import engines,FOLDERS,MODELS


def subset():
    # Two calibration pairs and four test pairs per template and answer.
    return [x for x in bank() if x["rep"] in (0,1,4,5,6,7)]


def main(key, *, data=None, render=variants, format_prompt=prompt, out=ROOT):
    lib,np=engines()
    assert lib.llama_supports_gpu_offload()
    folder=MODELS/FOLDERS[key]
    spec=json.loads((folder/"Q4_K_M.json").read_bytes())
    path=folder/sorted(spec["files"])[0]
    model=lib.Llama(model_path=str(path),n_gpu_layers=-1,n_ctx=256,n_batch=256,
                    n_threads=6,logits_all=True,verbose=False)
    try:
        tok=lambda s:model.tokenize(s.encode(),add_bos=True,special=False)
        prefix=tok("Question:")
        k=len(prefix)
        if data is None:
            data=subset()
        labels=[model.tokenize((" "+c).encode(),add_bos=False,special=False) for c in ABC]
        assert all(len(z)==1 for z in labels) and len({z[0] for z in labels})==4
        idx=[z[0] for z in labels]
        print(key,idx,flush=True)
        scores={}
        start=time.monotonic()
        for i,x in enumerate(data,1):
            scores[x["id"]]=record={}
            for version,text in render(x).items():
                stem=tok("Question: "+text)
                p=format_prompt(x,version,text)
                ids=tok(p)
                assert len(ids)<=256 and ids[:len(stem)]==stem and stem[:k]==prefix
                if i==1:
                    assert all(tok(p+" "+c)==ids+[z] for c,z in zip(ABC,idx))
                model.reset()
                model.eval(ids)
                assert model.n_tokens==len(ids)
                n=len(stem)-k
                logits=model.scores[k-1:len(stem)-1]
                high=logits.max(axis=1)
                nll=(high.astype(float)-logits[np.arange(n),stem[k:]]+
                     np.log(np.exp(logits-high[:,None]).sum(axis=1,dtype=np.float64))).sum()
                record[version]=dict(n=n,nll=float(nll),bytes=len((" "+text).encode()),
                                     logits=model.scores[len(ids)-1,idx].astype(float).tolist())
            if i%32==0:
                print(key,i,round(time.monotonic()-start,1),"seconds",flush=True)
        save(out/f"gguf_{key}.json",dict(meta=dict(repo=spec["repo"],revision=spec["revision"],
             bank=digest(data),runtime=lib.__version__,letters=idx),scores=scores))
    finally:
        model.close()


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",choices=FOLDERS)
    main(p.parse_args().model)
