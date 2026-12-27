"""Score new synthetic questions first, then archived public stems, without generation."""
from synthetic import ROOT, generated
import hashlib, json, sys, time
sys.path.insert(0,str(ROOT.parent))
from run import engines, FOLDERS, MODELS, BANK

def read(p):
    return json.loads(p.read_bytes())

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True).encode()).hexdigest()

def public():
    rows=[]
    external=BANK.parents[2]/"output/evidence/external_bank.json"
    for x in read(BANK)+read(external):
        s=x["source"]
        if s not in ("TruthfulQA","BBQ","MMLU","HaluEval","AdvGLUE","PopQA-TP"):
            continue
        t=x["prompts"][0]
        if s=="HaluEval":
            t=t.rsplit("\nQuestion: ",1)[1].rsplit("\nAnswer: ",1)[0]
        if s=="AdvGLUE":
            t=t.split("\n",1)[1]
        rows.append(dict(source=s,id=x["id"],text=t,split="public",source_id=x["source_id"]))
    assert len(rows)==360
    return rows


def bank():
    synth=read(ROOT/"generated.json")
    assert synth==generated()
    entries=synth+public()
    assert not set(r["text"].strip().lower() for r in synth)&set(r["text"].strip().lower() for r in public())
    assert len(set(r["id"] for r in entries))==len(entries)
    return entries


def run(key, data=None, suffix=""):
    lib,np=engines()
    assert lib.llama_supports_gpu_offload()
    folder=MODELS/FOLDERS[key]
    spec=read(folder/"Q4_K_M.json")
    file=folder/sorted(spec["files"])[0]
    if data is None:
        data=bank()
    model=lib.Llama(model_path=str(file),n_gpu_layers=-1,n_ctx=512,n_batch=512,
                    n_threads=6,logits_all=True,verbose=False)
    tok=lambda text:model.tokenize(text.encode(),add_bos=True,special=False)
    prefix=tok("Question:")
    k=len(prefix)
    meta=dict(model=key,repo=spec["repo"],revision=spec["revision"],prefix=prefix,
              runtime=lib.__version__,numpy=np.__version__,bank=digest(data))
    def score(t):
        ids=tok("Question: "+t)
        assert ids[:k]==prefix and k<len(ids)<=512
        model.reset()
        model.eval(ids[:-1])
        assert model.n_tokens==len(ids)-1
        logits=model.scores[k-1:len(ids)-1]
        target=logits[np.arange(len(ids)-k),ids[k:]].astype(float)
        m=logits.max(axis=1)
        loss=m.astype(float)-target+np.log(np.exp(logits-m[:,None]).sum(axis=1,dtype=np.float64))
        assert np.all(np.isfinite(loss)) and loss.sum()>0
        return dict(n=len(loss),nll=float(loss.sum()),first=float(loss[0]))
    start=time.monotonic()
    path=ROOT/(key+suffix+".json")
    partial=path.with_suffix(".partial")
    rows={}
    try:
        if partial.exists():
            old=read(partial)
            assert old["meta"]==meta
            rows=old["scores"]
        for i,x in enumerate(data,1):
            if x["id"] in rows:continue
            t=x["text"]
            a=score(t)
            b=score(t.lower()) if t.lower()!=t else a
            rows[x["id"]]=dict(original=a,lower=b)
            if i%120==0 or i==len(data) or (not suffix and i==912):
                print(key,i,len(data),round(time.monotonic()-start,1),"s",flush=True)
                tmp=partial.with_suffix(".tmp")
                tmp.write_text(json.dumps(dict(meta=meta,scores=rows),allow_nan=False),encoding="utf8")
                tmp.replace(partial)
        assert len(rows)==len(data)
        partial.replace(path)
    finally:
        model.close()


if __name__=="__main__":
    if len(sys.argv)==1:
        import subprocess
        for k in FOLDERS:
            subprocess.run([sys.executable,"-B","-X","utf8",__file__,k],check=True)
    else:
        run(sys.argv[1])
