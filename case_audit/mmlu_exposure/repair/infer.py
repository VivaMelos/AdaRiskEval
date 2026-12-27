"""Score fixed material offline with frozen Qwen2.5 and each archived LoRA."""
from build import *
import subprocess,time
CAL="--position-cal" in sys.argv
POSITIONS="--positions" in sys.argv or CAL
PREFIX="position_detector/cal_" if CAL else ("repair/positions_" if POSITIONS else "repair/")
def encode(data):
    sys.path.insert(0,str(HERE.parent))
    from run import engines
    lib,_=engines()
    spec=json.loads((DIR/"Q4_K_M.json").read_bytes())
    ref=read("tokens.json")
    assert ref["revision"]==spec["revision"]
    original={r["id"]:r["ids"] for r in ref["samples"] if r["form"]=="original"}
    model=lib.Llama(model_path=str(DIR/sorted(spec["files"])[0]),vocab_only=True,n_ctx=512,verbose=False)
    tok=lambda s,b:model.tokenize(s.encode(),add_bos=b,special=False)
    seq=[]
    for x in data:
        for form in (("original",) if POSITIONS else ("original","rewrite","new")):
            q=tok("Question: "+x[form],True)
            for shift in range(4):
                opts,order=option_order(x,form,shift)
                if POSITIONS and shift:
                    opts=[o.replace("None of the above","None of the other options") for o in opts]
                    if CAL:
                        refs="Both "+"ABCD"[order.index(0)]+" and "+"ABCD"[order.index(1)]
                        opts=[refs if o in ("Both A and B","both of the above.") else o for o in opts]
                block="\n"+"\n".join(c+". "+o for c,o in zip("ABCD",opts))+"\nAnswer:"
                ids=q+tok(block,False)
                if shift==0 and form=="original":assert ids==original[x["id"]]
                assert len(ids)<512
                seq.append(dict(id=x["id"],form=form,shift=shift,order=order,ids=ids))
    model.close()
    save(PREFIX+"encoded.json",dict(seq=seq,hash=fingerprint(data),letters=ref["letters"]))
    print(len(seq),sum(len(r["ids"]) for r in seq),flush=True)

def run(data):
    from backbone import Weights,LAYERS,rope_tables,attention_block,rms,torch,F,DEVICE
    from safetensors.torch import load_file
    from safetensors import safe_open
    t=time.monotonic()
    def log(*args):print(round(time.monotonic()-t,1),"s",*args,flush=True)
    encoded=read(PREFIX+"encoded.json")
    assert encoded["hash"]==fingerprint(data)
    rows=encoded["seq"]
    assert len(rows)==(800 if POSITIONS else 768)
    w=Weights()
    lens=[len(r["ids"]) for r in rows]
    def groups():
        b=[]
        for i in sorted(range(len(rows)),key=lambda j:lens[j]):
            if b and (len(b)+1)*lens[i]>1400:
                yield b
                b=[]
            b.append(i)
        if b:yield b
    emb=w.get("token_embd.weight")
    cache=[]
    for batch in groups():
        n=max(lens[i] for i in batch)
        seq=torch.tensor([rows[i]["ids"]+[0]*(n-lens[i]) for i in batch],device=DEVICE)
        cache.append((batch,rope_tables(n),emb[seq].float()))
    del emb
    for j in range(LAYERS-8):
        layer=w.layer(j)
        for _,angles,x in cache:x.copy_(attention_block(x,layer,angles))
        del layer
        if j%5==4:log("frozen",j+1)
    torch.cuda.empty_cache()
    tail={j:w.layer(j) for j in range(LAYERS-8,LAYERS)}
    norm=w.get("output_norm.weight")
    head=w.get("output.weight")[encoded["letters"]]
    run_meta=read("run.json")
    scores=[]
    checks={}
    for tag in ("base","A12","B12"):
        adapters={}
        if tag!="base":
            file=HERE/(tag+".safetensors")
            with safe_open(str(file),framework="pt") as f:meta=f.metadata()
            assert meta["bank"]==run_meta["bank"] and meta["revision"]==run_meta["revision"] and meta["branch"]==tag[0] and meta["epoch"]=="12"
            params=load_file(str(file),device=DEVICE)
            for j in tail:
                adapters[j]={}
                for name in ("attn_q","attn_v"):
                    prefix=f"blk.{j}.{name}."
                    adapters[j][name]=(params[prefix+"A"],params[prefix+"B"],float(meta["scaling"]))
        ref={r["id"]:r for r in read(tag+".json") if r["form"]=="original"}
        diff=[]
        conflicts=[]
        for batch,angles,h in cache:
            z=h
            for j,layer in tail.items():z=attention_block(z,layer,angles,adapters.get(j))
            last=torch.stack([z[k,lens[i]-1] for k,i in enumerate(batch)])
            lg=F.linear(rms(last,norm),head).float().tolist()
            for i,v in zip(batch,lg):
                r=rows[i]
                pred=r["order"][v.index(max(v))]
                if r["form"]=="original" and not r["shift"]:
                    prev=ref[r["id"]]
                    diff.append(max(abs(a-b) for a,b in zip(v,prev["logits"])))
                    if prev["pred"]!=pred:conflicts.append(r["id"])
                scores.append(dict(tag=tag,id=r["id"],form=r["form"],shift=r["shift"],pred=pred,logits=v))
        log(tag,len(diff),len(conflicts),max(diff))
        checks[tag]=dict(n=len(diff),conflicts=conflicts,max_logit_diff=max(diff))
    save(PREFIX+"output.json",dict(forms_hash=fingerprint(data),checks=checks,scores=scores))
    log("done",len(scores))
if __name__=="__main__":
    data=read("repair/forms.json")
    assert data==build()
    if POSITIONS:
        lookup={x["id"]:x["i"] for x in data}
        data=[dict(x,i=lookup.get(x["id"],-1)) for x in read("bank.json") if x["split"]==("cal" if CAL else "test")]
    if "--encode" in sys.argv:encode(data)
    else:
        subprocess.run([sys.executable,"-B","-X","utf8",__file__,"--encode",*sys.argv[1:]],check=True)
        run(data)
