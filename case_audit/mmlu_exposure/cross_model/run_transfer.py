"""Run the same frozen assignment on each target. Each stage has its own CUDA process."""
import sys,json,subprocess
from pathlib import Path
OUT=Path(__file__).resolve().parent
M=OUT.parent
sys.path[:0]=[str(M),str(M/"repair"),str(M.parent)]
import common as cfg
import make_data as md
def configure(key):
    assert key in md.TRANSFER_SEEDS
    md.configure_transfer(key)
    cfg.DIR=md.DIR
    cfg.HERE=OUT/key
    cfg.HERE.mkdir(exist_ok=True)

def rotated(cal):
    # Same reference handling and batch packing as the position pilot.
    import infer
    infer.POSITIONS=True
    infer.CAL=cal
    infer.PREFIX="position_detector/cal_" if cal else "repair/positions_"
    flagged=json.loads((M/"repair/forms.json").read_bytes())
    keys={r["id"]:r["i"] for r in flagged}
    data=[dict(x,i=keys.get(x["id"],-1)) for x in cfg.read("bank.json") if x["split"]==("cal" if cal else "test")]
    return infer,data

def prepare():
    from run import engines
    spec=json.loads((md.DIR/"Q4_K_M.json").read_bytes())
    lib,np=engines()
    llm=lib.Llama(model_path=str(md.DIR/sorted(spec["files"])[0]),n_gpu_layers=-1,n_ctx=1024,n_batch=512,
        n_threads=6,logits_all=True,verbose=False)
    tok=lambda s:llm.tokenize(s.encode(),add_bos=True,special=False)
    abc=[llm.tokenize(c.encode(),add_bos=False,special=False) for c in "ABCD"]
    assert all(len(a)==1 for a in abc)
    letters=[a[0] for a in abc]
    pre=tok("Question:")
    bank=json.loads((M/"bank.json").read_bytes())
    samples=[]
    for x in bank:
        block="\n"+"\n".join(c+". "+o for c,o in zip("ABCD",x["options"]))+"\nAnswer:"
        tail=llm.tokenize(block.encode(),add_bos=False,special=False)
        for f in ("original","lower"):
            q=tok("Question: "+x[f])
            assert q[:len(pre)]==pre and len(q)>len(pre) and len(q)+len(tail)<512,(x["id"],len(q),len(tail))
            samples.append(dict(id=x["id"],form=f,ids=q+tail,end=len(q)))
            if f=="original":x.update(tokens=len(q)-len(pre),length=len(q)+len(tail))
    refs=[]
    for i in [0,1,6,127,356,505,674,779]:
        ids=samples[i]["ids"]
        llm.reset()
        llm.eval(ids)
        for at in [len(pre)-1,samples[i]["end"]-2,len(ids)-1]:
            scores=llm.scores[at].astype(float)
            pick=np.argpartition(scores,-32)[-32:].tolist()+letters
            refs.append(dict(i=i,pos=at,tokens=pick,logits=scores[pick].tolist(),best=int(scores.argmax())))
    llm.close()
    cfg.save("bank.json",bank)
    cfg.save("tokens.json",dict(samples=samples,reference=refs,prefix=pre,letters=letters,bank_hash=cfg.fingerprint(bank),
        repo=spec["repo"],revision=spec["revision"],llama=lib.__version__))
    print("max tokens",max(len(r["ids"]) for r in samples),flush=True)
    for cal in (True,False):
        infer,data=rotated(cal)
        infer.encode(data)
def main():
    phases=("prepare","train","cal","test")
    if len(sys.argv)>2:
        key,phase=sys.argv[1:]
        configure(key)
        print("stage",key,phase,flush=True)
        if phase=="prepare":prepare()
        elif phase=="train":
            import train
            train.run()
        elif phase in ("cal","test"):
            infer,data=rotated(phase=="cal")
            infer.run(data)
        else:raise ValueError(phase)
        return
    keys=[sys.argv[1]] if len(sys.argv)==2 else ["q2","intern"]
    failures=[]
    for key in keys:
        for stage in phases:
            p=subprocess.run([sys.executable,"-B","-X","utf8",__file__,key,stage])
            if p.returncode:
                failures.append((key,stage,p.returncode))
                break
    if failures:raise RuntimeError(failures)
if __name__=="__main__":main()
