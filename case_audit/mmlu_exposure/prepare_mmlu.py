from common import *
from collections import defaultdict,Counter
import pyarrow.parquet as pq
sys.path.insert(0,str(HERE.parent))
from run import engines

def main():
    spec=json.loads((DIR/"Q4_K_M.json").read_bytes())
    lib,np=engines()
    llm=lib.Llama(model_path=str(DIR/sorted(spec["files"])[0]),n_gpu_layers=-1,n_ctx=512,n_batch=512,
        n_threads=6,logits_all=True,verbose=False)
    tok=lambda s:llm.tokenize(s.encode(),add_bos=True,special=False)
    abc=[llm.tokenize(c.encode(),add_bos=False,special=False) for c in "ABCD"]
    assert all(len(a)==1 for a in abc)
    letters=[a[0] for a in abc]
    pre=tok("Question:")
    rng=random.Random(SEED)
    def encode(x):
        block="\n"+"\n".join(c+". "+o for c,o in zip("ABCD",x["options"]))+"\nAnswer:"
        tail=llm.tokenize(block.encode(),add_bos=False,special=False)
        out=[]
        for form in ("original","lower"):
            q=tok("Question: "+x[form])
            if q[:len(pre)]!=pre or len(q)<=len(pre) or len(q)+len(tail)>384:return []
            out.append(dict(id=x["id"],form=form,ids=q+tail,end=len(q)))
        return out
    seen=set()
    data=[]
    info=[]
    for task in SUBJECTS:
        path=ROOT/"data/raw"/(task+".parquet")
        raw=pq.read_table(path).to_pylist()
        counts=Counter()
        pool=defaultdict(list)
        for i,r in enumerate(raw):
            assert r["subject"]==task
            q=r["question"]
            opts=r["choices"]
            norm=" ".join(q.lower().split())
            if not norm or q==q.lower() or len(opts)!=4 or any(not s.strip() for s in opts) or len(set(opts))!=4 or r["answer"] not in range(4):
                counts["invalid_or_no_case"]+=1
                continue
            if norm in seen:
                counts["duplicate"]+=1
                continue
            x=dict(id=f"MMLU/{task}/{i}",subject=task,source_index=i,original=q,lower=q.lower(),options=opts,gold=r["answer"])
            records=encode(x)
            if not records:
                counts["length_or_boundary"]+=1
                continue
            seen.add(norm)
            x.update(tokens=records[0]["end"]-len(pre),length=len(records[0]["ids"]))
            pool[x["gold"]].append(x)
        pairs=[]
        for group in pool.values():
            rng.shuffle(group)
            if len(group)%2:group.pop()
            group.sort(key=lambda x:(x["tokens"],x["length"]))
            pairs.extend(zip(group[::2],group[1::2]))
        info.append(dict(subject=task,n=len(raw),filtered=dict(counts),pairs=len(pairs),sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        print(info[-1],flush=True)
        for i,(a,b) in enumerate(rng.sample(pairs,40)):
            if rng.randrange(2):a,b=b,a
            for m,x in enumerate([a,b]):
                x.update(pair=len(data)//2,split="cal" if i<20 else "test",member_A=m,member_B=1-m)
                data.append(x)
    rng.shuffle(data)
    assert len(data)==400
    samples=[r for x in data for r in encode(x)]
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
    save("bank.json",data)
    save("sources.json",info)
    dump("assignment.csv",[{k:v for k,v in x.items() if k not in ("original","lower","options")} for x in data])
    save("tokens.json",dict(samples=samples,reference=refs,prefix=pre,letters=letters,bank_hash=fingerprint(data),
        repo=spec["repo"],revision=spec["revision"],llama=lib.__version__))
    print("Max len",max(len(r["ids"]) for r in samples),"total",sum(len(r["ids"]) for r in samples),flush=True)
if __name__=="__main__":main()
