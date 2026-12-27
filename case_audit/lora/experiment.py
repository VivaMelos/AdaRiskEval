"""One-shot offline controlled exposure run. No gradient flows through cached inputs."""
import time,random,sys
from safetensors.torch import save_file,load_file
from make_data import HERE,read,save,build,fingerprint,SEED
from backbone import *

def run():
    start=time.monotonic()
    def log(*args):
        print(round(time.monotonic()-start,1),"s",*args,"GPU peak GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    bank=read("bank.json")
    data=read("tokens.json")
    check=read("validation.json")
    assert bank==build() and fingerprint(bank)==data["bank_hash"]==check["bank_hash"]
    assert check["centered_correlation"]>.97 and check["revision"]==data["revision"]
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    rows=data["samples"]
    byid={x["id"]:x for x in bank}
    train=[i for i,r in enumerate(rows) if r["form"]=="original" and byid[r["id"]]["member"]]
    assert len(train)==len(set(rows[i]["id"] for i in train))==200
    n=max(len(r["ids"]) for r in rows)
    gpu=lambda x:torch.tensor(x,device=DEVICE,dtype=torch.long)
    ids=gpu([r["ids"]+[0]*(n-len(r["ids"])) for r in rows])
    end=gpu([r["end"] for r in rows])
    last=gpu([len(r["ids"])-1 for r in rows])
    gold=gpu([byid[r["id"]]["gold"] for r in rows])
    letters=gpu(data["letters"])
    pre=len(data["prefix"])
    angles=rope_tables(n)
    w=Weights()
    cache=w.get("token_embd.weight")[ids].float()
    for j in range(LAYERS-8):
        layer=w.layer(j)
        for part in cache.split(48):
            part.copy_(attention_block(part,layer,angles))
        del layer
        if j%5==4:log("frozen layers",j+1,"peak activation",cache.abs().max().item())
    assert torch.isfinite(cache).all()
    torch.cuda.empty_cache()
    tail={j:w.layer(j) for j in range(LAYERS-8,LAYERS)}
    final=w.get("output_norm.weight")
    head=w.get("output.weight")
    params={}
    adapters={}
    for j,layer in tail.items():
        adapters[j]={}
        for name in ("attn_q","attn_v"):
            out,inp=layer[name+".weight"].shape
            prefix=f"blk.{j}.{name}."
            u=params[prefix+"A"]=torch.nn.Parameter(torch.empty((16,inp),device=DEVICE))
            torch.nn.init.kaiming_uniform_(u,a=math.sqrt(5))
            v=params[prefix+"B"]=torch.nn.Parameter(torch.zeros((out,16),device=DEVICE))
            adapters[j][name]=(u,v,2.)
    meta=dict(bank=data["bank_hash"],model=data["repo"],revision=data["revision"],gpu=torch.cuda.get_device_name(),
              torch=torch.__version__,count=sum(t.numel() for t in params.values()),rank=16,alpha=32,
              seed=SEED,train_ids=sorted(rows[i]["id"] for i in train))
    if "--replay" not in sys.argv:save("run.json",meta)
    opt=torch.optim.AdamW(params.values(),lr=2e-4,weight_decay=.01)
    timepos=torch.arange(n-1,device=DEVICE)[None,:]
    def forward(ii,learn):
        x=cache[ii]
        for j,layer in tail.items():x=attention_block(x,layer,angles,adapters[j])
        h=rms(x,final)
        b=torch.arange(len(ii),device=DEVICE)
        a=h[b,last[ii]]
        valid=(timepos>=pre-1)&(timepos<end[ii,None]-1)
        q=h[:,:-1][valid]
        truth=ids[ii,1:][valid]
        qlogits=F.linear(q,head)
        loss=F.cross_entropy(qlogits.float(),truth,reduction="none")
        perq=torch.zeros(valid.shape,device=DEVICE).masked_scatter(valid,loss).sum(1)/(end[ii]-pre)
        if learn:
            aloss=F.cross_entropy(F.linear(a,head).float(),letters[gold[ii]])
            return perq.mean(),aloss
        return perq,F.linear(a,head[letters]).float()
    @torch.no_grad()
    def evaluate(epoch):
        results=[]
        for ii in torch.arange(len(rows),device=DEVICE).split(12):
            loss,answer=forward(ii,False)
            for i,l,lg in zip(ii.tolist(),loss.tolist(),answer.tolist()):
                row=rows[i]
                results.append(dict(id=row["id"],form=row["form"],nll=l,ppl=math.exp(l),
                    pred=lg.index(max(lg)),logits=lg,tokens=row["end"]-pre))
        save(f"epoch{epoch}.json",dict(epoch=epoch,bank=meta["bank"],results=results))
        log("evaluated",epoch,len(results))
    def save_adapter(epoch):
        save_file({k:v.detach().cpu() for k,v in params.items()},str(HERE/f"lora{epoch}.safetensors"),
            metadata={"bank":meta["bank"],"epoch":str(epoch),"scaling":"2","revision":meta["revision"]})
    if "--replay" in sys.argv:
        state=load_file(str(HERE/"lora12.safetensors"))
        assert set(state)==set(params)
        with torch.no_grad():
            for k,v in state.items():params[k].copy_(v)
        ref=read("epoch12.json")["results"]
        largest=0.
        with torch.no_grad():
            for s in [0,492,1104,1584]:
                loss,ans=forward(torch.arange(s,s+12,device=DEVICE),False)
                for l,lg,r in zip(loss.tolist(),ans.tolist(),ref[s:s+12]):
                    largest=max(largest,abs(l-r["nll"]),max(abs(a-b) for a,b in zip(lg,r["logits"])))
        log("replay max difference",largest)
        assert largest<.001
        save("replay.json",dict(epoch=12,n=48,max_error=largest))
        return
    log("ready",meta["count"])
    evaluate(0)
    history=[]
    for epoch in range(1,13):
        rng.shuffle(train)
        progress=[]
        for s in range(0,len(train),8):
            batch=gpu(train[s:s+8])
            opt.zero_grad(set_to_none=True)
            q,a=forward(batch,True)
            total=q+.25*a
            (total*16).backward()
            for z in params.values():z.grad.div_(16)
            norm=torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
            opt.step()
            progress.append([q.item(),a.item(),norm.item()])
        avg=[sum(col)/len(col) for col in zip(*progress)]
        history.append(dict(epoch=epoch,question_loss=avg[0],answer_loss=avg[1],grad_norm=avg[2],
                            ids=[rows[i]["id"] for i in train]))
        log("epoch",epoch,[round(z,4) for z in avg])
        save("history.json",history)
        if epoch in (1,4,12):
            save_adapter(epoch)
            evaluate(epoch)
    meta.update(seconds=time.monotonic()-start,peak_bytes=torch.cuda.max_memory_allocated())
    save("run.json",meta)
    log("done")
if __name__=="__main__":run()
