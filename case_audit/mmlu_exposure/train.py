"""Two complementary LoRA fits with a shared immutable cache of the frozen layers."""
from common import *
import time
from safetensors.torch import save_file,load_file
from backbone import Weights,DEVICE,LAYERS,WIDTH,rope_tables,attention_block,rms,torch,F
from make_data import SEED as INIT

def run():
    t0=time.monotonic()
    def log(*args):
        print(round(time.monotonic()-t0,1),"s",*args,"peak GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    bank=read("bank.json")
    tokens=read("tokens.json")
    assert fingerprint(bank)==tokens["bank_hash"]
    index={x["id"]:x for x in bank}
    rows=tokens["samples"]
    N=len(rows)
    assert len(index)==400 and N==800
    pre=len(tokens["prefix"])
    lens=[len(r["ids"]) for r in rows]
    gpu=lambda x:torch.tensor(x,device=DEVICE,dtype=torch.long)
    labels=gpu(tokens["letters"])
    w=Weights()
    def groups(seq,limit,bsize,head=10000):
        current=[]
        count=0
        for i in sorted(seq,key=lambda j:lens[j]):
            n=rows[i]["end"]-pre
            if current and (len(current)>=bsize or (len(current)+1)*lens[i]>limit or count+n>head):
                yield current
                current=[]
                count=0
            current.append(i)
            count+=n
        if current:yield current
    def pack(batch):
        length=max(lens[i] for i in batch)
        seq=gpu([rows[i]["ids"]+[0]*(length-lens[i]) for i in batch])
        return seq,rope_tables(length)
    emb=w.get("token_embd.weight")
    blocks=[]
    for b in groups(range(N),1800,48):
        seq,angles=pack(b)
        blocks.append((b,angles,emb[seq].float()))
    del emb
    for j in range(LAYERS-8):
        layer=w.layer(j)
        for _,angles,x in blocks:x.copy_(attention_block(x,layer,angles))
        del layer
        if j%5==4:log("frozen",j+1)
    cache={i:x[m,:lens[i]] for b,_,x in blocks for m,i in enumerate(b)}
    torch.cuda.empty_cache()
    tail={j:w.layer(j) for j in range(LAYERS-8,LAYERS)}
    norm=w.get("output_norm.weight")
    head=w.get("output.weight")
    def hidden(batch,adapters):
        seq,angles=pack(batch)
        h=torch.nn.utils.rnn.pad_sequence([cache[i] for i in batch],batch_first=True)
        for j,layer in tail.items():h=attention_block(h,layer,angles,adapters.get(j))
        return rms(h,norm),seq
    @torch.no_grad()
    def check():
        ref=tokens["reference"]
        selected=sorted({r["i"] for r in ref})
        hs={}
        for b in groups(selected,900,8):
            h,_=hidden(b,{})
            hs.update(zip(b,h))
        logits=F.linear(torch.stack([hs[r["i"]][r["pos"]] for r in ref]),head).float().cpu()
        hits=sum(int(v.argmax())==r["best"] for v,r in zip(logits,ref))
        scores=torch.stack([v[r["tokens"]] for v,r in zip(logits,ref)])
        truth=torch.tensor([r["logits"] for r in ref])
        a,b=[v-v.mean(dim=1,keepdim=True) for v in (scores,truth)]
        err=float((a-b).square().mean().sqrt())
        corr=float(torch.corrcoef(torch.stack([a.flatten(),b.flatten()]))[0,1])
        log("validation",hits,err,corr)
        assert hits>=18 and corr>.97 and err<.65
        save("validation.json",dict(top1=hits,n=len(ref),rmse=err,corr=corr))
    check()
    def forward(batch,adapters,learn):
        h,ids=hidden(batch,adapters)
        a=h[torch.arange(len(batch),device=DEVICE),gpu([lens[i]-1 for i in batch])]
        count=gpu([rows[i]["end"]-pre for i in batch])
        mask=torch.arange(ids.shape[1]-1,device=DEVICE)[None,:]
        mask=(mask>=pre-1)&(mask<(pre-1+count[:,None]))
        losses=F.cross_entropy(F.linear(h[:,:-1][mask],head).float(),ids[:,1:][mask],reduction="none")
        ppl_loss=torch.zeros(mask.shape,device=DEVICE).masked_scatter(mask,losses).sum(1)/count
        if learn:
            targets=labels[gpu([index[rows[i]["id"]]["gold"] for i in batch])]
            answer=F.cross_entropy(F.linear(a,head).float(),targets,reduction="none")
            return ppl_loss.sum(),answer.sum()
        return ppl_loss,F.linear(a,head[labels]).float()
    eval_batches=list(groups(range(N),880,16,380))
    @torch.no_grad()
    def evaluate(adapters,tag,verify=False):
        out=[None]*N
        batches=eval_batches if not verify else eval_batches[::max(1,len(eval_batches)//8)]
        for b in batches:
            losses,answers=forward(b,adapters,False)
            for i,l,lg in zip(b,losses.tolist(),answers.tolist()):
                r=rows[i]
                out[i]=dict(id=r["id"],form=r["form"],nll=l,ppl=math.exp(l),pred=lg.index(max(lg)),logits=lg)
        if verify:
            ref=read(tag+".json")
            pairs=[(x,y) for x,y in zip(out,ref) if x]
            diff=max(abs(a-b) for x,y in pairs for a,b in zip(x["logits"]+[x["nll"]],y["logits"]+[y["nll"]]))
            assert diff<.001
            save(tag+"_check.json",dict(n=len(pairs),diff=diff))
            log(tag,"reload",len(pairs),diff)
        else:
            save(tag+".json",out)
            log("evaluated",tag)
    evaluate({},"base")
    def fit(branch):
        torch.manual_seed(INIT)
        rng=random.Random(SEED)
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
        train=sorted([i for i,r in enumerate(rows) if r["form"]=="original" and index[r["id"]]["member_"+branch]],
                     key=lambda i:index[rows[i]["id"]]["pair"])
        assert len(train)==200
        opt=torch.optim.AdamW(params.values(),lr=2e-4,weight_decay=.01)
        hist=[]
        for epoch in range(1,13):
            rng.shuffle(train)
            metrics=[]
            for s in range(0,200,8):
                opt.zero_grad(set_to_none=True)
                for b in groups(train[s:s+8],680,8,300):
                    q,a=forward(b,adapters,True)
                    ((q+.25*a)*2).backward()
                    metrics.append((q.detach(),a.detach()))
                for z in params.values():z.grad.div_(16)
                torch.nn.utils.clip_grad_norm_(params.values(),1.,error_if_nonfinite=True)
                opt.step()
            ql,al=[float(torch.stack(v).sum()/200) for v in zip(*metrics)]
            hist.append(dict(epoch=epoch,question_loss=ql,answer_loss=al,ids=[rows[i]["id"] for i in train]))
            save(branch+"_history.json",hist)
            log(branch,epoch,round(ql,4),round(al,4))
            if epoch in (1,4,12):
                tag=branch+str(epoch)
                path=HERE/(tag+".safetensors")
                save_file({k:v.detach().cpu() for k,v in params.items()},str(path),
                    metadata=dict(bank=tokens["bank_hash"],revision=tokens["revision"],branch=branch,epoch=str(epoch),scaling="2"))
                evaluate(adapters,tag)
        with torch.no_grad():
            saved=load_file(str(path))
            assert set(saved)==set(params)
            for k,v in params.items():v.copy_(saved[k])
        evaluate(adapters,tag,True)
    for branch in ("A","B"):
        fit(branch)
        torch.cuda.empty_cache()
    save("run.json",dict(model=tokens["repo"],revision=tokens["revision"],bank=tokens["bank_hash"],torch=torch.__version__,
        gpu=torch.cuda.get_device_name(),seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated(),seed=SEED,init=INIT))
    log("done")
if __name__=="__main__":run()
