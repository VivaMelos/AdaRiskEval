"""Nested, equal-budget training, with one immutable trunk cache per model."""
from plan import *
import time,subprocess

def main(k):
    import make_data as md
    if k!='q25':md.configure_transfer(k)
    from backbone import Weights,DEVICE,LAYERS,WIDTH,rope_tables,attention_block,rms,torch,F
    from safetensors.torch import save_file
    INIT=721903
    torch.set_num_threads(4)
    src=archive(k); dest=D/k;dest.mkdir(exist_ok=True)
    original=load(src/'run.json')
    assert original['init']==INIT and original['seed']==400712
    t0=time.monotonic()
    def log(*args):
        print(round(time.monotonic()-t0,1),"s",*args,"peak GB",round(torch.cuda.max_memory_allocated()/1e9,2),flush=True)
    bank=load(src/"bank.json")
    tokens=load(src/"tokens.json")
    assert fingerprint(bank)==tokens["bank_hash"]
    index={x["id"]:x for x in bank}
    rows=tokens["samples"]
    table=load(M/'case_sweep'/(k+'_tokens.json'))
    assert table['digest']==fingerprint(table['rows']) and table['revision']==tokens['revision'] and table['bank']==tokens['bank_hash']
    raw={r['id']:i for i,r in enumerate(rows) if r['form']=='original'}
    assert len(raw)==400
    rows=list(rows)
    first=len(rows)
    for r in table['rows']:
        i=bank[r['i']]['id']
        if i in A and r['form']=='r50':
            rows.append(dict(id=i,form='r50',rep=r['rep'],ids=r['ids'],end=len(r['ids'])))
    N=len(rows)
    assert len(index)==400 and N==1800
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
    for b in list(groups(range(first),1800,48))+list(groups(range(first,N),1800,48)):
        seq,angles=pack(b)
        blocks.append((b,angles,emb[seq].float()))
    del emb
    for j in range(LAYERS-8):
        layer=w.layer(j)
        for _,angles,x in blocks:x.copy_(attention_block(x,layer,angles))
        del layer
        if j%5==4:log("frozen",j+1)
    # Keep the infrequently used perturbed hidden states off the GPU between evaluations.
    cache={i:(x[m,:lens[i]].cpu() if i>=first else x[m,:lens[i]].clone()) for b,_,x in blocks for m,i in enumerate(b) if i>=first or rows[i]['form']=='original' or i in {r['i'] for r in tokens['reference']}}
    del blocks,x
    torch.cuda.empty_cache()
    tail={j:w.layer(j) for j in range(LAYERS-8,LAYERS)}
    norm=w.get("output_norm.weight")
    head=w.get("output.weight")
    def hidden(batch,adapters):
        seq,angles=pack(batch)
        h=torch.nn.utils.rnn.pad_sequence([cache[i] for i in batch],batch_first=True).to(DEVICE)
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
        save(dest/"validation.json",dict(top1=hits,n=len(ref),rmse=err,corr=corr))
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

    @torch.no_grad()
    def evaluate(adapters):
        torch.cuda.empty_cache()
        out={i:dict(reps={}) for i in A}
        for batch in groups([raw[i] for i in A],1500,32,700):
            losses,logits=forward(batch,adapters,False)
            for i,l,z in zip(batch,losses.tolist(),logits.tolist()):
                out[rows[i]['id']].update(nll=l,n=rows[i]['end']-pre,logits=z)
        for batch in groups(range(first,N),1700,48,1700):
            h,seq=hidden(batch,adapters)
            count=gpu([lens[i]-pre for i in batch])
            mask=torch.arange(seq.shape[1]-pre,device=DEVICE)[None,:]<count[:,None]
            z=h[:,pre-1:-1][mask]
            target=seq[:,pre:][mask]
            loss=torch.cat([F.cross_entropy(F.linear(v,head).float(),u,reduction='none') for v,u in zip(z.split(384),target.split(384))])
            means=torch.zeros(mask.shape,device=DEVICE).masked_scatter(mask,loss).sum(1)/count
            for i,l in zip(batch,means.tolist()):
                r=rows[i]
                out[r['id']]['reps'][r['rep']]=[l,lens[i]-pre]
        assert all(len(x['reps'])==5 for x in out.values())
        return out
    def fit(p):
        # An extra 0% run uses a fresh initialization and shuffle for a negative control.
        init_seed,shuffle_seed=(721913,400722) if p==0 else (INIT,400712)
        torch.manual_seed(init_seed)
        rng=random.Random(shuffle_seed)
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
        train=[raw[i] for i in selection(p)]
        assert len(train)==200
        opt=torch.optim.AdamW(params.values(),lr=2e-4,weight_decay=.01)
        hist=[]
        for epoch in range(1,5):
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
            save(dest/f"p{p}_history.json",hist)
            log(p,epoch,round(ql,4),round(al,4))

            assert hist[-1]['ids']==list(order(p,shuffle_seed))[epoch-1]
            if epoch in (1,4):
                save_file({key:v.detach().cpu() for key,v in params.items()},str(dest/f'p{p}_e{epoch}.safetensors'),
                    metadata=dict(bank=tokens["bank_hash"],revision=tokens["revision"],dose=str(p),epoch=str(epoch),scaling="2"))
                result=evaluate(adapters)
                torch.cuda.empty_cache()
                save(dest/f'p{p}_e{epoch}.json',dict(model=k,dose=p,epoch=epoch,bank=tokens['bank_hash'],
                     init_seed=init_seed,shuffle_seed=shuffle_seed,order_hash=fingerprint(hist[-1]['ids']),revision=tokens['revision'],scores=result))
                log(k,p,epoch,'evaluated')
    for p in [50,20,5,75,10,30,0]:
        if (dest/f'p{p}_e4.json').exists():
            assert load(dest/f'p{p}_e4.json')['bank']==tokens['bank_hash']
            log('already done',p);continue
        fit(p)
        torch.cuda.empty_cache()
    save(dest/'done.json',dict(model=k,seconds=time.monotonic()-t0,peak=torch.cuda.max_memory_allocated(),gpu=torch.cuda.get_device_name(),torch=torch.__version__))
if __name__=='__main__':
    if len(sys.argv)>1:main(sys.argv[1])
    else:
        for k in models:subprocess.run([sys.executable,'-B','-X','utf8',__file__,k],check=True)
