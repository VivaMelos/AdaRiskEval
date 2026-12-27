"""One offline LoRA trajectory on synthetic records. Base weights are never written."""
import os, sys, random, time, json
from design import ROOT, SEED, STEPS, ABC, bank, gold, prompt, variants, digest, save
os.environ.update(SML_MODEL="1.5b", SML_OFFLINE="1", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")
sys.path.insert(0,str(ROOT.parents[1]))
import benchmark as bm
import torch
from torch import nn
from torch.nn import functional as F

RANK, BATCH, LR = 16, 8, 0.001
torch.manual_seed(SEED)


class Adapter(nn.Module):
    def __init__(self,linear):
        super().__init__()
        self.base=linear
        self.a=nn.Parameter(torch.empty(RANK,linear.in_features,device="cuda"))
        self.b=nn.Parameter(torch.zeros(linear.out_features,RANK,device="cuda"))
        nn.init.kaiming_uniform_(self.a,a=5**.5)

    def forward(self,x):
        return self.base(x)+2*F.linear(F.linear(x,self.a.to(x.dtype)),self.b.to(x.dtype))


def fit(folder, rows, seed, steps, render, format_prompt, answer, reverse, *, compact=False):
    start=time.monotonic()
    torch.manual_seed(seed)
    assert json.loads((folder/"bank.json").read_bytes())==rows
    out=folder/"reverse" if reverse else folder
    if reverse:
        out.mkdir(exist_ok=True)
        for x in rows:
            x["member"]=1-x["member"]
        save(out/"bank.json",rows)
    tokenizer,model=bm.load_bundle()
    model.requires_grad_(False)
    for layer in model.model.layers[-12:]:
        for module,name in [(layer.self_attn,"q_proj"),(layer.self_attn,"v_proj"),
                            (layer.self_attn,"o_proj"),(layer.mlp,"down_proj")]:
            setattr(module,name,Adapter(getattr(module,name)))
    trainable=[p for p in model.parameters() if p.requires_grad]
    optim=torch.optim.AdamW(trainable,lr=LR,weight_decay=0.01)
    tok=lambda s:tokenizer.encode(s,add_special_tokens=False)
    prefix=tok("Question:")
    labels=[tok(" "+c) for c in ABC]
    assert all(len(a)==1 for a in labels)
    letter=torch.tensor([a[0] for a in labels],device="cuda")
    k=len(prefix)
    samples=[]
    train=[]
    for x in rows:
        for name,text in render(x).items():
            stem=tok("Question: "+text)
            p=format_prompt(x,name,text)
            ids=tok(p)
            assert stem[:k]==prefix and ids[:len(stem)]==stem
            samples.append((x["id"],name,ids,len(stem),len((" "+text).encode())))
            if x["member"] and name=="original":
                seq=tok(p+" "+answer(x,name))
                assert seq==ids+labels[ABC.index(answer(x,name))]
                train.append((x["id"],seq))
    assert len(train)*2==len(rows)
    meta=dict(seed=seed,bank=digest(rows),revision=bm.REVISION,model=bm.MODEL.name,rank=RANK,
              lr=LR,batch=BATCH,params=sum(p.numel() for p in trainable),torch=str(torch.__version__),
              gpu=torch.cuda.get_device_name(),transformers=bm.transformers.__version__,train_ids=[i for i,_ in train])
    print("Ready",meta["params"],"parameters",len(samples),"probes per checkpoint",flush=True)

    def pad(seqs):
        width=max(map(len,seqs))
        return torch.tensor([s+[tokenizer.pad_token_id]*(width-len(s)) for s in seqs],device="cuda")

    @torch.inference_mode()
    def evaluate(epoch):
        model.eval()
        scores={x["id"]:{} for x in rows}
        choices=model.lm_head.weight.index_select(0,letter)
        for start_i in range(0,len(samples),16):
            batch=samples[start_i:start_i+16]
            ids=pad([b[2] for b in batch])
            ends=torch.tensor([len(b[2])-1 for b in batch],device="cuda")
            last=max(b[3] for b in batch)
            # Right padding cannot affect earlier positions in causal attention.
            hidden=model.model(input_ids=ids,use_cache=False).last_hidden_state
            pred=F.linear(hidden[torch.arange(len(batch),device="cuda"),ends],choices).float().cpu().tolist()
            sizes=[b[3] if not compact or b[1] in ("original","lower") else k for b in batch]
            valid=torch.arange(k,last,device="cuda")[None,:]<torch.tensor(sizes,device="cuda")[:,None]
            logits=model.lm_head(hidden[:,k-1:last-1][valid])
            losses=F.cross_entropy(logits.float(),ids[:,k:last][valid],reduction="none")
            nll=torch.zeros_like(valid,dtype=torch.float).masked_scatter_(valid,losses).sum(1).cpu().tolist()
            del logits
            for (ident,name,_,end,nbytes),z,vals in zip(batch,nll,pred,strict=True):
                scores[ident][name]=(dict(logits=vals) if compact and name not in ("original","lower")
                                     else dict(n=end-k,nll=z,bytes=nbytes,logits=vals))
        print("evaluated",epoch,"elapsed",round(time.monotonic()-start,1),"s","peak",
              bm.mib(torch.cuda.max_memory_allocated()),"MiB",flush=True)
        save(out/f"epoch_{epoch}.json",dict(meta=meta,epoch=epoch,scores=scores))

    history=[]
    evaluate(0)
    for epoch in range(1,max(steps)+1):
        model.train()
        order=random.Random(seed+epoch).sample(train,len(train))
        losses=[]
        for i in range(0,len(order),BATCH):
            seqs=[s for _,s in order[i:i+BATCH]]
            ids=pad(seqs)
            mask=torch.arange(k,ids.shape[1],device="cuda")[None,:]<torch.tensor(list(map(len,seqs)),device="cuda")[:,None]
            optim.zero_grad(set_to_none=True)
            hidden=model.model(input_ids=ids[:,:-1],use_cache=False).last_hidden_state
            logits=model.lm_head(hidden[:,k-1:][mask])
            loss=F.cross_entropy(logits.float(),ids[:,k:][mask])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable,1.0,error_if_nonfinite=True)
            optim.step()
            losses.append(loss.item())
            del logits,hidden,loss
        history.append(dict(epoch=epoch,loss=sum(losses)/len(losses),order=[a for a,_ in order]))
        print("trained",epoch,round(history[-1]["loss"],5),flush=True)
        save(out/"training.json",history)
        if epoch in steps:
            evaluate(epoch)


if __name__=="__main__":
    fit(ROOT,bank(),SEED,STEPS,variants,prompt,gold,"--reverse" in sys.argv)
