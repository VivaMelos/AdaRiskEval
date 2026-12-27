"""Compare the streaming PyTorch model to independent llama.cpp token logits."""
from make_data import read,save
from backbone import *

def check():
    data=read("tokens.json")
    index=sorted(set(p["i"] for p in data["reference"]))
    ids=[data["samples"][i]["ids"] for i in index]
    n=max(map(len,ids))
    seq=torch.tensor([a+[0]*(n-len(a)) for a in ids],device=DEVICE)
    w=Weights()
    x=w.get("token_embd.weight")[seq].float()
    angles=rope_tables(n)
    for i in range(LAYERS):
        x=attention_block(x,w.layer(i),angles)
        if i%7==6:print(i+1,x.abs().max().item(),flush=True)
    z=torch.stack([x[index.index(r["i"]),r["pos"]] for r in data["reference"]])
    logits=F.linear(rms(z,w.get("output_norm.weight")),w.get("output.weight")).float().cpu()
    pairs=[(row[r["tokens"]],torch.tensor(r["logits"])) for row,r in zip(logits,data["reference"])]
    hits=sum(int(row.argmax())==r["best"] for row,r in zip(logits,data["reference"]))
    a,b=[torch.stack(t) for t in zip(*pairs)]
    err=((a-b)-(a-b).mean(1,keepdim=True)).square().mean().sqrt().item()
    corr=torch.corrcoef(torch.stack([(v-v.mean(1,keepdim=True)).flatten() for v in (a,b)]))[0,1].item()
    print(hits,len(pairs),err,corr,flush=True)
    assert corr>.97 and err<0.65 and hits>=18
    save("validation.json",dict(n=len(pairs),top1=hits,centered_rmse=err,centered_correlation=corr,
        revision=data["revision"],bank_hash=data["bank_hash"],torch=torch.__version__))
if __name__=="__main__":check()
