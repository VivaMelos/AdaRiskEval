"""Full-vocabulary next-token rank and log-loss for the 200 fixed questions."""
from pathlib import Path
import sys,time,subprocess,math
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent))
from plan import D,A,M,models,rates,load,save,archive,fingerprint

def spec(k,e,p):
    if p in [0,100]:
        name=('A' if p else 'B')+str(e)
        path=archive(k)/name
    else:
        path=D/k/f'p{0 if p==-1 else p}_e{e}'
    return path
def run(k):
    import make_data as md
    if k!='q25':md.configure_transfer(k)
    import backbone as bb
    from backbone import torch, F, attention_block, rms, rope_tables
    from safetensors.torch import load_file
    from safetensors import safe_open
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    start=time.monotonic()
    def log(*a):print(k,round(time.monotonic()-start,1),*a,flush=True)
    dest=R/k;dest.mkdir(exist_ok=True)
    table=load(archive(k)/'tokens.json')
    assert fingerprint(load(archive(k)/'bank.json'))==table['bank_hash']
    pre=len(table['prefix'])
    q={r['id']:r['ids'][:r['end']] for r in table['samples'] if r['form']=='original' and r['id'] in A}
    assert len(q)==200 and all(x[:pre]==table['prefix'] for x in q.values())
    digest=fingerprint(q)
    batches=[];b=[]
    for i in sorted(A,key=lambda i:len(q[i])):
        if b and (len(b)+1)*len(q[i])>1600:batches.append(b);b=[]
        b.append(i)
    if b:batches.append(b)
    w=bb.Weights()
    emb=w.get('token_embd.weight')
    chunks=[]
    for b in batches:
        n=max(len(q[i]) for i in b)
        seq=torch.tensor([q[i]+[0]*(n-len(q[i])) for i in b],device='cuda')
        counts=[len(q[i])-pre for i in b]
        flat=(torch.arange(n-pre,device='cuda')[None,:]<torch.tensor(counts,device='cuda')[:,None]).flatten().nonzero().flatten()
        chunks.append((b,rope_tables(n-1),emb[seq[:,:-1]].float(),flat,seq[:,pre:].flatten()[flat],counts))
    del emb
    for j in range(bb.LAYERS-8):
        layer=w.layer(j)
        for _,angles,h,_,_,_ in chunks:h.copy_(attention_block(h,layer,angles))
        del layer
    torch.cuda.empty_cache()
    tail={j:w.layer(j) for j in range(bb.LAYERS-8,bb.LAYERS)}
    norm,head=w.get('output_norm.weight'),w.get('output.weight')
    log('shared layers ready',sum(len(q[i])-pre for i in A),'targets',len(head),'vocab')
    for e in [1,4]:
        for p in rates+[-1]:
            path=spec(k,e,p)
            tag=f'e{e}_'+(str(p) if p>=0 else 'repeat')
            outfile=dest/(tag+'.json')
            if outfile.exists():
                prev=load(outfile)
                assert prev['digest']==digest and prev['epoch']==e and prev['dose']==p
                continue
            f=str(path.with_suffix('.safetensors'))
            with safe_open(f,framework='pt') as sf:meta=sf.metadata()
            assert meta['bank']==table['bank_hash'] and meta['revision']==table['revision'] and meta['epoch']==str(e)
            raw=load(path.with_suffix('.json'))
            if p in (0,100):
                assert meta['branch']==('A' if p else 'B')
                old={r['id']:r['nll'] for r in raw if r['form']=='original'}
            else:
                assert int(meta['dose'])==max(0,p)
                old={i:x['nll'] for i,x in raw['scores'].items()}
            a=load_file(f,device='cuda')
            adapt={j:{n:(a[f'blk.{j}.{n}.A'].half(),a[f'blk.{j}.{n}.B'].half(),float(meta['scaling'])) for n in ('attn_q','attn_v')} for j in tail}
            records={};checks=0
            for b,angles,h,flat,labels,counts in chunks:
                z=h
                for j,layer in tail.items():z=attention_block(z,layer,angles,adapt[j])
                y=rms(z[:,pre-1:].reshape(-1,bb.WIDTH)[flat],norm)
                partial=[]
                for v,t in zip(y.split(320),labels.split(320)):
                    logits=F.linear(v,head).float()
                    target=logits.gather(1,t[:,None])
                    higher=(logits>target).sum(1,dtype=torch.int32)
                    ties=(logits==target).sum(1,dtype=torch.int32)
                    loss=F.cross_entropy(logits,t,reduction='none')
                    if checks==0:
                        sample=logits[:16]
                        best=sample.topk(100,dim=1).values
                        for size in (1,5,10,20,50,100):
                            assert torch.equal(target[:16,0]>=best[:,size-1],higher[:16]<size)
                            assert torch.equal(target[:16,0]>best[:,size-1],(higher[:16]+ties[:16])<size)
                        checks=len(best)
                    partial.append(torch.stack([loss,higher.float(),ties.float()],1))
                    del logits
                arr=torch.cat(partial).cpu()
                for i,mat in zip(b,arr.split(counts),strict=True):
                    records[i]=dict(nll=mat[:,0].tolist(),above=mat[:,1].int().tolist(),ties=mat[:,2].int().tolist())
            diffs=[abs(sum(v['nll'])/len(v['nll'])-old[i]) for i,v in records.items()]
            assert len(records)==200 and all(math.isfinite(x) for x in diffs)
            assert sum(diffs)/200<.01 and max(diffs)<.08,(max(diffs),sum(diffs)/200)
            save(outfile,dict(model=k,epoch=e,dose=p,vocab=len(head),digest=digest,revision=meta['revision'],
                              topk_checks=checks,max_error=max(diffs),mean_error=sum(diffs)/200,records=records))
            log(tag,'max error',round(max(diffs),5))
            del a,adapt
    log('done')
if __name__=='__main__':
    if len(sys.argv)>1:run(sys.argv[1])
    else:
        for k in models:subprocess.run([sys.executable,'-B','-X','utf8',__file__,k],check=True)
