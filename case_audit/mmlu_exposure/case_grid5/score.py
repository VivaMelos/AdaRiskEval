"""Only reads the original checkpoints. Writes one atomic file per length bucket."""
from prepare import *
import time,os
def main(k):
    import make_data as md
    if k!='q25':md.configure_transfer(k)
    import backbone as bb
    from backbone import torch, F, attention_block, rms, rope_tables
    from safetensors.torch import load_file
    from safetensors import safe_open
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    start=time.monotonic()
    def log(*args):
        print(time.strftime('%H:%M:%S'),k,round(time.monotonic()-start,1),*args,flush=True)
    table=load(D/(k+'_tokens.json'))
    rows,pre=table['rows'],table['pre']
    path=archive(k)
    bank=load(path/'bank.json')
    assert fingerprint(rows)==table['digest'] and fingerprint(bank)==table['bank']
    assert len(rows)==400*100
    saved={}
    adapters={}
    for tag in tags:
        file=path/(tag+'.safetensors')
        with safe_open(str(file),framework='pt') as f:
            meta=f.metadata()
        assert meta['bank']==table['bank'] and meta['revision']==table['revision']
        assert meta['branch']==tag[0] and meta['epoch']==tag[1:]
        a=load_file(str(file),device='cuda')
        adapters[tag]={j:{n:(a[f'blk.{j}.{n}.A'].half(),a[f'blk.{j}.{n}.B'].half(),float(meta['scaling'])) for n in ('attn_q','attn_v')} for j in range(bb.LAYERS-8,bb.LAYERS)}
        saved[tag]={(r['id'],r['form']):r['nll'] for r in load(path/(tag+'.json'))}
    w=bb.Weights()
    log('verified six adapters, GPU',torch.cuda.get_device_name(),torch.cuda.mem_get_info())
    order=sorted(range(len(rows)),key=lambda i:rows[i]['n'])
    check=[i for i in order if rows[i]['form'] in ('original','lower')][::17]
    needed=[i for i in order if rows[i]['src']=='gpu']
    # Each complete outer block bounds the activation cache; evaluate the same hidden state with all six adapters.
    batches=[]
    b=[]
    for i in needed:
        if b and (len(b)+1)*len(rows[i]['ids'])>1920:
            batches.append(b)
            b=[]
        b.append(i)
    if b:batches.append(b)
    groups=[ [check[i:i+6] for i in range(0,len(check),6)] ]
    blocks=[]
    size=0
    for b in batches:
        n=len(b)*len(rows[b[-1]]['ids'])
        if size+n>94000:
            groups.append(blocks)
            blocks=[]
            size=0
        blocks.append(b)
        size+=n
    if blocks:groups.append(blocks)
    target=D/k
    target.mkdir(exist_ok=True)
    save(target/'plan.json',dict(chunks=len(groups)-1,stems=len(needed),sizes=[sum(len(b) for b in bs) for bs in groups[1:]],digest=table['digest']))
    log('plan',len(groups)-1,'chunks after smoke test, stems',len(needed),'tokens',sum(rows[i]['n'] for i in needed))
    def block(bs):
        emb=w.get('token_embd.weight')
        chunks=[]
        for b in bs:
            n=max(len(rows[i]['ids']) for i in b)
            seq=torch.tensor([rows[i]['ids']+[0]*(n-len(rows[i]['ids'])) for i in b],device='cuda')
            count=torch.tensor([rows[i]['n'] for i in b],device='cuda')
            mask=torch.arange(n-pre,device='cuda')[None,:]<count[:,None]
            flat=mask.flatten().nonzero().flatten()
            chunks.append((b,rope_tables(n-1),emb[seq[:,:-1]].float(),flat,seq[:,pre:].flatten()[flat],count))
        del emb
        for j in range(bb.LAYERS-8):
            layer=w.layer(j)
            for _,angles,h,_,_,_ in chunks:h.copy_(attention_block(h,layer,angles))
            del layer
        torch.cuda.empty_cache()
        log('shared layers complete',len(bs),'batches')
        tail={j:w.layer(j) for j in range(bb.LAYERS-8,bb.LAYERS)}
        norm,head=w.get('output_norm.weight'),w.get('output.weight')
        result={}
        for tag in tags:
            pending=[]
            for b,angles,h,flat,labels,count in chunks:
                z=h
                for j,layer in tail.items():z=attention_block(z,layer,angles,adapters[tag][j])
                y=rms(z[:,pre-1:].reshape(-1,bb.WIDTH)[flat],norm)
                loss=torch.cat([F.cross_entropy(F.linear(x,head).float(),a,reduction='none') for x,a in zip(y.split(512),labels.split(512))])
                full=torch.zeros(len(b)*(h.shape[1]+1-pre),device='cuda')
                full[flat]=loss
                pending.append(full.view(len(b),-1).sum(1)/count)
            result[tag]=torch.cat(pending).tolist()
            assert all(math.isfinite(v) and v>=0 for v in result[tag])
            log(tag,'scored',len(result[tag]),'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        return result
    for j,bs in enumerate(groups):
        out=target/f'chunk{j:02}.json'
        ids=[i for b in bs for i in b]
        if out.exists():
            r=load(out)
            assert r['ids']==ids and r['digest']==table['digest'] and set(r['scores'])==set(tags)
            if j==0:assert r['checks']['passed']
            log('resume',j)
            continue
        log('start chunk',j,'of',len(groups)-1,'size',len(ids))
        result=block(bs)
        torch.cuda.empty_cache()
        record=dict(ids=ids,digest=table['digest'],scores=result)
        if j==0:
            errors=[abs(y-saved[tag][bank[rows[i]['i']]['id'],rows[i]['form']]) for tag in tags for i,y in zip(ids,result[tag])]
            report=dict(n=len(errors),mean=sum(errors)/len(errors),maximum=max(errors))
            report['passed']=report['mean']<.01 and report['maximum']<.08
            log('smoke',report)
            assert report['passed'],report
            record['checks']=report
        save(out,record)
        log('saved chunk',j)
    assert sorted(i for f in target.glob('chunk*.json') if f.stem!='chunk00' for i in load(f)['ids'])==sorted(needed)
    save(target/'done.json',dict(stems=len(needed),evaluations=len(needed)*len(tags),seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),torch=torch.__version__,digest=table['digest']))
    log('done')
if __name__=='__main__':main(sys.argv[1])
