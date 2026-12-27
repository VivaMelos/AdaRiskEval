"""Per-token forward scores on original weights and existing adapters."""
from make_masks import *
import subprocess,time,math
tags=[b+str(e) for e in (1,4,12) for b in 'AB']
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
    table=load(Z/(k+'_masks.json'))
    rows,pre=table['rows'],table['pre']
    path=archive(k)
    bank=load(path/'bank.json')
    assert fingerprint(rows)==table['digest'] and fingerprint(bank)==table['bank']
    assert len(rows)==2368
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
    def block(bs,tags):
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
                for j,layer in tail.items():z=attention_block(z,layer,angles,None if tag=='base' else adapters[tag][j])
                y=rms(z[:,pre-1:].reshape(-1,bb.WIDTH)[flat],norm)
                loss=torch.cat([F.cross_entropy(F.linear(x,head).float(),a,reduction='none') for x,a in zip(y.split(512),labels.split(512))])
                full=torch.zeros(len(b)*(h.shape[1]+1-pre),device='cuda')
                full[flat]=loss
                pending.extend(full.view(len(b),-1).unbind())
            result[tag]=[t[:rows[i]['n']].tolist() for i,t in zip(itertools.chain.from_iterable(bs),pending,strict=True)]
            assert all(math.isfinite(v) and v>=0 for v in itertools.chain.from_iterable(result[tag]))
            log(tag,'scored',len(result[tag]),'peak GB',round(torch.cuda.max_memory_allocated()/1e9,2))
        return result

    saved['base']={(r['id'],r['form']):r['nll'] for r in load(path/'base.json')}
    dest=Z/k
    dest.mkdir(exist_ok=True)
    for task in ('public','controls'):
        active=['base']+tags if task=='public' else ['base']
        needed=sorted([i for i,x in enumerate(rows) if (x['kind']=='public')==(task=='public')],key=lambda i:rows[i]['n'])
        pathout=dest/(task+'.json')
        if pathout.exists():
            data=load(pathout)
            assert data['digest']==table['digest'] and data['indices']==needed and list(data['loss'])==active
            log('resume',task)
            continue
        bs=[];b=[]
        for i in needed:
            if b and (len(b)+1)*len(rows[i]['ids'])>1700:
                bs.append(b);b=[]
            b.append(i)
        if b:bs.append(b)
        log(task,len(needed),'inputs',sum(rows[i]['n'] for i in needed),'tokens')
        loss=block(bs,active)
        torch.cuda.empty_cache()
        errors={}
        for tag in active:
            assert all(len(y)==rows[i]['n'] for i,y in zip(needed,loss[tag],strict=True))
            if task=='public':
                diffs=[abs(sum(y)/len(y)-saved[tag][rows[i]['id'],'original']) for i,y in zip(needed,loss[tag]) if rows[i]['rep']==0]
                errors[tag]=[sum(diffs)/len(diffs),max(diffs)]
                assert len(diffs)==200 and errors[tag][0]<.01 and max(diffs)<.08,errors
        save(pathout,dict(indices=needed,loss=loss,digest=table['digest'],errors=errors))
        log(task,'saved',errors)
if __name__=='__main__':
    if len(sys.argv)>1:main(sys.argv[1])
    else:
        for k in keys:subprocess.run([sys.executable,'-B','-X','utf8',__file__,k],check=True)
