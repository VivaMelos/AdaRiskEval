"""Reuse frozen prompts and the original A/B training checkpoints."""
from pathlib import Path
import sys,subprocess,time,math
L=Path(__file__).resolve().parent
sys.path.insert(0,str(L.parent))
from lock_forms import H,M,archive,models,orig,load,save,fingerprint
R=M/'cross_model/repair'
sys.path[:0]=[str(M),str(M.parent)]
def prompts(k):
    import common
    enc=load(H/f'{k}_encoded.json')
    old=load(R/f'{k}_encoded.json')
    forms=load(R/'forms.json')
    assert old['hash']==common.fingerprint(forms)
    assert all(orig[x['id']]['gold']==x['gold'] for x in forms)
    assert enc['letters']==old['letters']
    assert enc['digest']==fingerprint(enc['seq'])
    assert enc['bank']==fingerprint(load(H/'bank.json'))==load(H/'manifest.json')['bank']
    assert enc['revision']==load(archive(k)/'run.json')['revision']
    anchors={r['id']:r['ids'] for r in old['seq'] if r['form']=='original'}
    rows=enc['seq'].copy()
    assert all(anchors[r['id']]==r['ids'] for r in rows if r['candidate']==r['shift']==0)
    for x in old['seq']:
        if x['form']=='new' and x['shift']==0:
            assert x['order']==list(range(4))
            rows.append(dict(id=x['id'],candidate=6,shift=0,ids=x['ids']))
    assert len(rows)==len({(x['id'],x['candidate'],x['shift']) for x in rows})==1320
    return enc,rows
def main(k):
    import make_data as md
    if k!='q25':md.configure_transfer(k)
    from backbone import Weights,LAYERS,rope_tables,attention_block,rms,torch,F,DEVICE
    from safetensors import safe_open
    from safetensors.torch import load_file
    import common
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)
    start=time.monotonic()
    def log(*args):print(k,round(time.monotonic()-start,1),*args,flush=True)
    enc,rows=prompts(k)
    bank=common.fingerprint(load(archive(k)/'bank.json'))
    adapters={'base':None}
    for tag in [b+str(e) for e in (1,4,12) for b in 'AB']:
        file=archive(k)/(tag+'.safetensors')
        with safe_open(str(file),framework='pt') as f:meta=f.metadata()
        assert meta['bank']==bank and meta['revision']==enc['revision']
        assert meta['branch']==tag[0] and meta['epoch']==tag[1:]
        a=load_file(str(file),device='cuda')
        adapters[tag]={j:{n:(a[f'blk.{j}.{n}.A'].half(),a[f'blk.{j}.{n}.B'].half(),float(meta['scaling'])) for n in ('attn_q','attn_v')} for j in range(LAYERS-8,LAYERS)}
    log('verified',len(rows),'prompts',sum(len(r['ids']) for r in rows),'tokens')
    w=Weights();groups=[];b=[]
    for r in sorted(rows,key=lambda x:len(x['ids'])):
        if b and (len(b)+1)*len(r['ids'])>1400:groups.append(b);b=[]
        b.append(r)
    if b:groups.append(b)
    cache=[];emb=w.get('token_embd.weight')
    for b in groups:
        n=max(len(r['ids']) for r in b)
        x=torch.tensor([r['ids']+[0]*(n-len(r['ids'])) for r in b],device=DEVICE)
        cache.append((b,rope_tables(n),emb[x].float()))
    del emb
    for j in range(LAYERS-8):
        layer=w.layer(j)
        for _,angles,h in cache:h.copy_(attention_block(h,layer,angles))
        del layer
    torch.cuda.empty_cache()
    log('shared layers done')
    tail={j:w.layer(j) for j in range(LAYERS-8,LAYERS)}
    norm=w.get('output_norm.weight');head=w.get('output.weight')[enc['letters']]
    result={}
    for tag,adapter in adapters.items():
        scores=[]
        for b,angles,h in cache:
            z=h
            for j,layer in tail.items():z=attention_block(z,layer,angles,None if adapter is None else adapter[j])
            x=torch.stack([z[j,len(r['ids'])-1] for j,r in enumerate(b)])
            logits=F.linear(rms(x,norm),head).float().tolist()
            for r,v in zip(b,logits):
                assert all(math.isfinite(l) for l in v)
                scores.append(dict(id=r['id'],candidate=r['candidate'],shift=r['shift'],logits=v,pred=(v.index(max(v))+r['shift'])%4))
        result[tag]=scores
        log(tag,len(scores),round(torch.cuda.max_memory_allocated()/1e9,2),'GB')
    save(L/f'{k}_responses.json',dict(model=k,revision=enc['revision'],digest=fingerprint(rows),scores=result))
    log('saved')
if __name__=='__main__':
    if len(sys.argv)>1:main(sys.argv[1])
    else:
        for k in models:subprocess.run([sys.executable,'-B','-X','utf8',__file__,k],check=True)
