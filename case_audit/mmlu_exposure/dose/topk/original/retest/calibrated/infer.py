"""GPU stages use only original downloaded checkpoints; the final stage requires a locked form."""
from generate import *
import time,subprocess
sys.path.insert(0,str(M.parent))
import make_data as md
def encode(k):
    from run import engines
    lib,_=engines()
    bank=load(H/'bank.json')
    assert make()==bank
    spec=load(md.DIR/'Q4_K_M.json')
    parent=load(Z/(k+'_encoded.json'))
    assert spec['revision']==parent['revision']==load(archive(k)/'run.json')['revision']
    llm=lib.Llama(model_path=str(md.DIR/sorted(spec['files'])[0]),vocab_only=True,n_ctx=512,verbose=False)
    seq=[dict(id=r['id'],candidate=0,shift=r['shift'],ids=r['ids']) for r in parent['seq'] if r['form']=='original']
    for x in bank:
        q=llm.tokenize(('Question: '+x['stem']).encode(),add_bos=True,special=False)
        for shift in range(4):
            block='\n'+'\n'.join(c+'. '+x['options'][(j+shift)%4] for j,c in enumerate('ABCD'))+'\nAnswer:'
            ids=q+llm.tokenize(block.encode(),add_bos=False,special=False)
            assert len(ids)<512
            seq.append(dict(id=x['id'],candidate=x['candidate'],shift=shift,ids=ids))
    llm.close()
    assert len(seq)==1120
    save(H/(k+'_encoded.json'),dict(seq=seq,digest=fingerprint(seq),revision=parent['revision'],bank=fingerprint(bank),letters=parent['letters']))
    print('Encoded',k,len(seq),sum(len(r['ids']) for r in seq),flush=True)
def run(k,mode):
    from backbone import Weights,LAYERS,rope_tables,attention_block,rms,torch,F,DEVICE
    torch.set_grad_enabled(False);torch.set_num_threads(4)
    start=time.monotonic()
    enc=load(H/(k+'_encoded.json'))
    assert enc['digest']==fingerprint(enc['seq']) and enc['bank']==fingerprint(make())
    assert enc['revision']==load(archive(k)/'run.json')['revision']
    ids={x['id'] for x in load(H/'bank.json')}
    lock=None
    if mode=='judge':
        seq=[x for x in enc['seq'] if x['id'] in ids]
        assert len(seq)==960
    else:
        assert mode=='final'
        manifest=load(H/'manifest.json')
        locks=load(H/(k+'_lock.json'))
        lock=fingerprint(locks)
        assert lock==manifest['locks'][k] and enc['bank']==manifest['bank']
        used={x['id']:x['candidate'] for x in locks}
        seq=[x for x in enc['seq'] if x['candidate']==0 or x['candidate']==used[x['id']]]
        assert len(seq)==480
    out=H/(k+'_'+mode+'.json')
    w=Weights();groups=[];b=[]
    for r in sorted(seq,key=lambda x:len(x['ids'])):
        if b and (len(b)+1)*len(r['ids'])>1600:groups.append(b);b=[]
        b.append(r)
    if b:groups.append(b)
    cache=[];emb=w.get('token_embd.weight')
    for b in groups:
        n=max(len(r['ids']) for r in b)
        x=torch.tensor([r['ids']+[0]*(n-len(r['ids'])) for r in b],device=DEVICE)
        cache.append((b,rope_tables(n),emb[x].float()))
    del emb
    for j in range(LAYERS):
        layer=w.layer(j)
        for _,angles,h in cache:h.copy_(attention_block(h,layer,angles))
        del layer
    norm=w.get('output_norm.weight');head=w.get('output.weight')[enc['letters']]
    scores=[]
    for b,_,h in cache:
        x=torch.stack([h[j,len(r['ids'])-1] for j,r in enumerate(b)])
        logits=F.linear(rms(x,norm),head).float().tolist()
        for r,v in zip(b,logits):
            assert all(math.isfinite(l) for l in v)
            scores.append(dict(id=r['id'],candidate=r['candidate'],shift=r['shift'],logits=v,pred=(v.index(max(v))+r['shift'])%4))
    save(out,dict(model=k,bank=enc['bank'],digest=enc['digest'],revision=enc['revision'],lock=lock,scores=scores))
    print(mode,k,'saved',len(scores),round(time.monotonic()-start,1),'s',flush=True)
if __name__=='__main__':
    stage=sys.argv[1]
    if len(sys.argv)>2:
        k=sys.argv[2]
        if k!='q25':md.configure_transfer(k)
        if stage=='encode':encode(k)
        else:run(k,stage)
    else:
        for k in models:subprocess.run([sys.executable,'-B','-X','utf8',__file__,stage,k],check=True)
