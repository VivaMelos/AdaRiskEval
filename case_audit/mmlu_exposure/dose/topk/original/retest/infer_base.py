"""Replay original items and all cyclic orders of 40 paired replacements on unadapted weights."""
from build import *
import subprocess,time
sys.path.insert(0,str(M.parent))
import make_data as md
def sequences(k):
    from run import engines
    lib,_=engines()
    rows=load(Z/'forms.json')
    assert rows==create()
    ref=load(archive(k)/'tokens.json')
    spec=load(md.DIR/'Q4_K_M.json')
    assert ref['revision']==spec['revision']==load(archive(k)/'run.json')['revision']
    original={r['id']:r['ids'] for r in ref['samples'] if r['form']=='original'}
    llm=lib.Llama(model_path=str(md.DIR/sorted(spec['files'])[0]),vocab_only=True,n_ctx=512,verbose=False)
    seq=[]
    selected={x['id']:x for x in rows}
    for i,x in sorted(orig.items()):
        for form in (('original','new') if i in selected else ('original',)):
            text,options=(x['original'],x['options']) if form=='original' else (selected[i]['new'],selected[i]['new_options'])
            q=llm.tokenize(('Question: '+text).encode(),add_bos=True,special=False)
            for shift in range(4 if i in selected else 1):
                order=[(j+shift)%4 for j in range(4)]
                block='\n'+'\n'.join(c+'. '+options[j] for c,j in zip('ABCD',order))+'\nAnswer:'
                ids=q+llm.tokenize(block.encode(),add_bos=False,special=False)
                if form=='original' and not shift:assert ids==original[i]
                assert len(ids)<512
                seq.append(dict(id=i,form=form,shift=shift,order=order,ids=ids))
    llm.close()
    assert len(seq)==480
    save(Z/(k+'_encoded.json'),dict(seq=seq,hash=fingerprint(rows),letters=ref['letters'],digest=fingerprint(seq),revision=spec['revision']))
    print(k,len(seq),'inputs',sum(len(x['ids']) for x in seq),'tokens',flush=True)
def evaluate(k):
    from backbone import Weights,LAYERS,rope_tables,attention_block,rms,torch,F,DEVICE
    torch.set_grad_enabled(False);torch.set_num_threads(4)
    start=time.monotonic()
    enc=load(Z/(k+'_encoded.json'))
    rows=enc['seq']
    assert enc['hash']==fingerprint(create()) and enc['digest']==fingerprint(rows)
    assert enc['revision']==load(archive(k)/'run.json')['revision']
    w=Weights()
    batches=[];b=[]
    for x in sorted(rows,key=lambda r:len(r['ids'])):
        if b and (len(b)+1)*len(x['ids'])>1400:batches.append(b);b=[]
        b.append(x)
    if b:batches.append(b)
    emb=w.get("token_embd.weight");chunks=[]
    for batch in batches:
        n=max(len(r['ids']) for r in batch)
        seq=torch.tensor([r['ids']+[0]*(n-len(r['ids'])) for r in batch],device=DEVICE)
        chunks.append((batch,rope_tables(n),emb[seq].float()))
    del emb
    for j in range(LAYERS):
        layer=w.layer(j)
        for _,angles,x in chunks:x.copy_(attention_block(x,layer,angles))
        del layer
    norm=w.get('output_norm.weight');head=w.get('output.weight')[enc['letters']]
    ref={r['id']:r for r in load(archive(k)/'base.json') if r['form']=='original'}
    scores=[];conflicts=[];diff=[]
    for batch,angles,h in chunks:
        last=torch.stack([h[j,len(x['ids'])-1] for j,x in enumerate(batch)])
        values=F.linear(rms(last,norm),head).float().tolist()
        for x,v in zip(batch,values):
            i=x['id'];p=x['order'][v.index(max(v))]
            if x['form']=='original' and not x['shift']:
                diff.append(max(abs(a-b) for a,b in zip(v,ref[i]['logits'])))
                if p!=ref[i]['pred']:conflicts.append(i)
            scores.append(dict(id=i,form=x['form'],shift=x['shift'],pred=p,logits=v))
    assert len(diff)==200 and len(scores)==480
    checks=dict(n=len(diff),conflicts=conflicts,max_logit_diff=max(diff),seconds=time.monotonic()-start)
    save(Z/(k+'_output.json'),dict(scores=scores,checks=checks,hash=enc['hash'],digest=enc['digest'],revision=enc['revision']))
    print(k,checks,flush=True)
if __name__=='__main__':
    stage=sys.argv[1]
    if len(sys.argv)>2:
        k=sys.argv[2]
        if k!='q25':md.configure_transfer(k)
        {'encode':sequences,'score':evaluate}[stage](k)
    else:
        for k in models:subprocess.run([sys.executable,'-B','-X','utf8',__file__,stage,k],check=True)
