"""Shared deterministic masks and tokenizer checks. No network or model training."""
from pathlib import Path
import sys, json, random, hashlib, math
D=Path(__file__).resolve().parent
M=D.parent
sys.path[:0]=[str(M.parent),str(M.parent/'lora')]
from run import engines, FOLDERS, MODELS
from make_data import fingerprint
keys=('q25','q2','intern')
rates=(10,25,50,75)
tags=[b+str(e) for e in (12,1,4) for b in 'AB']
def archive(k):return M if k=='q25' else M/'cross_model'/k
def load(p):return json.loads(p.read_bytes())
def save(p,obj):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding='utf8')
    t.replace(p)
def forms(x):
    s=x['original']
    yield 'original',0,s
    yield 'lower',0,s.lower()
    yield 'upper',0,s.upper()
    yield 'swap',0,s.swapcase()
    for r in range(1,6):
        rng=random.Random('case-v1/400712/'+x['id']+'/'+str(r))
        loc=[i for i,c in enumerate(s) if c.isascii() and c.isalpha()]
        rng.shuffle(loc)
        for rate in rates:
            n=(len(loc)*rate+50)//100
            out=list(s)
            for j in loc[:n]:out[j]=s[j].swapcase()
            yield 'r'+str(rate),r,''.join(out)
def encode(k):
    bank=load(M/'bank.json')
    path=archive(k)
    old=load(path/'tokens.json')
    ref=load(path/'bank.json')
    assert len(bank)==len(ref)==400 and fingerprint(ref)==old['bank_hash']
    assert all(all(x[t]==y[t] for t in x if t not in ('tokens','length')) for x,y in zip(bank,ref))
    folder=MODELS/FOLDERS[k]
    spec=load(folder/'Q4_K_M.json')
    assert spec['revision']==old['revision']
    for name,info in spec['files'].items():assert (folder/name).stat().st_size==info['size']
    lib,_=engines()
    llm=lib.Llama(model_path=str(folder/sorted(spec['files'])[0]),vocab_only=True,n_ctx=1024,verbose=False)
    check={(r['id'],r['form']):r['ids'][:r['end']] for r in old['samples']}
    pre=old['prefix']
    rows=[]
    for i,x in enumerate(bank):
        for f,r,s in forms(x):
            ids=llm.tokenize(('Question: '+s).encode(),add_bos=True,special=False)
            assert ids[:len(pre)]==pre and len(ids)>len(pre)
            if f in ('original','lower'):assert check[x['id'],f]==ids
            rows.append(dict(i=i,form=f,rep=r,ids=ids,n=len(ids)-len(pre),changed=sum(a!=b for a,b in zip(s,x['original']))))
    llm.close()
    token_hash=fingerprint(rows)
    save(D/(k+'_tokens.json'),dict(rows=rows,pre=len(pre),revision=old['revision'],bank=old['bank_hash'],digest=token_hash))
    print(k,'token check 800/800',len(rows),'tokens',sum(r['n'] for r in rows),'max',max(r['n'] for r in rows),flush=True)
if __name__=='__main__':
    for k in sys.argv[1:] or keys:encode(k)
