"""Construct case perturbations without changing the original tokenizer boundaries."""
from pathlib import Path
import sys,functools,itertools,random
Z=Path(__file__).resolve().parent
sys.path.insert(0,str(Z.parent))
from encode import HERE,questions,M,archive,load,save,keys,MODELS,FOLDERS,engines,fingerprint

def build(k):
    base=load(HERE/(k+'_tokens.json'))
    ref={(x['kind'],x['id']):x for x in base['rows'] if x['rep']==0}
    folder=MODELS/FOLDERS[k];spec=load(folder/'Q4_K_M.json')
    assert spec['revision']==base['revision']
    lib,_=engines()
    llm=lib.Llama(model_path=str(folder/sorted(spec['files'])[0]),vocab_only=True,n_ctx=1024,verbose=False)
    prefix=load(archive(k)/'tokens.json')['prefix']
    def tokenize(s):
        ids=llm.tokenize(b'Question:'+s,add_bos=True,special=False)
        assert ids[:len(prefix)]==prefix
        return ids[len(prefix):]
    @functools.lru_cache(None)
    def piece(i):
        return llm.detokenize([i])
    def spans(ids):
        j=0;d={}
        for i in ids:
            end=j+len(piece(i));assert end>j
            d[j,end]=i;j=end
        return d
    rows=[];fractions=[]
    for x in questions():
        idx=x['kind'],x['id']
        s=b' '+x['original'].encode()
        raw=tokenize(s)
        assert prefix+raw==ref[idx]['ids']
        orig=spans(raw)
        assert b''.join(piece(i) for i in raw)==s,(s,b''.join(piece(i) for i in raw))
        loc=[j for j,b in enumerate(s) if 65<=b<=90 or 97<=b<=122]
        candidates={span:set() for span in orig}
        def collect(t):
            assert t.lower()==s.lower()
            for span,i in spans(tokenize(t)).items():
                if span in orig and i!=orig[span] and piece(i)==t[slice(*span)]:
                    candidates[span].add(i)
        for t in [s.upper(),s.lower(),s.swapcase(),s.title()]:collect(t)
        for j in range(6):
            gen=random.Random('pool/'+x['id']+str(j))
            t=bytearray(s)
            for p in gen.sample(loc,(len(loc)+1)//2):t[p]^=32
            collect(bytes(t))
        def genone(rep):
            gen=random.Random('bound/'+x['id']+'/'+str(rep))
            options=[span for span,v in candidates.items() if v]
            gen.shuffle(options)
            selected={}
            target=(len(loc)+1)//2
            def cost(span,i):return sum(a!=b for a,b in zip(piece(i),piece(orig[span])))
            count=0
            for span in options:
                pool=sorted(candidates[span]);gen.shuffle(pool)
                i=min(pool,key=lambda i:abs(target-count-cost(span,i)))
                if abs(target-count-cost(span,i))<abs(target-count):
                    selected[span]=i;count+=cost(span,i)
            while selected:
                out=[selected.get(a,i) for a,i in orig.items()]
                t=b''.join(piece(i) for i in out)
                check=tokenize(t)
                if check==out:
                    assert spans(check).keys()==orig.keys() and s.lower()==t.lower()
                    return check
                d=spans(check)
                bad=[a for a in selected if d.get(a)!=selected[a]]
                for a in bad or [next(iter(selected))]:selected.pop(a)
            return raw
        for rep in range(4):
            ids=genone(rep) if rep else raw
            t=b''.join(piece(i) for i in ids)
            changes=sum(a!=b for a,b in zip(t,s))
            if rep:fractions.append(changes/len(loc))
            assert len(ids)==len(raw) and t.lower()==s.lower() and tokenize(t)==ids
            rows.append(dict(id=x['id'],kind=x['kind'],rep=rep,ids=prefix+ids,n=len(ids),text=t[1:].decode(),
                 changes=changes,letters=len(loc),widths=[len(piece(i)) for i in ids]))
    llm.close()
    assert len(rows)==2368
    print(k,len(rows),'avg',sum(fractions)/len(fractions),'unchanged',fractions.count(0),flush=True)
    save(Z/(k+'_masks.json'),dict(bank=base['bank'],revision=base['revision'],rows=rows,pre=len(prefix),digest=fingerprint(rows)))
if __name__=='__main__':
    for k in sys.argv[1:] or keys:build(k)
