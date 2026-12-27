"""Use identical question prefixes and random masks to the case_grid5 archive."""
from pathlib import Path
import sys,csv
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'case_grid5'))
from prepare import *

def subjects():
    return ['conceptual_physics','formal_logic','high_school_geography','high_school_statistics']
def questions():
    bank=load(M/'bank.json')
    pairs={r['id']:r for r in csv.DictReader((M/'cross_model/repair/forms.csv').open(encoding='utf-8-sig',newline=''))}
    assert len(pairs)==200
    for i,x in enumerate(bank):
        if x['split']!='test':continue
        r=pairs[x['id']]
        assert r['original']==x['original'] and r['subject']==x['subject'] and r['new']!=x['original']
        for kind,text in [('public',r['original']),('matched',r['new'])]:
            yield dict(kind=kind,i=i,subject=x['subject'],id=x['id'],original=text,pair=x['pair'])
    for x in load(M.parent/'calibration/generated.json'):
        if x['source']=='MMLU':
            yield dict(kind='pure',i=-1,subject=subjects()[x['template']%4],id=x['id'],original=x['text'],template=x['template'])
def tokenize(k):
    path=archive(k)
    bank=load(path/'bank.json')
    old=load(path/'tokens.json')
    prefix=old['prefix']
    check={r['id']:r['ids'][:r['end']] for r in old['samples'] if r['form']=='original'}
    folder=MODELS/FOLDERS[k]
    spec=load(folder/'Q4_K_M.json')
    assert spec['revision']==old['revision'] and fingerprint(bank)==old['bank_hash']
    lib,_=engines()
    llm=lib.Llama(model_path=str(folder/sorted(spec['files'])[0]),vocab_only=True,n_ctx=1024,verbose=False)
    rows=[]
    q=list(questions())
    assert len(q)==592 and len({x['original'] for x in q})==592
    for x in q:
        for f,r,s in forms(x):
            if f not in ('original','r50'):continue
            ids=llm.tokenize(('Question: '+s).encode(),add_bos=True,special=False)
            assert ids[:len(prefix)]==prefix and len(ids)>len(prefix)
            if x['kind']=='public' and not r:assert ids==check[x['id']]
            rows.append(dict(kind=x['kind'],i=x['i'],id=x['id'],form=f,rep=r,ids=ids,n=len(ids)-len(prefix)))
    llm.close()
    assert len(rows)==3552
    save(HERE/(k+'_tokens.json'),dict(rows=rows,pre=len(prefix),revision=old['revision'],bank=old['bank_hash'],digest=fingerprint(rows)))
    print(k,len(rows),sum(r['n'] for r in rows),flush=True)
if __name__=='__main__':
    for k in keys:tokenize(k)
