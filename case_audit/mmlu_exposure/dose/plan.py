from pathlib import Path
import sys,json,random,math,hashlib,csv
D=Path(__file__).resolve().parent
M=D.parent
sys.path.insert(0,str(M.parent/'lora'))
from make_data import fingerprint
models=['q25','q2','intern']
rates=[0,5,10,20,30,50,75,100]
def archive(k):return M if k=='q25' else M/'cross_model'/k
def load(p):return json.loads(p.read_bytes())
def save(p,d):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(d,ensure_ascii=False,allow_nan=False),encoding='utf8');t.replace(p)
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(p,rows):
    with p.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
bank=load(M/'bank.json')
items={r['id']:r for r in bank}
def pairs(b):return [x['id'] for x in sorted(bank,key=lambda r:r['pair']) if x['member_'+b]]
A=pairs('A');B=pairs('B')
assert len(A)==len(B)==200 and len(set(A+B))==400
subjects=sorted(set(x['subject'] for x in bank))
assert len(subjects)==5
ranks={}
for s in subjects:
    ids=[j for j,i in enumerate(A) if items[i]['subject']==s]
    assert len(ids)==40
    random.Random('dose-v1/81427/'+s).shuffle(ids)
    ranks.update({j:t for t,j in enumerate(ids)})
for j,(a,b) in enumerate(zip(A,B)):
    x,y=items[a],items[b]
    assert x['pair']==j==y['pair'] and (x['subject'],x['gold'])==(y['subject'],y['gold'])
def selection(p):
    ids=[a if ranks[j]<p*40//100 else B[j] for j,a in enumerate(A)]
    assert len(set(ids)&set(A))==p*2
    return ids
def order(p,seed=400712):
    ids=selection(p);rng=random.Random(seed)
    for e in range(1,5):
        rng.shuffle(ids)
        yield list(ids)
if __name__=='__main__':
    for k in models:
        ref=archive(k)
        for b,p in [('A',100),('B',0)]:
            saved=load(ref/(b+'_history.json'))
            assert all(x==y['ids'] for x,y in zip(order(p),saved))
        assert {r['id']:r['pair'] for r in load(ref/'bank.json')}=={i:x['pair'] for i,x in items.items()}
    dump(D/'assignment.csv',[dict(pair=j,subject=items[i]['subject'],test=i,filler=B[j],rank=ranks[j],
         **{'p'+str(p):int(i in selection(p)) for p in rates}) for j,i in enumerate(A)])
    print('verified original training order on all models')
