"""Build one answer-position-matched replacement per test question."""
import csv,json,random
from pathlib import Path
OUT=Path(__file__).resolve().parent
C=OUT.parent
M=C.parent
KEYS=['q25','q2','intern']
def archive(key):return M if key=='q25' else C/key
def load(p):return json.loads(p.read_bytes())
def write_csv(name,rows):
    with (OUT/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
def read_csv(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def make():
    all_rows=load(M/'bank.json')
    bank={x['id']:x for x in all_rows if x['split']=='test'}
    prior={x['id']:x for x in load(M/'repair/forms.json')}
    pool=sorted(bank.keys()-prior.keys())
    new={}
    for file,sub in zip(['physics','logic','geo','stats','ethics'],['conceptual_physics','formal_logic','high_school_geography','high_school_statistics','moral_scenarios']):
        for line in (OUT/(file+'.txt')).read_text(encoding='utf8').splitlines():
            number,q,*answers=line.split('|')
            i=int(number)
            k=pool[i]
            x=bank[k]
            assert x['subject']==sub and k not in new
            if file=='ethics':
                assert q==''.join(s[0] for s in x['options'][x['gold']].split(', '))
                q='Under ordinary US moral standards in 2020, in which of these situations does the narrator clearly act wrongly?\n1. {}\n2. {}'.format(*answers)
                opts=x['options']
            else:
                right=answers.pop(0)
                random.Random(23711+i).shuffle(answers)
                answers.insert(x['gold'],right)
                opts=answers
            new[k]=dict(new=q,new_options=opts,gold=x['gold'],suspect='')
    assert len(new)==136 and len(prior)==64
    out=[]
    for k,x in sorted(bank.items()):
        y=(new if k in new else prior)[k]
        assert len(set(y['new_options']))==4 and x['gold']==y['gold']
        out.append(dict(id=k,subject=x['subject'],pair=x['pair'],original=x['original'],options=x['options'],
                 new=y['new'],new_options=y['new_options'],gold=y['gold'],origin='prior' if k in prior else 'added',suspect=y['suspect']))
    assert len(set(r['new'].strip().lower() for r in out))==200
    assert not {r['new'].strip().lower() for r in out}&{x['original'].strip().lower() for x in all_rows}
    return out
if __name__=='__main__':
    rows=make()
    (OUT/'forms.json').write_text(json.dumps(rows,indent=1,ensure_ascii=False),encoding='utf8')
    write_csv('forms',[dict(r,gold='ABCD'[r['gold']],options=json.dumps(r['options'],ensure_ascii=False),new_options=json.dumps(r['new_options'],ensure_ascii=False)) for r in rows])
    print(len(rows),'forms')
