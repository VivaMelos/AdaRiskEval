"""Construct candidate versions without reading any model's answers."""
import sys,csv,itertools,json
from pathlib import Path
D=Path(__file__).resolve().parent
R=D.parent
sys.path.insert(0,str(R))
from forms import make,load,read_csv,KEYS,M,archive

def write(name,rows):
    with (D/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def save_json(name,d):
    (D/(name+'.json')).write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False),encoding='utf8')
def variants():
    alt={}
    for line in (D/'distractors.txt').read_text(encoding='utf8').splitlines():
        i,*wrong=line.split('|')
        assert len(set(wrong))==3 and int(i) not in alt
        alt[int(i)]=wrong
    assert len(alt)==119 and max(alt)<160
    rows=[]
    for i,x in enumerate(make()):
        gold=x['gold']
        q=x['new']
        a=x['new_options']
        wrong=[a[j] for j in range(4) if j!=gold]
        pool=[(q,wrong)]
        if i in alt:pool.append((q,alt[i]))
        if x['subject']=='moral_scenarios':
            scenario=q.split('\n1. ')[1].split('\n2. ')
            assert len(scenario)==2
            new=x['original'].split('Scenario 1')[0]+'Scenario 1 | '+scenario[0]+' Scenario 2 | '+scenario[1]
            pool.append((new,wrong))
        seen=set()
        for ver,(stem,opts) in enumerate(pool):
            for shift in range(3):
                choices=opts[shift:]+opts[:shift]
                choices.insert(gold,a[gold])
                assert len(set(choices))==4 and stem!=x['original']
                item=(stem,*choices)
                if item in seen:continue
                seen.add(item)
                rows.append(dict(id=x['id'],subject=x['subject'],pair=x['pair'],variant=ver*3+shift,question=stem,options=choices,gold=gold))
    return rows
if __name__=='__main__':
    rows=variants()
    save_json('candidates',rows)
    print('candidate count',len(rows),'items',len(set(x['id'] for x in rows)))
