"""Select a replacement version without access to any adapter, exposure label or flag."""
from variants import *
from collections import defaultdict
import math
MODES=['prior','format','order','loo','shared']
def confidence(z,g):
    p=[math.exp(v-max(z)) for v in z]
    return int(z.index(max(z))==g),p[g]/sum(p)
def measure(key,tag='base'):
    gold={r['id']:r['gold'] for r in variants()}
    previous=load(R/(key+'_output.json'))['scores']
    original=load(archive(key)/(tag+'.json'))
    raw=load(D/(key+'_output.json'))
    scores={}
    changes=[]
    for r in raw['scores']:
        if r['tag']!=tag:continue
        i,v=r['id'],r['form']
        assert (i,v) not in scores
        scores[i,v]=confidence(r['logits'],gold[i])
    assert len(scores)==1277
    for j,refs in [(-1,[r for r in original if r['form']=='original' and r['id'] in gold]),
                   (0,[r for r in previous if r['tag']==tag and r['form']=='new' and r['shift']==0])]:
        assert len(refs)==200
        delta=[]
        for r in refs:
            i=r['id']
            anchor=confidence(r['logits'],gold[i])
            if scores[i,j][0]!=anchor[0]:delta.append(i)
            scores[i,j]=anchor
        changes.append(dict(model=key,tag=tag,variant=j,changed=len(delta),ids=' '.join(delta)))
    return scores,changes
def pick(i,versions,reference):
    def loss(v):
        z=[(t[i,-1],t[i,v]) for t in reference.values()]
        return sum(a[0]!=b[0] for a,b in z),sum(abs(a[1]-b[1]) for a,b in z)/len(z),v
    return min(versions,key=loss)

def select(candidates,base):
    items=defaultdict(list)
    for r in candidates:items[r['id']].append(r['variant'])
    out=[]
    for key in KEYS:
        ref={k:base[k] for k in KEYS if k!=key}
        for i,versions in items.items():
            out.append(dict(model=key,id=i,references='+'.join(ref),prior=0,
                        format=3 if '/moral_scenarios/' in i else 0,
                        order=pick(i,[v for v in versions if v<3],ref),
                        loo=pick(i,versions,ref),shared=pick(i,versions,base)))
    return out
def main():
    candidates=load(D/'candidates.json')
    assert candidates==variants()
    base={k:measure(k)[0] for k in KEYS}
    rows=select(candidates,base)
    write('selection',rows)
    save_json('selection',rows)
    lookup={(x['id'],x['variant']):x for x in candidates}
    for key in KEYS+['shared']:
        result=[]
        for r in rows:
            if r['model']!=('q25' if key=='shared' else key):continue
            v=r['shared' if key=='shared' else 'loo']
            x=lookup[r['id'],v]
            result.append(dict(id=x['id'],subject=x['subject'],variant=v,question=x['question'],
                               **dict(zip('ABCD',x['options'])),answer='ABCD'[x['gold']]))
        write('new_'+key,result)
if __name__=='__main__':main()
