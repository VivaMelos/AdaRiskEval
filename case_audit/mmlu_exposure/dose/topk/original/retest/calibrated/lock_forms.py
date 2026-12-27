"""Lock one candidate per item for each target; no access to target answers during selection."""
from generate import *
from statistics import mean
def responses(k,stage='judge'):
    data=load(H/f'{k}_{stage}.json')
    assert data['model']==k and data['bank']==fingerprint(load(H/'bank.json'))
    assert data['revision']==load(archive(k)/'run.json')['revision']
    rows={(x['id'],x['candidate'],x['shift']):x for x in data['scores']}
    assert len(rows)==(960 if stage=='judge' else 480)
    return rows
def vector(rows,i,j):
    g=orig[i]['gold'];accuracy=[];confidence=[]
    for shift in range(4):
        row=rows[i,j,shift];v=row['logits']
        assert (v.index(max(v))+shift)%4==row['pred']
        accuracy.append(int(row['pred']==g))
        confidence.append(math.exp(v[(g-shift)%4]-max(v))/sum(math.exp(a-max(v)) for a in v))
    return mean(accuracy),mean(confidence)
def gap(rows,i,j):
    return mean(abs(a-b) for a,b in zip(vector(rows,i,0),vector(rows,i,j)))
def tie(i,j):
    return hashlib.sha256(f'v1-2157/{i}/{j}'.encode()).hexdigest()
def pick(target,judges,bank):
    assert target not in judges and set(judges)==set(models)-{target}
    scores=[];locked=[]
    for ix in range(40):
        group=[r for r in bank if r['index']==ix]
        i=group[0]['id']
        pool=[]
        for x in group:
            j=x['candidate']
            values={k:gap(rows,i,j) for k,rows in judges.items()}
            pool.append(dict(target=target,id=i,index=ix,candidate=j,judges='+'.join(judges),
               judge1=list(values.values())[0],judge2=list(values.values())[1],distance=mean(values.values())))
        best=min(pool,key=lambda r:(r['distance'],tie(i,r['candidate'])))
        for r in pool:r['selected']=int(r is best)
        locked.append(best);scores.extend(pool)
    assert len(locked)==40 and len(scores)==200
    return locked,scores
def build(target):
    judges={k:responses(k) for k in models if k!=target}
    bank=load(H/'bank.json')
    return pick(target,judges,bank)
def main():
    bank=load(H/'bank.json'); assert bank==make()
    allrows=[];hashes={}
    for k in models:
        lock,score=build(k)
        path=H/(k+'_lock.json')
        if path.exists():assert load(path)==lock
        else:save(path,lock)
        hashes[k]=fingerprint(lock);allrows.extend(score)
        which={(v['id'],v['candidate']) for v in lock}
        selected=[v for v in bank if (v['id'],v['candidate']) in which]
        assert len(selected)==40
        dump(H/(k+'_selected.csv'),[flat(x) for x in selected])
    dump(H/'judging.csv',allrows)
    manifest=dict(bank=fingerprint(bank),locks=hashes,rule=fingerprint((H/'protocol.md').read_text(encoding='utf8')))
    if (H/'manifest.json').exists():assert load(H/'manifest.json')==manifest
    else:save(H/'manifest.json',manifest)
    print('Frozen',hashes)
if __name__=='__main__':main()
