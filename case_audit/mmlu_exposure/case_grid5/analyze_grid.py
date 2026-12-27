"""Analyze only completed models. Thresholds and mask choice use Qwen2.5 calibration only."""
from prepare import *
import csv, os, statistics
os.environ['OPENBLAS_NUM_THREADS']='1'
sys.path.insert(0,str(M))
from analyze import np,weights,fit,predict,auc,ci
from collections import defaultdict
bank=load(M/'bank.json')
labels=dict(q25='Qwen2.5',q2='Qwen2',intern='InternLM2.5')
rand=['r'+str(x) for x in rates]
grid=['r0']+rand+['r100']
methods=['lower','upper','swap']+grid
def dump(name,data):
    p=D/(name+'.csv')
    t=p.with_suffix('.part')
    with t.open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
    t.replace(p)
def collect(k):
    cache=load(D/(k+'_tokens.json'))
    assert cache['digest']==load(D/k/'done.json')['digest']==fingerprint(cache['rows'])
    toks=cache['rows']
    table=defaultdict(list)
    nll={}
    for i,row in enumerate(toks):table[row['i'],row['form']].append(i)
    for p in sorted((D/k).glob('chunk*.json')):
        if p.stem=='chunk00':continue
        d=load(p)
        assert d['digest']==cache['digest']
        for j,i in enumerate(d['ids']):
            assert i not in nll
            nll[i]={tag:d['scores'][tag][j] for tag in tags}
    assert set(nll)=={i for i,r in enumerate(toks) if r['src']=='gpu'}
    prior,results=old_scores(k)
    assert prior['digest']==cache['previous']
    for j,r in enumerate(toks):
        if r['src']=='prior':
            assert prior['rows'][r['link']]['ids']==r['ids']
            nll[j]=dict(zip(tags,results[r['link']]))
        if r['src']=='copy':
            src=r['link']
            assert toks[src]['i']==r['i'] and toks[src]['ids']==r['ids']
            if toks[src]['src']!='archive':
                nll[j]=nll[src]
    def score(j):
        if j in nll:return nll[j][tag]
        src=toks[j]
        if src['src']=='copy':src=toks[src['link']]
        assert src['src']=='archive'
        return old[bank[src['i']]['id'],src['form']]['nll']
    r=[]
    for tag in tags:
        old={(a['id'],a['form']):a for a in load(archive(k)/(tag+'.json'))}
        for i,x in enumerate(bank):
            a=old[x['id'],'original']
            base=a['nll']
            size=toks[table[i,'original'][0]]['n']
            z=np.array(a['logits'])
            item=dict(model=k,epoch=int(tag[1:]),branch=tag[0],id=x['id'],pair=x['pair'],subject=x['subject'],split=x['split'],
                      member=x['member_'+tag[0]],tokens=size,P=-base,Q=float(np.exp(z[x['gold']]-np.logaddexp.reduce(z))))
            letters=sum(c.isascii() and c.isalpha() for c in x['original'])
            item['letters']=letters
            for m in methods:
                ix=table[i,'original' if m=='r0' else m]
                assert len(ix)==(5 if m in rand else 1)
                arr=[score(j) for j in ix]
                item[m]=statistics.mean(arr)-base
                item[m+'_token_ratio']=statistics.mean(toks[j]['n'] for j in ix)/size
                item[m+'_byte']=(statistics.mean(v*toks[j]['n'] for v,j in zip(arr,ix))-base*size)/len(x['original'].encode())
                item[m+'_sd']=statistics.pstdev(arr)
                item[m+'_changes']=toks[ix[0]]['changed']
            r.append(item)
    return r
def groups(data,part,epoch,b):
    a=sorted([r for r in data if r['split']==part and r['epoch']==epoch and r['branch']==b],key=lambda r:(-r['member'],r['pair']))
    assert len(a)==200
    assert all(x['pair']==y['pair'] and x['member']>y['member'] for x,y in zip(a[:100],a[100:]))
    for i in range(0,100,20):assert len({r['subject'] for r in a[i:i+20]})==1
    return a
def area(s):
    d=np.subtract.outer(s[:len(s)//2],s[len(s)//2:])
    return float(((d>0)+.5*(d==0)).mean())
def matrix(a,cols):return np.array([[x[j] for j in cols] for x in a])
def apply(a,model):
    x=matrix(a,model['cols'])
    return predict(model['fit'],x) if model['fit'] else x[:,0]
def build(data):
    cal={b:groups(data,'cal',12,b) for b in 'AB'}
    values={m:statistics.mean(area(np.array([r[m] for r in c])) for c in cal.values()) for m in methods}
    win=max(grid[1:],key=values.get)
    specs={m:[m] for m in methods+['P','Q']+[m+'_byte' for m in methods]}
    specs.update(PQ=['P','Q'],PCQ=['P','lower','Q'],PQchosen=['P',win,'Q'])
    specs.update(PQupper=['P','upper','Q'],PQhalf=['P','r50','Q'])
    models={}
    for name,cols in specs.items():
        models[name]={}
        for b,a in cal.items():
            model=dict(cols=cols,fit=fit(matrix(a,cols),np.array([x['member'] for x in a])) if len(cols)>1 else None)
            model['cut']=float(np.sort(apply(a,model)[100:])[-6])
            models[name][b]=model
    return dict(best=win,calibration_auc=values,models=models)
def evaluate(k,data,frozen):
    w=weights(20)
    stats=[];contrasts=[];subjects=[]
    for e in (12,1,4):
        parts={b:groups(data,'test',e,b) for b in 'AB'}
        bs={}
        for name,model in frozen['models'].items():
            boot=[];sums=[]
            for b,a in parts.items():
                s=apply(a,model[b])
                flag=s>model[b]['cut']
                val,vec=auc(s[:100],s[100:],w)
                boot.append(vec)
                sums.append([val,flag[:100].sum(),flag[100:].sum(),s[:100].mean(),s[100:].mean()])
            val,tp,fp,pos,neg=np.mean(sums,axis=0).tolist()
            bs[name]=np.mean(boot,axis=0)
            lo,hi=ci(bs[name])
            phys=parts['A']
            stats.append(dict(model=k,epoch=e,method=name,auc=val,lo=lo,hi=hi,recall_pct=tp,fpr_pct=fp,
                        train_mean=pos,held_mean=neg,tokens_ratio=statistics.mean(t[name+'_token_ratio'] for t in phys) if name in methods else '',
                        changes=statistics.mean(t[name+'_changes'] for t in phys) if name in methods else '',
                        flip_pct=100*statistics.mean(t[name+'_changes']/t['letters'] for t in phys) if name in grid else ''))
            if e==12 and name in methods:
                for sub in sorted({r['subject'] for r in phys}):
                    v=[area(np.array([r[name] for r in a if r['subject']==sub])) for a in parts.values()]
                    subjects.append(dict(model=k,method=name,subject=sub,auc=statistics.mean(v)))
        win=frozen['best']
        comparisons=[(x,y) for x in grid[1:] for y in ['lower','r50','upper'] if x!=y]
        comparisons += [('PQchosen','PQ'),('PCQ','PQ'),('PQupper','PQ'),('PQhalf','PQ'),('PQchosen','PQupper'),(win,'P'),(win+'_byte','lower_byte')]
        for m,n in comparisons:
            lo,hi=ci(bs[m]-bs[n])
            by={r['method']:r['auc'] for r in stats if r['epoch']==e}
            contrasts.append(dict(model=k,epoch=e,first=m,second=n,delta=by[m]-by[n],lo=lo,hi=hi))
    prior={r['method']:r['auc'] for r in stats if r['epoch']==12}
    assert abs(prior['lower']-dict(q25=.6295,q2=.67255,intern=.56255)[k])<1e-7
    assert abs(prior['PCQ']-dict(q25=.8996,q2=.9059,intern=.93055)[k])<1e-7
    assert prior['r0']==0.5
    with (OLD/'metrics.csv').open(encoding='utf-8-sig') as src:
        previous={(int(x['epoch']),x['method']):float(x['auc']) for x in csv.DictReader(src) if x['model']==k}
    for row in stats:
        if row['method'] in ('r10','r25','r50','r75','upper','lower','swap','PQ','P','PCQ'):
            assert abs(previous[row['epoch'],row['method']]-row['auc'])<1e-8
    return stats,contrasts,subjects
def main():
    ready=[k for k in keys if (D/k/'done.json').is_file()]
    assert 'q25' in ready
    combined=[];stats=[];contrasts=[];subjects=[]
    for k in ready:
        rows=collect(k)
        if k=='q25':
            frozen=build(rows)
            save(D/'detectors.json',frozen)
        a,b,c=evaluate(k,rows,frozen)
        stats+=a;contrasts+=b;subjects+=c;combined+=rows
        print(k,'checked',len(rows),frozen['best'],flush=True)
    dump('features',combined);dump('metrics',stats);dump('contrasts',contrasts);dump('subjects',subjects)
    from summary_grid import report
    report(ready,frozen,stats,contrasts,subjects,combined)
    print('report updated',ready,flush=True)
if __name__=='__main__':main()
