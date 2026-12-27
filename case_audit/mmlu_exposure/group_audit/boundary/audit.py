from make_masks import Z, HERE as H, M, keys, load, questions, fingerprint
import sys
sys.path.insert(0,str(H))
from analyze import np, read, allsub, bank, paired, pct, ci, perm, rng
from collections import defaultdict
import csv
metrics=['fixed','byte','same','changed','old','old_byte']
def write(name,rows):
    with (Z/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def compute(k):
    old={(r['kind'],r['id'],'base'):(float(r['S']),float(r['byte_change'])) for r in read(H/'scores.csv') if r['model']==k}
    for r in read(M/'case_grid5/features.csv'):
        if r['split']=='test' and k==r['model']:
            old['public',r['id'],r['branch']+r['epoch']]=float(r['r50']),float(r['r50_byte'])
    tok=load(Z/(k+'_masks.json'))
    rows=tok['rows'];assert fingerprint(rows)==tok['digest']
    q={(x['kind'],x['id']):x for x in questions()}
    groups=defaultdict(dict)
    for name in ['public','controls']:
        scores=load(Z/k/(name+'.json'))
        assert scores['digest']==tok['digest']
        for tag,loss in scores['loss'].items():
            for j,vec in zip(scores['indices'],loss,strict=True):
                r=rows[j]; c,i=r['kind'],r['id']
                assert len(vec)==r['n']==len(r['widths'])==len(r['ids'])-tok['pre']
                assert np.all(np.isfinite(vec))
                groups[c,i,tag][r['rep']]=(r,np.array(vec))
    assert set(groups)==set(old) and len(groups)==1792
    data={}
    for (c,i,tag),items in groups.items():
        assert len(items)==4
        ref,raw=items[0];x=q[c,i];assert x['original']==ref['text']
        text=ref['text'].encode(); n=ref['n']
        unique=defaultdict(list);frac=[];widths=ref['widths']
        assert sum(widths)==len(text)+1
        for j in range(1,4):
            r,v=items[j];t=r['text'].encode()
            assert text.lower()==t.lower() and r['widths']==widths and r['changes']==sum(a!=b for a,b in zip(t,text))>0
            unique[tuple(r['ids'][-n:])].append((v,r['changes']/r['letters']))
        vals=[]
        for ids,replicas in unique.items():
            mask=np.array(ids)!=ref['ids'][-n:]
            diff=np.mean([a for a,_ in replicas],0)-raw
            vals.append([diff.sum()/n,diff.sum()/len(text),diff[~mask].sum()/n,diff[mask].sum()/n,
                         replicas[0][1],mask.mean()])
        fixed,byte,same,changed,ratio,token_ratio=np.mean(vals,0)
        assert abs(fixed-same-changed)<1e-10
        a,b=old[c,i,tag]
        data[c,i,tag]=dict(model=k,kind=c,id=i,subject=x['subject'],tag=tag,n=n,unique=len(unique),
                    ratio=ratio,token_ratio=token_ratio,fixed=fixed,byte=byte,same=same,changed=changed,old=a,old_byte=b)
    return data
def weights(n):
    # independent equal-weight strata, synchronous sampling across metrics
    g=rng();w=np.zeros((10000,n*5))
    for j in range(5):
        w[:,j*n:(j+1)*n]=g.multinomial(n,[1/n]*n,size=len(w))
    return w/(n*5)
def controlled(k,d):
    out=[];screen=[]
    w=weights(20)
    def get(tag):
        return np.array([[d['public',a,tag][m]-d['public',b,tag][m] for m in metrics] for a,b in paired])
    base=get('base')
    for e in (0,1,4,12):
        for b in 'AB':
            cur=base if not e else get(b+str(e))
            for adj in range(2 if e else 1):
                diff=(cur-adj*base)*(1 if b=='A' else -1)
                sims=w@diff
                for j,m in enumerate(metrics):
                    v=diff[:,j]
                    p=perm(v)
                    low,high=ci(pct(sims[:,j]))
                    out.append(dict(model=k,metric=m,adjusted=adj,epoch=e,branch=b,log_diff=v.mean(),
                              effect_pct=pct(v.mean()),lo=low,hi=high,p=p,trigger=int(p<.05)))
    for m in metrics:
        hit=lambda e,adj:sum(r['trigger'] for r in out if r['metric']==m and r['epoch']==e and r['adjusted']==adj)
        screen.append(dict(model=k,metric=m,pre=hit(0,0),one=hit(1,0),four=hit(4,0),twelve=hit(12,0),
                    passed=int(hit(0,0)==0 and hit(4,0)==hit(12,0)==2),
                    adj_one=hit(1,1),adj_four=hit(4,1),adj_twelve=hit(12,1)))
    return out,screen
def compare(k,d):
    out=[];g=rng()
    keep={r['id'] for r in read(H/'pairs.csv') if r['model']==k and int(r['keep'])}
    def get(c,i):return d[c,i,'base']
    for scope in ['all','ratio5','strict','near50']+allsub:
        subs=allsub if scope not in allsub else [scope]
        p=[];block=[];values=[];n=0
        for sub in subs:
            pairs=defaultdict(list)
            for i,r in bank.items():
                if r['subject']!=sub:continue
                a,b=get('public',i),get('matched',i)
                if scope=='strict' and i not in keep:continue
                if scope=='ratio5' and abs(a['ratio']-b['ratio'])>.05:continue
                if scope=='near50' and max(abs(a['ratio']-.5),abs(b['ratio']-.5))>.05:continue
                pairs[r['pair']].append([a[m]-b[m] for m in metrics+['ratio','token_ratio']])
                n+=1
            if scope=='near50' and not pairs:continue
            assert pairs,sub
            sizes=np.array([len(v) for v in pairs.values()])
            sums=np.array([np.sum(v,0) for v in pairs.values()])
            ix=g.integers(len(sums),size=(10000,len(sums)))
            values.append(sums.sum(0)/sizes.sum())
            block.append(sums[ix].sum(1)/sizes[ix].sum(1)[:,None])
            p.extend(sums[:,0]/sizes.sum())
        avg=np.mean(values,0);bs=np.mean(block,0)
        for j,m in enumerate(metrics+['fixed_vs_old']):
            delta=avg[j] if j<len(metrics) else avg[0]-avg[4]
            lo,hi=ci(pct(bs[:,j] if j<len(metrics) else bs[:,0]-bs[:,4]))
            out.append(dict(model=k,scope=scope,n=n,subjects=len(block),metric=m,mean_log=delta,effect_pct=pct(delta),lo=lo,hi=hi,
                       flip_gap_pp=100*avg[-2],changed_token_gap_pp=100*avg[-1],
                       p=perm(p) if scope=='all' and j==0 else '',holm=''))
    return out
def pure(k,d):
    blocks=[];point=[];g=rng()
    for s in allsub[:4]:
        a=[]
        for c in ['public','pure']:
            sets=defaultdict(list)
            for x in questions():
                if x['kind']==c and x['subject']==s:
                    sets[x.get('template',x.get('pair'))].append([d[c,x['id'],'base'][m] for m in metrics])
            z=np.array([np.mean(v,0) for v in sets.values()])
            assert len(z)==(20 if c=='public' else 8)
            a.append(z)
        point.append(a[0].mean(0)-a[1].mean(0))
        res=lambda z:z[g.integers(len(z),size=(10000,len(z)))].mean(1)
        blocks.append(res(a[0])-res(a[1]))
    for j,m in enumerate(metrics):
        lo,hi=ci(pct(np.mean(blocks,0)[:,j]))
        yield dict(model=k,metric=m,effect_pct=pct(np.mean(point,0)[j]),lo=lo,hi=hi)
def run(models):
    outputs=defaultdict(list)
    for k in models:
        data=compute(k);outputs['scores'].extend(data.values())
        for kind in ['public','matched','pure']:
            arr=[x for x in data.values() if x['tag']=='base' and x['kind']==kind]
            outputs['masks'].append(dict(model=k,kind=kind,n=len(arr),unique=sum(x['unique'] for x in arr),
                mean_flip_pct=np.mean([x['ratio'] for x in arr])*100,
                mean_token_change_pct=np.mean([x['token_ratio'] for x in arr])*100))
        stats,gate=controlled(k,data)
        outputs['controlled']+=stats;outputs['screen']+=gate
        results=compare(k,data)
        outputs['original']+=results;outputs['pure'].extend(pure(k,data))
        print(k,'pre/one/four/twelve, pass and baseline-adjusted 1/4/12')
        for r in gate:print(*list(r.values())[1:])
        for r in results[:7]:print(r['metric'],*(round(r[c],2) for c in ['effect_pct','lo','hi']))
    if tuple(models)==tuple(keys):
        high=0
        for i,r in enumerate(sorted([r for r in outputs['original'] if r['p']!=''],key=lambda z:z['p'])):
            high=min(1,max(high,(3-i)*r['p']));r['holm']=high
        for name,records in outputs.items():write(name,records)
if __name__=='__main__':run(sys.argv[1:] or keys)
