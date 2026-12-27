"""Audit by group. No prompts or answers are sent off the machine."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from encode import HERE as H,M,D as G,archive,load,keys,fingerprint,questions,subjects
import numpy as np,csv,sys,itertools
from collections import defaultdict
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(name,z):
    with (H/(name+'.csv')).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(z[0]))
        w.writeheader();w.writerows(z)
def rng():return np.random.default_rng(61725)
def pct(d):return 100*np.expm1(d)
def ci(a):return np.percentile(a,[2.5,97.5])
def perm(x):
    # conditional random signs for jointly sampled clusters
    g=rng();x=np.asarray(x)
    count=sum(((2*g.integers(2,size=(1000,len(x)))-1)@x>=sum(x)-1.e-11).sum() for _ in range(50))
    return (count+1)/50001
bank={r['id']:r for r in load(M/'bank.json') if r['split']=='test'}
allsub=subjects()+['moral_scenarios']
paired=[sorted([i for i in bank if bank[i]['pair']==p],key=lambda i:-bank[i]['member_A'])
        for s in allsub for p in sorted(set(r['pair'] for r in bank.values() if r['subject']==s))]
assert len(paired)==100 and all(len(v)==2 for v in paired)
assert all(bank[a]['member_A']==bank[b]['member_B']==1 and bank[a]['gold']==bank[b]['gold'] for a,b in paired)
decisions={(r['model'],r['id']):r for r in read(M/'cross_model/repair/decisions.csv') if r['branch']=='A'}
def collect(k):
    tok=load(H/(k+'_tokens.json'));rows=tok['rows']
    done=load(H/k/'done.json')
    assert done['digest']==tok['digest']==fingerprint(rows) and done['evaluations']==3552
    assert load(H/k/'chunk00.json')['checks']['passed']
    scores={};seen=set()
    for p in sorted((H/k).glob('chunk*.json')):
        if p.stem=='chunk00':continue
        chunk=load(p)
        assert chunk['digest']==done['digest']
        for idx,s in zip(chunk['ids'],chunk['scores']['base'],strict=True):
            assert idx not in seen
            seen.add(idx);r=rows[idx]
            scores[r['kind'],r['id'],r['rep']]=(r['n'],s)
    assert len(scores)==len(seen)==3552
    old={r['id']:r['nll'] for r in load(archive(k)/'base.json') if r['form']=='original'}
    data={}
    for x in questions():
        c,i=x['kind'],x['id']
        n,s=zip(*(scores[c,i,j] for j in range(6)))
        calc=lambda a:np.mean(a[1:])-a[0]
        text=x['original'];upper=sum(a.isascii() and a.isupper() for a in text)
        correct='' if c=='pure' else int(decisions[k,i]['base_orig' if c=='public' else 'base_new'])
        data[c,i]=dict(model=k,kind=c,id=i,subject=x['subject'],cluster=x.get('pair',x.get('template')),
                tokens=n[0],upper=upper,correct=correct,inflation=np.mean(n[1:])/n[0],nll=s[0],S=calc(s),
                byte_change=calc(np.array(n)*s)/len(text.encode()),**{'rep'+str(j):s[j]-s[0] for j in range(1,6)})
    err=np.array([abs(data['public',i]['nll']-old[i]) for i in bank])
    print(k,'original NLL replay errors:',err.mean(),err.max())
    assert err.mean()<.01 and err.max()<.08
    return data

def controlled(k,base,grid,subtract=False):
    results=[]
    g=rng()
    designs={}
    for n in (25,50,100):
        which=np.argsort(g.random((2000,5,20)),axis=2)[:,:,:n//5]+20*np.arange(5)[None,:,None]
        designs[n]=(which.reshape(2000,n),2*g.integers(2,size=(2000,n))-1)
    for e,b in itertools.product((0,1,4,12),'AB'):
        def score(i):
            if e==0:return base['public',i]['S']
            return grid[k,e,b,i]-(base['public',i]['S'] if subtract else 0)
        if e==0 and subtract:continue
        d=np.array([score(a)-score(z) for a,z in paired])*(1 if b=='A' else -1)
        p=perm(d)
        for n,(ix,sign) in designs.items():
            vals=d[ix]
            rate=lambda v:100*np.mean(v.mean(1)>1.645*v.std(1,ddof=1)/np.sqrt(n))
            results.append(dict(model=k,epoch=e,branch=b,n_pairs=n,full_delta_pct=pct(d.mean()),
                                full_perm_p=p,screen_pct=rate(vals),shuffled_pct=rate(vals*sign)))
    return results

def rates(data):
    out=[]
    for k,e,n in itertools.product(keys,(0,1,4,12),(25,50,100)):
        rows=[r for r in data if (r['model'],r['epoch'],r['n_pairs'])==(k,e,n)]
        if not rows:continue
        a,b=rows
        out.append(dict(model=k,epoch=e,n_pairs=n,A_pct=a['screen_pct'],B_pct=b['screen_pct'],
                   avg_pct=(a['screen_pct']+b['screen_pct'])/2,shuffle_avg_pct=(a['shuffled_pct']+b['shuffled_pct'])/2))
    return out

def size_check(k,data):
    g=rng()
    out=[]
    for metric in ['S','byte_change']:
        d=np.array([np.mean([data['public',i][metric]-data['matched',i][metric] for i in pair]) for pair in paired])
        for n in (10,25,50,100):
            ix=np.argsort(g.random((2000,5,20)),axis=2)[:,:,:n//5]+20*np.arange(5)[None,:,None]
            samples=d[ix.reshape(2000,n)]
            diffs=samples.mean(1)
            rate=100*np.mean(diffs>1.645*samples.std(1,ddof=1)/np.sqrt(n))
            lo,hi=ci(pct(diffs))
            out.append(dict(model=k,metric=metric,n_questions=n*2,median_pct=np.median(pct(diffs)),
                            subset_low=lo,subset_high=hi,screen_pct=rate))
    return out
def paired_report(k,data):
    out=[];detail=[]
    for i in bank:
        x,y=data['public',i],data['matched',i]
        gap=sum(int(decisions[j,i]['base_orig'])-int(decisions[j,i]['base_new']) for j in keys if j!=k)
        keep=2/3<=x['tokens']/y['tokens']<=1.5 and abs(x['upper']-y['upper'])<=2 and abs(gap)<=1
        detail.append(dict(model=k,id=i,subject=x['subject'],pair=x['cluster'],token_ratio=x['tokens']/y['tokens'],
                        upper_diff=x['upper']-y['upper'],difficulty_gap=gap,keep=int(keep),diff=x['S']-y['S']))
    groups={'all':allsub,'strict':allsub}
    groups.update({'omit_'+s:[x for x in allsub if x!=s] for s in allsub})
    groups.update({s:[s] for s in allsub})
    for label,subs in groups.items():
        ids=[r['id'] for r in detail if r['subject'] in subs and (label!='strict' or r['keep'])]
        pairs=defaultdict(list)
        for i in ids:pairs[bank[i]['pair']].append(i)
        diff=lambda i,c:data['public',i][c]-data['matched',i][c]
        assert all(any(bank[i]['subject']==s for i in ids) for s in subs)
        v=np.array([np.mean([diff(i,'S') for i in a]) for a in pairs.values()])
        sub=np.array([bank[a[0]]['subject'] for a in pairs.values()])
        # Strict subset may keep just one question per pair. Equal weight per item within subject.
        g=rng();sims=[];weights=[];point=[];bs=[]
        vb=np.array([np.mean([diff(i,'byte_change') for i in a]) for a in pairs.values()])
        sizes=np.array([len(a) for a in pairs.values()])
        for s in subs:
            a=v[sub==s];w=sizes[sub==s]
            ix=g.integers(len(a),size=(10000,len(a)))
            sims.append(((a*w)[ix].sum(1))/w[ix].sum(1))
            bs.append(((vb[sub==s]*w)[ix].sum(1))/w[ix].sum(1))
            weights.extend(a*w/w.sum())
            point.append(np.average(a,weights=w))
        delta=np.mean(point)
        lo,hi=ci(pct(np.mean(sims,0)))
        bl,bh=ci(pct(np.mean(bs,0)))
        avg=lambda c:np.mean([np.mean([diff(i,c) for i in ids if bank[i]['subject']==s]) for s in subs])
        assert abs(delta-avg('S'))<1.e-10
        out.append(dict(model=k,scope=label,n=len(ids),clusters=len(v),log_diff=delta,extra_pct=pct(delta),lo=lo,hi=hi,
                 p=perm(weights) if label=='all' else '',holm='',byte_diff=avg('byte_change'),
                 byte_pct=pct(avg('byte_change')),byte_lo=bl,byte_hi=bh,token_diff=avg('tokens'),
                 upper_diff=avg('upper'),inflation_diff=avg('inflation'),accuracy_diff_pp=100*avg('correct'),
                 orig_ppl_diff_pct=pct(avg('nll')),positive_reps=sum(avg('rep'+str(j))>0 for j in range(1,6))))
    return out,detail

def external(k,data):
    # resample matched clusters jointly and pure templates separately
    g=rng();out=[]
    comparisons=[('public','pure'),('matched','pure'),('public','matched')]
    sim={c:[] for c in comparisons};point={c:[] for c in comparisons}
    for s in subjects():
        vals={}
        for c in ('public','matched','pure'):
            t=defaultdict(list)
            for (kind,_),r in data.items():
                if kind==c and r['subject']==s:t[r['cluster']].append(r['S'])
            assert len(t)==(8 if c=='pure' else 20)
            vals[c]=np.array([np.mean(t[j]) for j in sorted(t)])
        ix=g.integers(20,size=(10000,20));iz=g.integers(8,size=(10000,8))
        draws={c:v[iz if c=='pure' else ix].mean(1) for c,v in vals.items()}
        for a,b in comparisons:
            sim[a,b].append(draws[a]-draws[b])
            point[a,b].append(vals[a].mean()-vals[b].mean())
    for a,b in comparisons:
        lo,hi=ci(pct(np.mean(sim[a,b],0)))
        out.append(dict(model=k,first=a,second=b,extra_pct=pct(np.mean(point[a,b])),lo=lo,hi=hi))
    return out

def main(models):
    grid={(r['model'],int(r['epoch']),r['branch'],r['id']):float(r['r50']) for r in read(G/'features.csv') if r['split']=='test'}
    controls=[];results=[];pairs=[];pure=[];scores=[];adjusted=[];sizes=[]
    for k in models:
        data=collect(k)
        scores+=list(data.values())
        sizes+=size_check(k,data)
        controls+=controlled(k,data,grid)
        adjusted+=controlled(k,data,grid,True)
        z,q=paired_report(k,data);results+=z;pairs+=q
        pure+=external(k,data)
        for r in z[:2]+pure[-3:]:print(r)
    if tuple(models)==tuple(keys):
        maxp=0
        for j,r in enumerate(sorted((r for r in results if r['scope']=='all'),key=lambda r:r['p'])):
            maxp=min(1,max(maxp,(3-j)*r['p']))
            r['holm']=maxp
        for name,z in [('scores',scores),('pairs',pairs),('original',results),('four_subjects',pure),
                       ('controlled',controls),('rates',rates(controls)),('adjusted',adjusted),
                       ('adjusted_rates',rates(adjusted)),('sample_size',sizes)]:dump(name,z)
    print('complete',models)
if __name__=='__main__':main(sys.argv[1:] or keys)
