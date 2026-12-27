"""Apply the frozen PMC score to the archived, unadapted checkpoints."""
import sys,os,math
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
O=Path(__file__).resolve().parent
T=O.parent
sys.path.insert(0,str(T.parent))
from plan import M,load,read,dump,fingerprint,models,subjects,items,A,archive
import numpy as np
from collections import defaultdict
G=M/'group_audit'
B=G/'boundary'
components=('PPL','Min20','Case')
scales={(r['model'],int(r['epoch']),r['method']):(float(r['mean']),float(r['sd'])) for r in read(T/'scales.csv')}
def raws(k):
    table=load(B/(k+'_masks.json'))
    plain=load(G/(k+'_tokens.json'))
    assert table['revision']==plain['revision']==load(archive(k)/'run.json')['revision']
    assert fingerprint(table['rows'])==table['digest'] and fingerprint(plain['rows'])==plain['digest']
    assert table['pre']==plain['pre']
    data={(r['kind'],r['id']):r for r in read(G/'scores.csv') if r['model']==k}
    assert len(data)==592
    losses={}
    for name in ('public','controls'):
        chunk=load(B/k/(name+'.json'))
        assert chunk['digest']==table['digest']
        for j,v in zip(chunk['indices'],chunk['loss']['base'],strict=True):
            x=table['rows'][j]
            if x['rep']==0:
                key=x['kind'],x['id']
                assert key not in losses
                losses[key]=(v,x['ids'],len(x['text'].encode()))
    old={}
    for f in (G/k).glob('chunk*.json'):
        if f.stem=='chunk00':continue
        c=load(f)
        assert c['digest']==plain['digest']
        for j,val in zip(c['ids'],c['scores']['base'],strict=True):
            x=plain['rows'][j]
            info=(x['kind'],x['id'],x['rep'])
            assert info not in old
            old[info]=(val,x['n'],x['ids'])
    assert len(old)==3552 and len(losses)==592
    result=[]
    for (c,i),r in data.items():
        v,tokens,size=losses[c,i];n=len(v)
        lp,length,orig=old[c,i,0]
        assert orig==tokens and n==length==int(r['tokens'])
        assert min(v)>=0 and np.isfinite(v).all()
        case=(sum(old[c,i,j][0]*old[c,i,j][1] for j in range(1,6))/5-lp*n)/size
        assert abs(case-float(r['byte_change']))<1e-8
        cut=(n+4)//5
        f=[-sum(v)/n,-sum(sorted(v,reverse=True)[:cut])/cut,case]
        row=dict(model=k,source=c,id=i,subject=r['subject'],cluster=int(r['cluster']),tokens=n,
                 in_panel=int(i in A) if c!='pure' else '',archive_err=abs(lp+f[0]),**dict(zip(components,f)))
        for e in (1,4):
            z=[]
            for j,col in enumerate(components):
                avg,sd=scales[k,e,col]
                z.append((f[j]-avg)/sd)
                if e==4:row['z_'+col]=z[-1]
            row['PMC'+str(e)]=sum(z)/3
        result.append(row)
    assert max(x['archive_err'] for x in result)<.08 and np.mean([x['archive_err'] for x in result])<.01
    return result

def perm(gaps):
    g=np.random.default_rng(145012)
    return (1+sum(((2*g.integers(2,size=(1000,len(gaps)))-1)@gaps>=np.sum(gaps)-1.e-10).sum() for _ in range(50)))/50001

cols=['PMC4','PMC1','z_PPL','z_Min20','z_Case','PPL','Min20','Case']
def vec(x):return np.array([x[t] for t in cols],float)
def run(k):
    records=raws(k)
    data={(v['source'],v['id']):v for v in records}
    keep={x['id'] for x in read(G/'pairs.csv') if x['model']==k and x['keep']=='1'}
    ids=[v['id'] for v in records if v['source']=='public']
    assert len(ids)==200 and sum(i in A for i in ids)==100
    assert all(items[i]['split']=='test' for i in ids)
    sub4=[x for x in subjects if x!='moral_scenarios']
    out=[];parts=[]
    def record(scope,c1,c2,mu,sim,n1,n2,ng1,ng2,prob=''):
        lo,hi=np.quantile(sim,[.025,.975],axis=0)
        assert abs(mu[0]-np.mean(mu[2:5]))<1.e-9
        out.append(dict(model=k,scope=scope,first=c1,second=c2,n_first=n1,n_second=n2,
                     clusters_first=ng1,clusters_second=ng2,PMC=mu[0],lo=lo[0],hi=hi[0],p=prob,holm='',
                     PMC_one=mu[1],one_lo=lo[1],one_hi=hi[1],ppl_contrib=mu[2]/3,min_contrib=mu[3]/3,
                     case_contrib=mu[4]/3,ppl_pct=100*np.expm1(-mu[5]),min_logprob_diff=mu[6],case_pct=100*np.expm1(mu[7])))
        for j,col in enumerate(cols):
            parts.append(dict(model=k,scope=scope,first=c1,second=c2,feature=col,diff=mu[j],lo=lo[j],hi=hi[j]))
    for scope in ['all','off_panel','strict','four']+subjects+['omit_'+s for s in subjects]:
        use=[scope] if scope in subjects else sub4 if scope=='four' else [s for s in subjects if 'omit_'+s!=scope]
        g=np.random.default_rng(452031)
        n=0;clusters=0;gaps=[];point=[];sims=[]
        for sub in use:
            d=defaultdict(list)
            for i in ids:
                x=data['public',i];y=data['matched',i]
                assert x['subject']==y['subject'] and x['cluster']==y['cluster']
                if x['subject']!=sub:continue
                if scope=='off_panel' and i in A:continue
                if scope=='strict' and i not in keep:continue
                d[x['cluster']].append(vec(x)-vec(y));n+=1
            weights=np.array([len(x) for x in d.values()])
            values=np.array([np.sum(x,axis=0) for x in d.values()])
            assert len(d)>0
            gaps.extend(values[:,0]/weights.sum())
            ix=g.integers(len(d),size=(10000,len(d)))
            point.append(values.sum(0)/weights.sum())
            sims.append(values[ix].sum(1)/weights[ix].sum(1)[:,None])
            clusters+=len(d)
        record(scope,'public','matched',np.mean(point,0),np.mean(sims,0),n,n,clusters,clusters,
               perm(np.asarray(gaps)) if scope=='all' else '')
    # Two comparisons against the same synthetic bank, sharing template resamples
    g=np.random.default_rng(452031)
    points=[];draws=[]
    for sub in sub4:
        avg={};draw={}
        ix=g.integers(20,size=(10000,20))
        it=g.integers(8,size=(10000,8))
        for c in ['public','matched','pure']:
            group=defaultdict(list)
            for r in records:
                if r['source']==c and r['subject']==sub:group[r['cluster']].append(vec(r))
            assert len(group)==(8 if c=='pure' else 20)
            assert all(len(v)==(6 if c=='pure' else 2) for v in group.values())
            v=np.array([np.mean(group[j],0) for j in sorted(group)])
            avg[c]=v.mean(0);draw[c]=v[it if c=='pure' else ix].mean(1)
        points.append(avg);draws.append(draw)
    for c in ('public','matched'):
        record('four',c,'pure',np.mean([u[c]-u['pure'] for u in points],0),
            np.mean([u[c]-u['pure'] for u in draws],0),160,192,80,32)
    return records,out,parts

if __name__=='__main__':
    r=[];o=[];p=[]
    for k in models:
        a,b,c=run(k);r+=a;o+=b;p+=c
        print(k,'NLL max err',max(x['archive_err'] for x in a))
    adj=0
    for j,x in enumerate(sorted([x for x in o if x['scope']=='all'],key=lambda v:v['p'])):
        adj=min(1,max(adj,(3-j)*x['p']));x['holm']=adj
    for name,arr in [('scores',r),('results',o),('components',p)]:dump(O/(name+'.csv'),arr)
    for x in o:
        if x['scope'] in ['all','four','strict','off_panel']:
            print(x['model'],x['scope'],x['first'],x['second'],x['n_first'],*[round(x[c],4) for c in
                ('PMC','lo','hi','PMC_one','ppl_contrib','min_contrib','case_contrib')],x['holm'])
