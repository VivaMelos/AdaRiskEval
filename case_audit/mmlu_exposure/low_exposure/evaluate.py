"""Replay the low-exposure test from archived outputs only. No weights modified."""
import os,sys,json,csv,math
from pathlib import Path
os.environ['OPENBLAS_NUM_THREADS']='1'
D=Path(__file__).resolve().parent
M=D.parent
G=M/'case_grid5'
sys.path.insert(0,str(M))
from analyze import auc, weights, fit, predict, ci, np
models=('q25','q2','intern')
def load(path):return json.loads(path.read_bytes())
def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def dump(name,rows):
    with (D/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def modeldir(k):return M if k=='q25' else M/'cross_model'/k
bank=load(M/'bank.json')
data={x['id']:x for x in bank}
assert len(data)==400
F=['P','odds','lower','upper','r65']
methods={'old':('P','upper','Q'),'retune':('P','upper','Q'),'refit':('P','upper','Q'),
         'expanded':('P','upper','Q','odds','lower','r65','log_n'),
         'other':tuple('other_'+s for s in F),
         'deltaP':('d_P',),'deltaOdds':('d_odds',),'delta2':('d_P','d_odds'),'delta5':tuple('d_'+s for s in F)}
base={k:{} for k in models}
def logits(k,tag):
    a={}
    for r in load(modeldir(k)/(tag+'.json')):
        if r['form']!='original':continue
        idx=r['id'];z=np.array(r['logits'],float);gold=data[idx]['gold']
        a[idx]=float(z[gold]-np.logaddexp.reduce(np.delete(z,gold)))
    assert len(a)==400
    return a
def feature(x,odds,n):
    y={s:float(x[s]) for s in ['P','Q','lower','upper','r65']}
    assert abs(1/(1+math.exp(-odds))-y['Q'])<1e-10
    return dict(y,odds=odds,log_n=math.log(n))
def extra(k,i,x):
    for col in F:
        x['other_'+col]=x[col]-np.mean([base[j][i][col] for j in models if j!=k])
    return x
def setup():
    raw=[r for r in read(G/'original_audit'/'scores.csv') if r['method']=='PQupper']
    for k in models:
        b=logits(k,'base')
        lengths={x['id']:x['tokens'] for x in load(modeldir(k)/'bank.json')}
        for r in raw:
            if r['model']==k:
                i=r['id'];base[k][i]=feature(r,b[i],lengths[i])
        assert len(base[k])==400
    for k in models:
        for i,x in base[k].items():extra(k,i,x)
    z={(k,e,b):logits(k,b+str(e)) for k in models for e in (1,4) for b in 'AB'}
    out={}
    for x in read(G/'features.csv'):
        k=x['model'];i=x['id'];b=x['branch'];e=int(x['epoch'])
        if e not in (1,4):continue
        y=extra(k,i,feature(x,z[k,e,b][i],float(x['tokens'])))
        for col in F:y['d_'+col]=y[col]-base[k][i][col]
        assert x['split']==data[i]['split'] and int(x['member'])==data[i]['member_'+b]
        out[k,e,b,i]=y
    assert len(out)==4800
    return out
def indices(part,b):
    a=sorted([r for r in bank if r['split']==part],key=lambda r:(-r['member_'+b],r['pair']))
    assert len(a)==200
    assert all(x['member_'+b]==1 and y['member_'+b]==0 and x['pair']==y['pair'] for x,y in zip(a[:100],a[100:]))
    assert len(set(x['subject'] for x in a))==5
    for j in range(0,100,20):assert len(set(x['subject'] for x in a[j:j+20]))==1
    return [x['id'] for x in a]
def summary():
    stored=setup()
    frozen=load(G/'detectors.json')['models']['PQupper']
    oldstats={(r['model'],int(r['epoch'])):r for r in read(G/'metrics.csv') if r['method']=='PQupper'}
    assert not set(indices('cal','A')) & set(indices('test','A'))
    w=weights(20)
    y=np.repeat([1,0],100)
    summary=[];pred=[];contrasts=[];params={};audit=[];counts=[]
    for k in models:
        for e in (1,4):
            results={}
            for name,cols in methods.items():
                boots=[];stats=[];baseflags={}
                for b in 'AB':
                    cal=indices('cal',b);test=indices('test',b)
                    def mat(ids,original=False):
                        return np.array([[(base[k][i] if original else stored[k,e,b,i])[c] for c in cols] for i in ids])
                    if name in ('old','retune'):
                        assert list(cols)==frozen[b]['cols']
                        model=frozen[b]['fit']
                    elif len(cols)==1:model=None
                    else:model=fit(mat(cal),y)
                    def apply(x):return predict(model,x) if model else x[:,0]
                    cut=frozen[b]['cut'] if name=='old' else float(np.sort(apply(mat(cal))[100:])[-6])
                    if name!='old':assert sum(apply(mat(cal))[100:]>cut)<=5
                    params[f'{k}-{e}-{name}-{b}']=dict(cols=cols,model=model,cut=cut)
                    s=apply(mat(test));flag=s>cut
                    area,sim=auc(s[:100],s[100:],w)
                    t=int(flag[:100].sum());f=int(flag[100:].sum())
                    stats.append([area,t,f])
                    boots.append(np.array([sim,100*(w@flag[:100]),100*(w@flag[100:])]))
                    for i,member,score,marked in zip(test,y,s,flag):
                        pred.append(dict(model=k,epoch=e,method=name,branch=b,id=i,member=member,score=score,cut=cut,flag=int(marked)))
                    if e==1 and not name.startswith('delta'):
                        scores=apply(mat(test,True))
                        baseflags[b]={i:(float(score),cut,int(score>cut)) for i,score in zip(test,scores)}
                if baseflags:
                    marks=[]
                    for i in sorted(baseflags['A']):
                        a,ac,fa=baseflags['A'][i];b,bc,fb=baseflags['B'][i]
                        marks.append([fa,fb,fa or fb,fa and fb])
                        audit.append(dict(model=k,method=name,id=i,A_score=a,A_cut=ac,A=fa,B_score=b,B_cut=bc,B=fb,either=fa or fb,both=fa and fb))
                    counts.append(dict(model=k,method=name,n=200,**dict(zip(['A','B','either','both'],np.sum(marks,axis=0)))))
                area,tp,fp=np.mean(stats,axis=0)
                sim,tpr,fpr=np.mean(boots,axis=0)
                lo,hi=ci(sim);jl,jh=ci(tpr-fpr)
                res=dict(model=k,epoch=e,method=name,auc=area,auc_lo=lo,auc_hi=hi,hits=int(tp*2),false_hits=int(fp*2),
                        recall=tp,fpr=fp,net_pp=tp-fp,net_lo=jl,net_hi=jh)
                summary.append(res)
                results[name]=(res,sim,tpr-fpr)
                if name=='old':
                    ref=oldstats[k,e]
                    for a,v in [('auc',area),('recall_pct',tp),('fpr_pct',fp)]:assert abs(v-float(ref[a]))<1e-8
                if name=='retune':assert abs(area-results['old'][0]['auc'])<1e-10
            for x,z in [('refit','retune'),('expanded','retune'),('other','retune'),('deltaP','retune'),
                        ('delta2','retune'),('delta2','deltaP'),('delta5','delta2'),('delta5','retune')]:
                u,us,un=results[x];v,vs,vn=results[z];al,ah=ci(us-vs);nl,nh=ci(un-vn)
                contrasts.append(dict(model=k,epoch=e,first=x,second=z,delta_auc=u['auc']-v['auc'],lo=al,hi=ah,
                    delta_net=u['net_pp']-v['net_pp'],net_lo=nl,net_hi=nh))
    dump('metrics.csv',summary);dump('predictions.csv',pred);dump('contrasts.csv',contrasts)
    dump('original_screen.csv',audit);dump('original_counts.csv',counts)
    (D/'fits.json').write_text(json.dumps(params,allow_nan=False),encoding='utf8')
    for r in summary:
        print(r['model'],r['epoch'],r['method'],*(round(r[c],4) for c in ('auc','auc_lo','auc_hi','recall','fpr','net_lo','net_hi')))
if __name__=='__main__':summary()
