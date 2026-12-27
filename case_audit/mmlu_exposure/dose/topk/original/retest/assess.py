"""Compare fixed benchmarks and the excess loss over matched replacement."""
from build import *
import numpy as np
from collections import Counter
forms=load(Z/'forms.json'); assert forms==create()
sel={r['id']:r for r in forms}
bad=sel[forms[39]['id']]['pair']
def permutation(v):
    # enumerate sign patterns on nonzero pairs exactly; zero terms cancel
    v=v[v!=0]
    draws=np.array([0.])
    for value in v:draws=np.r_[draws+value,draws-value]
    return np.mean(abs(draws)>=abs(v.sum())-1.e-10)
def summarise(k,z,version,exclude,omit=None):
    idx=[r for r in forms if r['subject']!=omit and (not exclude or r['pair']!=bad)]
    ids=[i for i,r in orig.items() if r['subject']!=omit and (not exclude or r['pair']!=bad)]
    assert len(ids)==(160 if omit else 198 if exclude else 200)
    n=len(ids)
    p=sorted(set(r['pair'] for r in idx))
    def group(label):
        return [next(r['id'] for r in idx if r['pair']==j and r['group']==label) for j in p]
    high,ctrl=group('flag'),group('control')
    assert len(set(high+ctrl))==len(idx)
    count=len(high)
    base=sum(z[i][0] for i in ids)
    def scores(sub,which):return np.array([z[i][which] for i in sub])
    a,b=scores(high,0),scores(high,1)
    c,d=scores(ctrl,0),scores(ctrl,1)
    dh=a-b;dc=c-d;net=dh-dc
    g=np.random.default_rng(90637)
    blocks=[]
    for s in subjects:
        if s==omit:continue
        slab=[j for j,i in enumerate(high) if orig[i]['subject']==s]
        blocks.append(g.choice(slab,size=(10000,len(slab)),replace=True))
    ix=np.concatenate(blocks,axis=1)
    def ci(v):return np.quantile(v[ix].sum(1)*100/n,[.025,.975])
    ll,ul=ci(net);hla,hua=ci(dh);cla,cua=ci(dc)
    stats=dict(model=k,version=version,drop_invalid_pair=int(exclude),n=n,pairs=count,base_right=base,
        flag_right=base-dh.sum(),control_right=base-dc.sum(),both_right=base-dh.sum()-dc.sum(),
        base_pct=100*base/n,flag_pct=100*(base-dh.sum())/n,control_pct=100*(base-dc.sum())/n,both_pct=100*(base-dh.sum()-dc.sum())/n,
        flag_loss=100*dh.sum()/n,flag_lo=hla,flag_hi=hua,control_loss=100*dc.sum()/n,control_lo=cla,control_hi=cua,
        excess=100*net.sum()/n,lo=ll,hi=ul,p=permutation(net),holm='',
        flag_old=a.sum(),flag_new=b.sum(),control_old=c.sum(),control_new=d.sum(),
        flag_lost=int((dh>0).sum()),flag_gained=int((dh<0).sum()),control_lost=int((dc>0).sum()),control_gained=int((dc<0).sum()))
    return stats
def compare():
    allmetrics=[];details=[];qsets=[];rot=[];standards=[]
    for k in models:
        encoded=load(Z/(k+'_encoded.json'));out=load(Z/(k+'_output.json'))
        assert out['hash']==fingerprint(forms) and out['digest']==fingerprint(encoded['seq'])
        assert out['checks']['n']==200 and out['revision']==load(archive(k)/'run.json')['revision']
        score={(x['id'],x['form'],x['shift']):x['pred'] for x in out['scores']}
        assert len(score)==480
        legacy=load(M/'cross_model/repair'/(k+'_output.json'))
        old={(x['id'],x['shift']):x['pred'] for x in legacy['scores'] if x['form']=='new' and x['tag']=='base'}
        prediction={v:{} for v in ['primary','rotated','previous']}
        for i,x in sorted(orig.items()):
            r=sel.get(i)
            n=4 if r else 1
            a=[score[i,'original',j] for j in range(n)]
            b=[score[i,'new',j] for j in range(n)] if r else a
            y=x['gold']
            for j,(before,after) in enumerate(zip(a,b)):
                rot.append(dict(model=k,id=i,group=r['group'] if r else 'unchanged',shift=j,gold='ABCD'[y],
                     original_pred='ABCD'[before],new_pred='ABCD'[after],orig_correct=int(before==y),new_correct=int(after==y)))
            prediction['primary'][i]=(int(a[0]==y),int(b[0]==y))
            prediction['rotated'][i]=(a.count(y)/n,b.count(y)/n)
            prediction['previous'][i]=(int(a[0]==y),int(old[i,0]==y) if r else int(a[0]==y))
            if r:
                details.append(dict(model=k,index=r['index'],id=i,subject=x['subject'],pair=r['pair'],group=r['group'],topic=r['topic'],
                      score=r['PMC'],gold='ABCD'[y],original_pred='ABCD'[a[0]],new_pred='ABCD'[b[0]],
                      original=int(a[0]==y),new=int(b[0]==y),loss=int(a[0]==y)-int(b[0]==y),rotated_original=a.count(y)/4,rotated_new=b.count(y)/4))
        for version,z in prediction.items():
            for exclude in (False,True):allmetrics.append(summarise(k,z,version,exclude))
            for s in subjects:
                qsets.append(dict(omitted=s,**summarise(k,z,version,False,s)))
        anchor={r['id']:r['pred'] for r in load(archive(k)/'base.json') if r['form']=='original'}
        replay={i:(int(anchor[i]==x['gold']),prediction['primary'][i][1] if i in sel else int(anchor[i]==x['gold'])) for i,x in orig.items()}
        standards.append(summarise(k,replay,'archived',False))
        print(k,out['checks'])
    for j,r in enumerate(sorted([x for x in allmetrics if x['version']=='primary' and x['drop_invalid_pair']==0],key=lambda x:x['p'])):
        q=0 if j==0 else q
        q=min(1,max(q,(3-j)*r['p']));r['holm']=q
    dump(Z/'metrics.csv',allmetrics);dump(Z/'changed.csv',details);dump(Z/'predictions.csv',rot)
    dump(Z/'omit.csv',qsets);dump(Z/'archived.csv',standards)
    for policy in ('flag','control','both'):
        paper=[]
        for i,x in sorted(orig.items()):
            r=sel.get(i);used=r and (r['group']==policy or policy=='both')
            options=r['new_options'] if used else x['options']
            paper.append(dict(id=i,subject=x['subject'],question=r['new'] if used else x['original'],
                             **dict(zip('ABCD',options)),answer='ABCD'[x['gold']],version='new' if used else 'original'))
        dump(Z/('benchmark_'+policy+'.csv'),paper)
    for r in allmetrics:
        print(*(r[c] if isinstance(r[c],str) else round(float(r[c]),3) for c in
              ['model','version','drop_invalid_pair','base_pct','flag_pct','control_pct','excess','lo','hi','p','holm','flag_old','flag_new','control_old','control_new','flag_lost','flag_gained','control_lost','control_gained']))
if __name__=='__main__':compare()
