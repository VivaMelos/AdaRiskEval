"""Score frozen papers and measure difficulty transfer on each excluded model."""
from lock_forms import *
from assess import summarise,forms,sel,np
def assess(k):
    lock=load(H/f'{k}_lock.json')
    manifest=load(H/'manifest.json')
    assert fingerprint(lock)==manifest['locks'][k]==load(H/f'{k}_final.json')['lock']
    assert lock==build(k)[0]
    chosen={x['id']:x['candidate'] for x in lock}
    full=responses(k,'final')
    other=responses(k)
    last=load(Z/f'{k}_output.json')['scores']
    last={(x['id'],int(x['form']=='new'),x['shift']):x for x in last}
    comp=[];details=[];papers={p:[] for p in ['flag','control','both']}
    stage={n:{} for n in ['primary','rotated','prior','uniform','uniform_rotated','judge_replay']}
    pool={(x['id'],x['candidate']):x for x in load(H/'bank.json')}
    replay=[]
    defs={x['id']:x for x in lock}
    for i,x in sorted(orig.items()):
        g=x['gold'];j=chosen.get(i,0)
        def correct(rows,num,r=0):return int(rows[i,num,r]['pred']==g)
        for p in papers:
            use=j>0 and (p=='both' or p==sel[i]['group'])
            q=pool[i,j] if use else dict(stem=x['original'],options=x['options'])
            papers[p].append(dict(id=i,subject=x['subject'],candidate=j if use else 0,
               question=q['stem'],**dict(zip('ABCD',q['options'])),answer='ABCD'[g]))
        if not j:
            a=correct(full,0)
            for s in stage:stage[s][i]=a,a
        else:
            stage['primary'][i]=correct(full,0),correct(full,j)
            stage['rotated'][i]=vector(full,i,0)[0],vector(full,i,j)[0]
            stage['prior'][i]=correct(full,0),correct(last,1)
            stage['uniform'][i]=correct(other,0),mean(correct(other,t) for t in range(1,6))
            stage['uniform_rotated'][i]=vector(other,i,0)[0],mean(vector(other,i,t)[0] for t in range(1,6))
            stage['judge_replay'][i]=correct(other,0),correct(other,j)
            gaps=[gap(other,i,t) for t in range(1,6)]
            u,v=vector(other,i,0);a,b=vector(other,i,j)
            details.append(dict(model=k,id=i,index=sel[i]['index'],pair=sel[i]['pair'],subject=x['subject'],group=sel[i]['group'],
                candidate=j,judges=defs[i]['judges'],judge_gap=defs[i]['distance'],gap=gaps[j-1],uniform_gap=mean(gaps),
                prior_gap=gap(last,i,1),improvement=mean(gaps)-gaps[j-1],old_rot=u,new_rot=a,old_prob=v,new_prob=b,
                acc_error=abs(a-u),prob_error=abs(b-v),gold='ABCD'[g],before='ABCD'[full[i,0,0]['pred']],after='ABCD'[full[i,j,0]['pred']],
                old_right=correct(full,0),new_right=correct(full,j),prior_right=correct(last,1)))
        for c in ([0,j] if j else [0]):
            for r in range(4 if j else 1):
                t=full[i,c,r]
                baseline=(other if j else last)[i,c,r]
                replay.append(dict(model=k,id=i,candidate=c,shift=r,comparison='judge' if j else 'last',
                    conflict=int(baseline['pred']!=t['pred']),max_diff=max(abs(a-b) for a,b in zip(t['logits'],baseline['logits']))))
    for p,rows in papers.items():dump(H/f'{k}_{p}.csv',rows)
    for version,z in stage.items():
        for exc in (False,True):comp.append(summarise(k,z,version,exc))
        if version in ['primary','rotated']:
            comp.append(summarise(k,z,version+'_no_moral',False,'moral_scenarios'))
    return comp,details,replay
def difficulty(details):
    output=[]
    for k in models+['mean']:
        for group in ['both','flag','control']:
            selected=[x for x in details if (k=='mean' or x['model']==k) and (group=='both' or group==x['group'])]
            for ref in ('uniform_gap','prior_gap'):
                g=np.random.default_rng(76012)
                sims=[];benefit=[]
                for sub in subjects:
                    part=[r for r in selected if r['subject']==sub]
                    diffs=np.array([mean(x[ref]-x['gap'] for x in part if x['pair']==p) for p in sorted({x['pair'] for x in part})])
                    assert len(diffs)==4
                    sims.append(g.choice(diffs,size=(10000,4),replace=True).mean(1));benefit+=list(diffs)
                lo,hi=np.quantile(np.mean(sims,0),[.025,.975])
                base=mean(x[ref] for x in selected);target=mean(x['gap'] for x in selected)
                assert abs(mean(benefit)-(base-target))<1.e-8
                output.append(dict(model=k,group=group,comparison=ref,n=len(selected),reference=base,selected=target,
                                   improvement=base-target,relative_pct=100*(1-target/base),lo=lo,hi=hi))
    return output
if __name__=='__main__':
    data=[];answers=[];checks=[]
    for k in models:
        rows,d,c=assess(k);data+=rows;answers+=d;checks+=c
        print(k,'replay differences',sum(r['conflict'] for r in c))
    q=0
    for j,r in enumerate(sorted([x for x in data if x['version']=='primary' and not x['drop_invalid_pair']],key=lambda x:x['p'])):
        q=min(1,max(q,(3-j)*r['p']));r['holm']=q
    dist=difficulty(answers)
    for name,rows in [('metrics',data),('items',answers),('checks',checks),('difficulty',dist)]:dump(H/(name+'.csv'),rows)
    for r in data:
        if not r['drop_invalid_pair'] and r['version'] in ['primary','rotated','primary_no_moral','prior','uniform']:
            print(*(r[f] if isinstance(r[f],str) else round(float(r[f]),3) for f in ('model','version','base_pct','flag_pct','control_pct','both_pct','excess','lo','hi','holm')))
    for r in dist:
        if r['group']=='both':print(r['model'],r['comparison'],*[round(float(r[f]),4) for f in ['reference','selected','relative_pct','lo','hi']])
