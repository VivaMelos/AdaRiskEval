"""Evaluate the same replacement on both members of each reciprocal comparison."""
from screen import *
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np
rows=read(L/'screen.csv')
assert len(rows)==3600
assert all(r['trained']==str(orig[r['id']]['member_'+r['branch']]) for r in rows)
assert all(orig[r['id']]['gold']==r['gold'] for r in load(H/'bank.json'))
eligible={p for p,a in pairs.items() if a[0] in pool}
order=sorted(pairs)
rng=np.random.default_rng(811736)
weights=np.zeros((10000,len(order)))
for s in subjects:
    for ok in (True,False):
        cols=[j for j,p in enumerate(order) if subject[pairs[p][0]]==s and (p in eligible)==ok]
        assert len(cols)==(4 if ok else 16)
        weights[:,cols]=rng.multinomial(len(cols),[1/len(cols)]*len(cols),size=len(weights))
assert np.all(weights.sum(axis=1)==100)
def verify(k):
    enc,seq=prompts(k)
    data=load(L/f'{k}_responses.json')
    assert data['digest']==fingerprint(seq) and data['revision']==enc['revision'] and data['model']==k
    out={};old={};checks=[]
    earlier={(r['tag'],r['id']):r['pred'] for r in load(R/f'{k}_output.json')['scores'] if r['form']=='new' and r['shift']==0}
    lock={(r['id'],r['candidate'],r['shift']):r['pred'] for r in load(H/f'{k}_final.json')['scores']}
    for t,records in data['scores'].items():
        prior={r['id']:r for r in load(archive(k)/f'{t}.json') if r['form']=='original'}
        assert len(records)==1320
        by={(x['id'],x['candidate'],x['shift']):x for x in records}
        assert set(by)=={(r['id'],r['candidate'],r['shift']) for r in seq}
        errors=[];changed=[];margins=[]
        for (i,c,s),x in by.items():
            v=x['logits']
            assert x['pred']==(v.index(max(v))+s)%4
            out[t,i,c,s]=int(x['pred']==orig[i]['gold'])
            if c==s==0:
                old[t,i]=int(prior[i]['pred']==orig[i]['gold'])
                errors.extend(abs(a-b) for a,b in zip(v,prior[i]['logits']))
                if x['pred']!=prior[i]['pred']:
                    changed.append(i)
                    margins.append(max(v)-v[prior[i]['pred']])
        checks.append(dict(model=k,tag=t,n=len(records),original_changes=len(changed),ids='|'.join(changed),
            max_gap=max(margins,default=0),max_logit_delta=max(errors),mean_logit_delta=mean(errors),
            prior_new_changes=sum(by[i,6,0]['pred']!=earlier[t,i] for i in ids) if (t,ids[0]) in earlier else '',
            prior_locked_changes=sum(by[key]['pred']!=p for key,p in lock.items()) if t=='base' else ''))
    return out,old,checks

def study(k,e,out,old):
    lock={r['id']:r['candidate'] for r in load(H/f'{k}_lock.json')}
    assert set(lock)==pool
    data={(r['id'],r['branch']):r for r in rows if r['model']==k and int(r['epoch'])==e}
    assert len(data)==400
    points=[];details=[]
    for i in ids:
        pair=orig[i]['pair']
        held,=[b for b in 'AB' if not orig[i]['member_'+b]]
        tags={b:b+str(e) for b in 'AB'}
        for b in 'AB':
            r=data[i,b]
            train=int(b!=held)
            tag,ref=tags[b],tags[held]
            high,full=int(r['pick40']),int(r['pick200'])
            def value(t,mode):
                if mode=='legacy':return (old[t,i],out[t,i,lock[i],0] if i in pool else old[t,i])
                if mode=='full':return (out[t,i,0,0],out[t,i,6,0])
                if i not in pool:return (out[t,i,0,0],out[t,i,0,0])
                if mode=='rotate':return tuple(mean(out[t,i,c,s] for s in range(4)) for c in [0,lock[i]])
                if mode=='uniform':return out[t,i,0,0],mean(out[t,i,c,0] for c in range(1,6))
                return out[t,i,0,0],out[t,i,lock[i],0]
            a,n=value(tag,'main');h,m=value(ref,'main')
            details.append(dict(**r,gold=orig[i]['gold'],base=out['base',i,0,0],original=a,held_original=h,
                   locked=lock.get(i,''),new=n if i in pool else '',held_new=m if i in pool else '',
                   single=out[tag,i,6,0],held_single=out[ref,i,6,0]))
            for mode in ('main','full','uniform','rotate','drop153','legacy'):
                if mode=='drop153' and pair==153:continue
                a,n=value(tag,mode);h,m=value(ref,mode)
                if mode=='full':policies=dict(high=full,random=.1,oracle=train*.2)
                else:
                    ok=int(i in pool)
                    policies=dict(high=high,random=.5*ok,oracle=train*ok,low=ok-high)
                for policy,w in policies.items():
                    # 2 directions per question. A matched pair accounts for 4 observations.
                    raw=w*(a-n);shift=w*(h-m);gain=raw-shift
                    assert train or abs(gain)<1e-10
                    points.append((mode,policy,pair,[w,w*train,a,h,a-raw,h-shift,raw,shift,gain,
                                  w*(1-train)*(a-n),w*train*(a-n),train*a*2,out['base',i,0,0],
                                  w*(1-train)*int(a>n),w*(1-train)*int(a<n)]))
    outmap={}
    for mode,policy,p,vec in points:
        key=(mode,policy)
        if key not in outmap:outmap[key]=np.zeros((100,len(vec)))
        outmap[key][order.index(p)]+=vec
    return outmap,details
def metrics(k,e,vals):
    summary=[]
    for (mode,policy),array in vals.items():
        n=396 if mode=='drop153' else 400
        tot=array.sum(0)
        slots,hits=tot[:2]
        assert abs(slots-(38 if n==396 else 40))<1e-6
        before,held,after,matched,drop,shift,gain,fp_drop,tp_drop,member,base=tot[2:13]*100/n
        assert abs(before-held-(member-held)/2)<1e-7
        assert abs((before-held)-(after-matched)-gain)<1e-7
        assert abs(tp_drop+fp_drop-drop)<1e-7
        diff=array[:,8]-vals[mode,'random'][:,8]
        d=dict(model=k,epoch=e,mode=mode,policy=policy,positions=n,swaps=slots,hits=hits,false_swaps=slots-hits,
               precision=100*hits/slots,recall=200*hits/n,base=base,member=member,held=held,before=before,
               after=after,matched_held=matched,initial=before-held,remaining=after-matched,drop=drop,
               reference_shift=shift,removed=gain,vs_random=diff.sum()*100/n,actual_held_drop=fp_drop,
               trained_drop=tp_drop,held_lost=tot[13],held_gained=tot[14])
        for name,col in [('precision',array[:,1]*100/slots),('initial',(array[:,2]-array[:,3])*100/n),
                         ('removed',array[:,8]*100/n),('vs_random',diff*100/n)]:
            lo,hi=np.percentile(weights@col,[2.5,97.5]) if mode=='main' else ('','')
            d[name+'_low']=lo;d[name+'_high']=hi
        summary.append({key:round(float(v),7) if isinstance(v,(float,np.floating)) else v for key,v in d.items()})
    return summary
def contrasts(k,e,vals):
    def effect(mode,policy='high'):return vals[mode,policy][:,8]/4
    for name,v in [
        ('ranking',effect('main')-effect('main','random')),
        ('candidate_choice',effect('main')-effect('uniform')),
        ('rotated_ranking',effect('rotate')-effect('rotate','random')),
        ('rotated_removed',effect('rotate')),
        ('position_sensitivity',effect('main')-effect('rotate'))]:
        lo,hi=np.percentile(weights@v,[2.5,97.5])
        yield dict(model=k,epoch=e,contrast=name,estimate=v.sum(),low=lo,high=hi)
def main():
    allvals={};summary=[];details=[];checks=[]
    for k in models:
        out,old,audit=verify(k)
        checks.extend(audit)
        for e in epochs:
            vals,items=study(k,e,out,old)
            allvals[k,e]=vals;details.extend(items)
            summary.extend(metrics(k,e,vals))
    for e in epochs:
        avg={key:sum(allvals[k,e][key] for k in models)/len(models) for key in allvals[models[0],e]}
        allvals['avg',e]=avg
        summary.extend(metrics('avg',e,avg))
    dump(L/'contrasts.csv',[r for (k,e),v in allvals.items() for r in contrasts(k,e,v)])
    dump(L/'metrics.csv',summary);dump(L/'audit.csv',checks);dump(L/'items.csv',details)
    for r in summary:
        if (r['mode'] in ('main','full') and r['policy']=='high') or (r['model']=='avg' and r['epoch']==12):
            print(*(r[key] for key in 'model epoch mode policy hits before held after matched_held removed vs_random'.split()))
if __name__=='__main__':main()
