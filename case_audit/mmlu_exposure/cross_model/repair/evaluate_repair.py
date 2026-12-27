"""Fixed intervention probabilities. Cluster the two directions and both items of a pair."""
from forms import *
import numpy as np
import sys
sys.path.insert(0,str(M))
from common import fingerprint
from collections import Counter
EXTRA={'MMLU/high_school_statistics/23','MMLU/high_school_statistics/181','MMLU/high_school_geography/3'}
SUBS=['conceptual_physics','formal_logic','high_school_geography','high_school_statistics','moral_scenarios']
def records(key):
    forms=load(OUT/'forms.json')
    assert forms==make()
    bank={x['id']:x for x in load(archive(key)/'bank.json') if x['split']=='test'}
    raw=load(OUT/(key+'_output.json'))
    assert raw['forms_hash']==fingerprint(forms)
    probs={(r['branch'],r['id'],r['method']):r for r in read_csv(C/'predictions.csv')
           if r['model']==key and r['mode']==('local' if key=='q25' else 'transfer') and r['method'] in ('PC','PCQ')}
    assert len(probs)==800
    scores={}
    for r in raw['scores']:
        idx=r['tag'],r['id'],r['form'],r['shift']
        assert idx not in scores and r['pred']==(int(np.argmax(r['logits']))+r['shift'])%4
        scores[idx]=r['pred']
    assert len(scores)==3000
    tags=['base','A12','B12']
    orig={t:{r['id']:r['pred'] for r in load(archive(key)/(t+'.json')) if r['form']=='original'} for t in tags}
    repeats=[]
    for t in tags:
        delta=[i for i in bank if scores[t,i,'original',0]!=orig[t][i]]
        assert sorted(raw['checks'][t]['conflicts'])==sorted(delta)
        repeats.append(dict(model=key,tag=t,anchors=len(bank),changes=len(delta),ids=' '.join(delta)))
    rows=[]
    for x in forms:
        i=x['id']
        b=bank[i]
        g=b['gold']
        assert all(x[k]==b[k] for k in ['id','pair','subject','gold','options','original'])
        for br in 'AB':
            t=br+'12'
            member=b['member_'+br]
            assert b['member_A']+b['member_B']==1
            row=dict(model=key,branch=br,id=i,subject=x['subject'],pair=x['pair'],origin=x['origin'],
                     excluded=1 if x['suspect'] else 2 if i in EXTRA else 0,member=member,gold=g,
                     original_pred=orig[t][i],original=int(orig[t][i]==g),anchor=int(scores[t,i,'original',0]==g),
                     base_orig=int(orig['base'][i]==g),base_new=int(scores['base',i,'new',0]==g))
            for j in range(4):row['pred'+str(j)]=scores[t,i,'new',j]
            row['new']=int(row['pred0']==g)
            row['balanced']=sum(row['pred'+str(j)]==g for j in range(4))/4
            for m in ['PC','PCQ']:
                p=probs[br,i,m]
                assert int(p['member'])==member and int(p['flag'])==(float(p['score'])>float(p['threshold']))
                row[m]=int(p['flag'])
                row[m+'_top']=int(p['top'])
            rows.append(row)
    for br in 'AB':
        for s in SUBS:
            sub=[r for r in rows if r['branch']==br and r['subject']==s]
            assert len(sub)==40 and sum(r['member'] for r in sub)==20
            for r in sub:
                r['random']=sum(x['PCQ'] for x in sub)/40
                same=[x for x in sub if x['original']==r['original']]
                r['matched']=sum(x['PCQ'] for x in same)/len(same)
    for r in rows:r['repaired']=r['new'] if r['PCQ'] else r['original']
    return rows,repeats

def weights(rows):
    rng=np.random.default_rng(472281)
    w={}
    for sub in SUBS:
        ids=sorted(set(x['pair'] for x in rows if x['subject']==sub))
        assert len(ids)==20 and not set(ids)&w.keys()
        b=rng.multinomial(20,[.05]*20,size=5000)
        w.update(dict(zip(ids,b.T)))
    assert Counter(x['pair'] for x in rows)==Counter({i:4 for i in w})
    return np.column_stack([w[x['pair']] for x in rows]).astype(float)

def analyze(key,rows):
    def v(k):return np.array([x[k] for x in rows],float)
    member=v('member')
    orig,new=v('original'),v('new')
    masks={'all':np.ones(len(rows),bool),'exclude8':v('excluded')!=1,'exclude11':v('excluded')==0}
    for s in SUBS:masks[s]=np.array([x['subject']==s for x in rows])
    for g in ['prior','added']:masks[g]=np.array([x['origin']==g for x in rows])
    for b in 'AB':masks[b]=np.array([x['branch']==b for x in rows])
    policies={'original':0*member,'PCQ':v('PCQ'),'random':v('random'),'PC':v('PC'),
              'PCQ_top':v('PCQ_top'),'PC_top':v('PC_top'),'all_new':np.ones(len(rows)),
              'oracle':member,'PCQ_rotated':v('PCQ'),'matched':v('matched')}
    full=weights(rows)
    summary=[]
    controls=[]
    boots={}
    for name,mask in masks.items():
        a=mask&(member==1)
        b=mask&(member==0)
        assert a.sum()==b.sum()
        def pct(x,m):return 100*x[m].mean()
        def gap(x):return pct(x,a)-pct(x,b)
        if name=='all':
            weights_gap=100*full*(a-b.astype(float))/a.sum()
            weights_mix=100*full/len(rows)
        for method,pick in policies.items():
            y=orig+pick*((v('balanced') if method=='PCQ_rotated' else new)-orig)
            cut=gap(orig)-gap(y)
            h=pct(y,b)
            rec=dict(model=key,scope=name,method=method,n=int(a.sum()),swaps=round(pick[mask].sum(),6),
                     hits=round(pick[a].sum(),6),false_alarms=round(pick[b].sum(),6),
                     trained=pct(y,a),holdout=h,mixed=pct(y,mask),gap=gap(y),reduction=cut,
                     bias=pct(y,mask)-pct(orig,b),holdout_change=h-pct(orig,b),lo='',hi='',bias_lo='',bias_hi='')
            if name=='all':
                boots[method]=weights_gap@(orig-y)
                rec['lo'],rec['hi']=np.percentile(boots[method],[2.5,97.5])
                rec['bias_lo'],rec['bias_hi']=np.percentile(weights_mix@(y-2*(1-member)*orig),[2.5,97.5])
            summary.append(rec)
        if name in ('A','B'):continue
        chosen={r['id'] for r in rows if r['PCQ']}
        for group,sub in [('all',mask),('union',mask&np.array([r['id'] in chosen for r in rows]))]:
            if not sub.any():continue
            u=sub&(member==1)
            z=sub&(member==0)
            assert u.sum()==z.sum()
            controls.append(dict(model=key,scope=name,group=group,n=int(u.sum()),
                 base_orig=pct(v('base_orig'),z),base_new=pct(v('base_new'),z),
                 trained_orig=pct(orig,u),trained_new=pct(new,u),holdout_orig=pct(orig,z),holdout_new=pct(new,z),
                 new_gap=pct(new,u)-pct(new,z)))
    contrasts=[]
    for l,r in [('PCQ','random'),('PCQ','matched'),('PCQ','PC'),('PCQ_top','PC_top'),('PCQ_rotated','PCQ')]:
        lo,hi=np.percentile(boots[l]-boots[r],[2.5,97.5])
        def val(m):return next(x['reduction'] for x in summary if x['method']==m and x['scope']=='all')
        contrasts.append(dict(model=key,first=l,second=r,delta=val(l)-val(r),lo=lo,hi=hi))
    return summary,controls,contrasts

def main():
    allrows,summary,controls,contrasts,replay=[],[],[],[],[]
    for key in KEYS:
        rows,checks=records(key)
        s,c,d=analyze(key,rows)
        allrows.extend(rows)
        summary.extend(s)
        controls.extend(c)
        contrasts.extend(d)
        replay.extend(checks)
        for x in s:
            if x['scope']=='all':print(key,x['method'],*(round(x[k],3) for k in ['swaps','hits','trained','holdout','mixed','gap','reduction','lo','hi','bias']))
        print('contrasts',[(x['first'],x['second'],*(round(x[k],3) for k in ('delta','lo','hi'))) for x in d])
    for name,table in [('decisions',allrows),('summary',summary),('controls',controls),('contrasts',contrasts),('replay',replay)]:
        write_csv(name,[{k:round(float(v),8) if isinstance(v,(np.floating,float)) else v for k,v in x.items()} for x in table])
    forms={x['id']:x for x in make()}
    for key in KEYS:
        for br in 'AB':
            export=[]
            for x in allrows:
                if (x['model'],x['branch'])!=(key,br):continue
                q=forms[x['id']]
                version='new' if x['PCQ'] else 'original'
                options=q['new_options' if x['PCQ'] else 'options']
                export.append(dict(id=x['id'],subject=x['subject'],version=version,question=q[version],
                               **dict(zip('ABCD',options)),answer='ABCD'[q['gold']]))
            write_csv('benchmark_'+key+'_'+br,export)
if __name__=='__main__':main()
