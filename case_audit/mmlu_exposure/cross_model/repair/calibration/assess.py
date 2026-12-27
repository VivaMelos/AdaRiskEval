"""Evaluate frozen choices on held-out bases and the two archived complementary runs."""
from choose import *
from evaluate_repair import weights,SUBS
from common import fingerprint
import numpy as np

def records(key,choices):
    scores,checks={},[]
    data=variants()+[dict(id=x['id'],variant=-1,question=x['original'],options=x['options']) for x in make()]
    assert load(D/(key+'_output.json'))['forms_hash']==fingerprint(data)
    for tag in ('base','A12','B12'):
        scores[tag],rep=measure(key,tag)
        checks.extend(rep)
    rows=[]
    table={r['id']:r for r in choices if r['model']==key}
    for x in read_csv(R/'decisions.csv'):
        if x['model']!=key:continue
        i=x['id']
        old=scores['base'][i,-1]
        adapt=scores[x['branch']+'12']
        assert old[0]==int(x['base_orig']) and adapt[i,-1][0]==int(x['original'])
        assert scores['base'][i,0][0]==int(x['base_new']) and adapt[i,0][0]==int(x['new'])
        row=dict(model=key,branch=x['branch'],id=i,pair=int(x['pair']),subject=x['subject'],
                 member=int(x['member']),flag=int(x['PCQ']),excluded=int(x['excluded']),
                 base_old=old[0],confidence_old=old[1],orig=adapt[i,-1][0])
        for method in MODES:
            v=table[i][method]
            base=scores['base'][i,v]
            row['v_'+method]=v
            row['b_'+method],row['q_'+method]=base
            row['new_'+method]=adapt[i,v][0]
            row['final_'+method]=row['new_'+method] if row['flag'] else row['orig']
        rows.append(row)
    assert len(rows)==400
    return rows,checks

def evaluate(key,rows):
    w=weights(rows)
    def vec(k):return np.array([r[k] for r in rows],float)
    orig=vec('orig')
    tr=vec('member')
    flag=vec('flag')
    base=vec('base_old')
    ci=lambda v:np.percentile(v,[2.5,97.5])
    masks={'all':np.ones(len(rows),bool),'exclude11':vec('excluded')==0}
    for s in SUBS:masks[s]=np.array([x['subject']==s for x in rows])
    for br in 'AB':masks[br]=np.array([x['branch']==br for x in rows])
    summary=[]
    curves={}
    for method in MODES:
        b=vec('b_'+method)
        q=abs(vec('confidence_old')-vec('q_'+method))
        y=vec('final_'+method)
        new=vec('new_'+method)
        for scope,mask in masks.items():
            a=mask&(tr==1)
            h=mask&(tr==0)
            assert a.sum()==h.sum()
            def pct(v,m=mask):return float(np.mean(v[m]))*100
            def gap(v):return pct(v,a)-pct(v,h)
            def macro(v):
                return float(np.mean([abs(pct(v,masks[s]&mask)) for s in SUBS if np.any(masks[s]&mask)]))
            rec=dict(model=key,scope=scope,method=method,n=int(a.sum()),swaps=int(flag[mask].sum()),
                     changed_pct=pct(vec('v_'+method)!=0),base_old=pct(base),base_new=pct(b),
                     base_delta=pct(b-base),subject_mae=macro(b-base),discordance=pct(abs(b-base)),conf_mae=pct(q),
                     base_flag_delta=pct(b-base,mask&(flag==1)) if flag[mask].sum() else '',
                     held_new=pct(new,h),held_delta=pct(new-orig,h),
                     held_subject_mae=float(np.mean([abs(pct(new-orig,masks[s]&h)) for s in SUBS if np.any(masks[s]&h)])),
                     original_mixed=pct(orig),original_gap=gap(orig),original_held=pct(orig,h),
                     trained=pct(y,a),holdout=pct(y,h),mixed=pct(y),gap=gap(y),reduction=gap(orig)-gap(y),
                     holdout_delta=pct(y-orig,h),bias=pct(y)-pct(orig,h))
            summary.append(rec)
        sub=np.stack([np.abs(w@((b-base)*masks[s]))*100/80 for s in SUBS])
        curves[method]=dict(subject_mae=sub.mean(axis=0),discordance=(w@abs(b-base))/4,
                            reduction=w@((orig-y)*(2*tr-1))/2,
                            bias=w@(y-2*(1-tr)*orig)/4,holdout_delta=w@((y-orig)*(1-tr))/2)
    tab={r['method']:r for r in summary if r['scope']=='all'}
    changes=[]
    for method in MODES:
        for metric,boot in curves[method].items():
            lo,hi=ci(boot)
            dl,dh=ci(boot-curves['prior'][metric])
            changes.append(dict(model=key,method=method,metric=metric,value=tab[method][metric],lo=lo,hi=hi,
                           delta=tab[method][metric]-tab['prior'][metric],delta_lo=dl,delta_hi=dh))
    return summary,changes

def export(key,rows):
    candidates={(x['id'],x['variant']):x for x in variants()}
    originals={x['id']:x for x in make()}
    for br in 'AB':
        output=[]
        for r in rows:
            if r['branch']!=br:continue
            i=r['id']
            v=r['v_loo'] if r['flag'] else -1
            item=candidates[i,v] if v!=-1 else originals[i]
            output.append(dict(id=i,subject=r['subject'],version='new' if v!=-1 else 'original',variant=v,
                               question=item['question'] if v!=-1 else item['original'],
                               **dict(zip('ABCD',item['options'])),answer='ABCD'[item['gold']]))
        write('benchmark_'+key+'_'+br,output)

def main():
    choices=load(D/'selection.json')
    allrows,summary,changes,replay=[],[],[],[]
    for key in KEYS:
        r,c=records(key,choices)
        s,d=evaluate(key,r)
        export(key,r)
        allrows.extend(r)
        replay.extend(c)
        summary.extend(s)
        changes.extend(d)
        for x in s:
            if x['scope']=='all':
                print(key,x['method'],*(round(x[k],3) for k in ['changed_pct','base_delta','subject_mae','discordance','conf_mae','held_delta','held_subject_mae','mixed','reduction','bias','holdout_delta']))
    for name,table in [('metrics',summary),('contrasts',changes),('decisions',allrows),('replay',replay)]:
        write(name,[{k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in x.items()} for x in table])
if __name__=='__main__':main()
