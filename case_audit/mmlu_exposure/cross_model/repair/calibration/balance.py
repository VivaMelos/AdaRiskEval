"""Exploratory subject-level matching after the per-question analysis.
Optimize only reference bases, preserving the earlier choices and metrics.
"""
from assess import *
import assess
import choose

EXTRA_METHODS=['balanced_loo','balanced_shared']
def optimize(items,ref):
    # States hold the number correct for each reference. One candidate per item.
    keys=tuple(ref)
    target=tuple(sum(ref[k][i,-1][0] for i in items) for k in keys)
    frontier={(0,)*len(keys):(0,0,0.,())}
    for i,versions in items.items():
        local={}
        for v in versions:
            current=tuple(ref[k][i,v][0] for k in keys)
            errors=sum(ref[k][i,-1][0]!=ref[k][i,v][0] for k in keys)
            prob=sum(abs(ref[k][i,-1][1]-ref[k][i,v][1]) for k in keys)
            value=errors,int(v!=0),prob,v
            if current not in local or value<local[current]:local[current]=value
        after={}
        for state,(err,n,loss,history) in frontier.items():
            for add,(e,c,l,v) in local.items():
                count=tuple(a+b for a,b in zip(state,add))
                cost=err+e,n+c,loss+l,history+(v,)
                if count not in after or cost<after[count]:after[count]=cost
        frontier=after
    best=min(frontier,key=lambda s:(sum((a-b)**2 for a,b in zip(s,target)),frontier[s]))
    return dict(zip(items,frontier[best][-1]))
def select_subjects(candidates,base):
    results={}
    for k in KEYS+['shared']:
        ref={j:x for j,x in base.items() if j!=k}
        selected={}
        for sub in SUBS:
            group=defaultdict(list)
            for r in candidates:
                if r['subject']==sub:group[r['id']].append(r['variant'])
            assert len(group)==40
            selected.update(optimize(group,ref))
        results[k]=selected
    choices=load(D/'selection.json')
    for r in choices:
        r['balanced_loo']=results[r['model']][r['id']]
        r['balanced_shared']=results['shared'][r['id']]
    return choices

def main():
    opts=variants()
    base={k:measure(k)[0] for k in KEYS}
    choices=select_subjects(opts,base)
    write('selection_extended',choices)
    lookup={(r['id'],r['variant']):r for r in opts}
    for k in KEYS+['shared']:
        data=[]
        for r in choices:
            if r['model']!=('q25' if k=='shared' else k):continue
            v=r['balanced_shared' if k=='shared' else 'balanced_loo']
            item=lookup[r['id'],v]
            data.append(dict(id=r['id'],subject=item['subject'],variant=v,question=item['question'],
                         **dict(zip('ABCD',item['options'])),answer='ABCD'[item['gold']]))
        write('balanced_'+k,data)
        if k=='shared':
            shared={x['id']:x for x in data}
            for key in KEYS:
                for br in 'AB':
                    rows=read_csv(R/('benchmark_'+key+'_'+br+'.csv'))
                    for r in rows:
                        r['variant']=-1
                        if r['version']=='new':
                            r.update(shared[r['id']])
                    write('matched_'+key+'_'+br,rows)
    metrics,detail,contrasts=[],[],[]
    original_methods=assess.MODES
    try:
        assess.MODES=choose.MODES+EXTRA_METHODS
        for k in KEYS:
            rows,_=records(k,choices)
            stats,d=evaluate(k,rows)
            detail.extend(rows)
            metrics.extend(stats)
            contrasts.extend(d)
            for r in stats:
                if r['scope']=='all' and r['method'] in EXTRA_METHODS:
                    print(k,r['method'],*(round(r[m],3) for m in ['changed_pct','base_delta','subject_mae','discordance','conf_mae','held_delta','held_subject_mae','mixed','reduction','bias','holdout_delta']))
    finally:assess.MODES=original_methods
    for name,table in [('metrics_extended',metrics),('contrasts_extended',contrasts),('decisions_extended',detail)]:
        write(name,[{k:round(float(v),9) if isinstance(v,(float,np.floating)) else v for k,v in x.items()} for x in table])
if __name__=='__main__':main()
