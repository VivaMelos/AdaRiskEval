"""Check exact prompts, remapped predictions and scores independently."""
from build import *
from statistics import mean
def verify():
    t=load(Z/'forms.json')
    assert t==create()
    sel={x['id']:x for x in t}
    assert len(sel)==40
    for s in subjects:
        part=[r for r in t if r['subject']==s]
        assert sorted(r['rank'] for r in part if r['group']=='flag')==[1,2,3,4]
        assert len(set(r['pair'] for r in part))==4
    for name in ['flag','control','both']:
        f=read(Z/f'benchmark_{name}.csv')
        assert len(f)==len(set(x['id'] for x in f))==200
        assert sum(r['version']=='new' for r in f)==(40 if name=='both' else 20)
        for row in f:
            i=row['id']
            new=i in sel and (sel[i]['group']==name or name=='both')
            assert row['question']==(sel[i]['new'] if new else orig[i]['original'])
            assert [row[a] for a in 'ABCD']==(sel[i]['new_options'] if new else orig[i]['options'])
            assert row['answer']=='ABCD'[orig[i]['gold']]
    by_sub=[]
    for k in models:
        encoding=load(Z/(k+'_encoded.json'))
        result=load(Z/(k+'_output.json'))
        assert encoding['hash']==result['hash']==fingerprint(t)
        assert encoding['digest']==result['digest']==fingerprint(encoding['seq'])
        rec={(r['id'],r['form'],r['shift']):r for r in result['scores']}
        ref={r['id']:r['ids'] for r in load(archive(k)/'tokens.json')['samples'] if r['form']=='original'}
        assert len(rec)==len(encoding['seq'])==480
        good={}
        for r in encoding['seq']:
            i,f,h=r['id'],r['form'],r['shift']
            if f=='original' and h==0:assert ref[i]==r['ids']
            x=rec[i,f,h]
            pred=(x['logits'].index(max(x['logits']))+h)%4
            assert pred==x['pred']
            good[i,f,h]=int(pred==orig[i]['gold'])
        for label in ['primary','rotated']:
            for exclude in (0,1):
                m=next(r for r in read(Z/'metrics.csv') if r['model']==k and r['version']==label and int(r['drop_invalid_pair'])==exclude)
                for policy in ('base','flag','control','both'):
                    total=0
                    for i,x in orig.items():
                        if exclude and x['pair']==t[39]['pair']:continue
                        h=4 if label=='rotated' and i in sel else 1
                        f='new' if i in sel and policy in (sel[i]['group'],'both') else 'original'
                        total+=mean(good[i,f,j] for j in range(h))
                    assert total==float(m[policy+'_right'])
                    assert abs(100*total/int(m['n'])-float(m[policy+'_pct']))<1e-7
                assert abs(float(m['control_pct'])-float(m['flag_pct'])-float(m['excess']))<1e-7
        for s in subjects:
            for g in ('flag','control'):
                ids=[r['id'] for r in t if r['subject']==s and r['group']==g]
                a=sum(good[i,'original',0] for i in ids);b=sum(good[i,'new',0] for i in ids)
                by_sub.append(dict(model=k,subject=s,group=g,n=len(ids),correct_before=a,correct_after=b,net=b-a))
    dump(Z/'subjects.csv',by_sub)
    print('PASS: 40 fresh items, 600 anchor prompts, 1440 predictions, 3 papers, 48 accuracy totals.')
if __name__=='__main__':verify()
