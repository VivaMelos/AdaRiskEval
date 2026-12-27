"""Reconstruct dose membership, status tables and aggregate effects independently."""
from plan import *
from statistics import mean
allrows=read(D/'items.csv')
curves=read(D/'curve.csv')
summary=read(D/'summary.csv')
checks=read(D/'placebo.csv')
assert (len(allrows),len(curves),len(summary),len(checks))==(9600,192,24,24)
def approx(a,b):
    assert math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1e-8),(a,b)
count=0
check_weights=any(D.glob("*/p*_e*.safetensors"))
if not check_weights:
    print("Skipping local adapter file sizes. Verifying training order and scores from archives.")
for k in models:
    done=load(D/k/'validation.json')
    assert done['corr']>.97
    # Recover both historical anchors directly from the original random-mask chunks.
    source=M/'case_sweep'
    t=load(source/(k+'_tokens.json'))
    q=load(archive(k)/'bank.json')
    assert t['bank']==fingerprint(q) and t['digest']==fingerprint(t['rows'])
    ends={}
    for path in sorted((source/k).glob('chunk*.json')):
        if path.stem=='chunk00':continue
        chunk=load(path)
        assert chunk['digest']==t['digest']
        for j,idx in enumerate(chunk['ids']):
            form=t['rows'][idx]
            i=q[form['i']]['id']
            if form['form']!='r50' or i not in A:continue
            for tag in ['A1','B1','A4','B4']:
                ends.setdefault((tag,i),[]).append((chunk['scores'][tag][j],form['n']))
    assert len(ends)==800 and all(len(x)==5 for x in ends.values())
    for tag in ['A1','B1','A4','B4']:
        raw={r['id']:r['nll'] for r in load(archive(k)/(tag+'.json')) if r['form']=='original'}
        lengths={x['id']:x['tokens'] for x in q}
        for row in allrows:
            if row['model']!=k or row['epoch']!=tag[1:] or row['dose']!=('100' if tag[0]=='A' else '0'):continue
            i=row['id']
            approx(row['token'],mean(v for v,n in ends[tag,i])-raw[i])
            approx(row['byte'],(mean(n*v for v,n in ends[tag,i])-raw[i]*lengths[i])/len(items[i]['original'].encode()))
    prev=set()
    for p in rates+[None]:
        if p in [0,100]:
            hist=load(archive(k)/('A_history.json' if p else 'B_history.json'))
        else:
            hist=load(D/k/f'p{p or 0}_history.json')
            for e in (1,4):
                f=D/k/f'p{p or 0}_e{e}.safetensors'
                if check_weights:
                    assert f.stat().st_size>10000
                rec=load(D/k/f'p{p or 0}_e{e}.json')
                assert rec['order_hash']==fingerprint(hist[e-1]['ids'])
                for i,x in rec['scores'].items():
                    assert len(x['reps'])==5 and all(0<a<100 and b>0 for a,b in x['reps'].values())
                if p is not None:
                    for r in allrows:
                        if r['model']==k and int(r['epoch'])==e and int(r['dose'])==p:
                            i=r['id'];x=rec['scores'][i]
                            approx(r['byte'],mean(a*b-x['nll']*x['n'] for a,b in x['reps'].values())/len(items[i]['original'].encode()))
                            approx(r['accuracy'],x['logits'].index(max(x['logits']))==items[i]['gold'])
        for h in hist[:4]:
            train=h['ids']
            assert len(train)==len(set(train))==200 and {items[i]['pair'] for i in train}==set(range(200))
            test=set(A)&set(train)
            for s in subjects:
                assert sum(items[i]['subject']==s for i in test)==(p or 0)*2//5
            count+=1
        if p is not None:
            assert prev<=test;prev=test
        else:
            assert set(hist[0]['ids'])==set(B)
            assert hist[0]['ids']!=load(archive(k)/'B_history.json')[0]['ids']
    for e in (1,4):
        base=[r for r in allrows if r['model']==k and int(r['epoch'])==e]
        state={}
        for p in rates:
            sample=[r for r in base if int(r['dose'])==p]
            assert len(sample)==200 and {r['id'] for r in sample}==set(A)
            assert sum(int(r['member']) for r in sample)==p*2
            state[p]=sample
        for r in summary:
            if r['model']!=k or int(r['epoch'])!=e:continue
            m=r['metric']
            c=[t for t in curves if t['model']==k and int(t['epoch'])==e and t['metric']==m]
            assert [int(t['dose']) for t in c]==rates
            lastfail=0
            for j,(t,p) in enumerate(zip(c,rates)):
                avg=mean(float(x[m]) for x in state[p])
                diff=avg-mean(float(x[m]) for x in state[0])
                approx(t['mean'],avg);approx(t['effect'],100*(diff if m=='accuracy' else math.expm1(diff)))
                assert float(t['lo'])<=float(t['effect'])<=float(t['hi'])
                if float(t['lo'])<=0:lastfail=j
            assert r['start']==(str(rates[lastfail+1]) if lastfail<7 else '')
assert count==108
print('Verified all 108 epochs, 9600 item rows, 192 contrasts, 24 start points.')
