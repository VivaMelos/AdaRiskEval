"""Independent checks of all encoded boundaries, losses and aggregate contrasts."""
from audit import Z,H,np,keys,load,read,pct,bank,metrics
from collections import defaultdict
import math
def near(a,b,tol=1e-8):assert abs(float(a)-float(b))<tol,(a,b)
def verify():
    old=read(H/'original.csv')
    group=read(Z/'original.csv'); screen=read(Z/'screen.csv')
    ctrl=read(Z/'controlled.csv')
    scores=read(Z/'scores.csv')
    assert len(scores)==3*1792 and len(ctrl)==3*14*6 and len(screen)==18
    for k in keys:
        result={(r['kind'],r['id'],r['tag']):r for r in scores if r['model']==k}
        tok=load(Z/(k+'_masks.json'));rows=tok['rows'];p=tok['pre']
        for j,r in enumerate(rows):
            ref=rows[j-j%4]
            assert r['widths']==ref['widths'] and r['rep']==j%4 and len(r['ids'])==r['n']+p
            b=b' '+r['text'].encode();a=b' '+ref['text'].encode()
            assert b.lower()==a.lower() and sum(r['widths'])==len(b)
            start=0
            for i,w in enumerate(r['widths']):
                assert (b[start:start+w]==a[start:start+w])==(r['ids'][p+i]==ref['ids'][p+i])
                start+=w
        count=0
        for part in ['public','controls']:
            checkpoint=load(Z/k/(part+'.json'))
            for tag,vectors in checkpoint['loss'].items():
                loss={j:sum(x)/len(x) for j,x in zip(checkpoint['indices'],vectors,strict=True)}
                count+=len(loss)
                for j in loss:
                    if j%4:continue
                    r=rows[j];u=defaultdict(list)
                    for t in range(j+1,j+4):u[rows[t]['text']].append(loss[t])
                    a=result[r['kind'],r['id'],tag]
                    avg=sum(sum(arr)/len(arr) for arr in u.values())/len(u)-loss[j]
                    near(avg,a['fixed']);near(avg,float(a['same'])+float(a['changed']))
                    near(avg*r['n']/len(r['text'].encode()),a['byte'])
        assert count==7168
        def row(g,metric):
            return next(r for r in group if r['model']==k and r['scope']==g and r['metric']==metric)
        prior=next(r for r in old if r['model']==k and r['scope']=='all')
        near(prior['extra_pct'],row('all','old')['effect_pct'])
        near(prior['byte_pct'],row('all','old_byte')['effect_pct'])
        for m in metrics:
            def gap(c):
                return sum(float(result[c,i,'base'][m]) for i in bank)/len(bank)
            near(row('all',m)['effect_pct'],pct(gap('public')-gap('matched')))
            for r in ctrl:
                if r['model']!=k or r['metric']!=m:continue
                b=r['branch']; tag=b+r['epoch'] if int(r['epoch']) else 'base'
                mean=sum((2*x['member_'+b]-1)*(float(result['public',i,tag][m])-int(r['adjusted'])*float(result['public',i,'base'][m])) for i,x in bank.items())/100
                near(r['effect_pct'],pct(mean))
            selection=next(x for x in screen if x['model']==k and x['metric']==m)
            assert int(selection['passed'])==int(selection['pre']=='0' and selection['four']==selection['twelve']=='2')
        print(k,'OK',len(rows),'boundaries checked,',count,'forward scores')
if __name__=='__main__':verify()
