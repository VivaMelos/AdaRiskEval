from analyze_original import *
from statistics import mean, pstdev
import heapq
def eq(a,b):assert abs(float(a)-float(b))<1.e-8,(a,b)
def runcheck():
    stats=read(O/'results.csv'); out=read(O/'scores.csv')
    assert len(out)==1776 and len(stats)==48
    ref=read(T/'features.csv')
    prev={(r['model'],r['kind'],r['id']):r for r in read(G/'scores.csv')}
    total=0
    for k in models:
        raw={(r['source'],r['id']):r for r in out if r['model']==k}
        assert len(raw)==592
        for e in (1,4):
            panel=[r for r in ref if r['model']==k and int(r['epoch'])==e and r['dose']=='0']
            assert len(panel)==200
            for name in components:
                vals=[float(x[name]) for x in panel]
                mu,sd=scales[k,e,name]
                eq(mu,mean(vals));eq(sd,pstdev(vals))
        masks=load(B/(k+'_masks.json'))['rows']
        for group in ('public','controls'):
            c=load(B/k/(group+'.json'))
            for j,v in zip(c['indices'],c['loss']['base'],strict=True):
                x=masks[j]
                if x['rep']:continue
                i=x['id'];kind=x['kind'];t=raw[kind,i]
                assert int(t['tokens'])==len(v)
                total+=len(v)
                eq(t['PPL'],-mean(v))
                eq(t['Min20'],-mean(heapq.nlargest(math.ceil(.2*len(v)),v)))
                eq(t['Case'],prev[k,kind,i]['byte_change'])
                for e in (1,4):
                    eq(t['PMC'+str(e)],mean((float(t[m])-scales[k,e,m][0])/scales[k,e,m][1] for m in components))
        for r in [r for r in stats if r['model']==k and r['scope'] in ('all','four')]:
            def avg(c):
                return mean(float(t['PMC4']) for (src,_),t in raw.items() if src==c and
                            (r['scope']=='all' or t['subject']!='moral_scenarios'))
            eq(avg(r['first'])-avg(r['second']),r['PMC'])
            eq(sum(float(r[c]) for c in ('ppl_contrib','min_contrib','case_contrib')),r['PMC'])
        for mode in ('subject','adjusted'):
            a=[float(r['diff']) for r in read(O/'controlled_format.csv') if r['mode']==mode and r['model']==k]
            eq(a[0]+a[2],a[1])
    print('PASS',total,'tokens,',len(out),'texts, both scales, 3 sources and component sums')
if __name__=='__main__':runcheck()
