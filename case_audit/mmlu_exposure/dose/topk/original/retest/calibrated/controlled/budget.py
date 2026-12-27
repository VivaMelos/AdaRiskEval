"""Exploratory coverage curves on the single-candidate bank, no tuning."""
from screen import *
def run():
    rows=read(L/'items.csv')
    results=[]
    def calc(part,take,random=False):
        q=take/40
        sel=[]
        for b in 'AB':
            for s in subjects:
                g=[r for r in part if r['branch']==b and r['subject']==s]
                assert len(g)==40
                sel+=sorted(g,key=lambda r:(-float(r['PMC4']),r['id']))[:take]
        if take==4:assert all(r['pick200']=='1' for r in sel)
        def gap(r,old):
            a,h=('original','held_original') if old else ('single','held_single')
            return int(r[a])-int(r[h])
        def effect(r):return gap(r,True)-gap(r,False)
        tp=sum(int(r['trained']) for r in sel)
        gain=sum(map(effect,sel))/4
        ref=q*sum(map(effect,part))/4
        original=sum(gap(r,True) for r in part)/4
        return dict(budget=q*100,hits=tp,false_swaps=len(sel)-tp,precision=tp*100/len(sel) if sel else 0,
                    recall=tp/2,removed=gain,random_removed=ref,initial=original,remaining=original-gain,random_remaining=original-ref)
    for e in epochs:
        for t in [0,2,4,8,12,16,20,24,28,32,36,40]:
            vals=[calc([r for r in rows if r['model']==k and r['epoch']==str(e)],t) for k in models]
            avg={key:mean(x[key] for x in vals) for key in vals[0]}
            for k,v in zip(models+['avg'],vals+[avg]):
                if t in (0,40):assert abs(v['remaining']-v['random_remaining'])<1e-8
                results.append(dict(model=k,epoch=e,**v))
    dump(L/'budget.csv',results)
if __name__=='__main__':run()
