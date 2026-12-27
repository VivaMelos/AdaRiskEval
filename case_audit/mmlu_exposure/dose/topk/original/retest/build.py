from choose import *
from statistics import NormalDist
def create():
    prior=load(M/'cross_model/repair/forms.json')
    seen={x['original'].strip().casefold() for x in items.values()}|{r['new'].strip().casefold() for r in prior}
    fields=[line.split('|') for line in (Z/'questions.txt').read_text(encoding='utf8').splitlines()]
    assert [int(row[0]) for row in fields]==list(range(40))
    selections=select()
    assert [r['id'] for r in read(Z/'selection.csv')]==[r['id'] for r in selections]
    built=[]
    for r,(_,topic,q,*opts) in zip(selections,fields,strict=True):
        x=orig[r['id']];g=x['gold'];n=r['index']
        if x['subject']=='moral_scenarios':
            second,answer=opts
            q=('Under ordinary moral standards in the United States in 2020, did I do something clearly wrong in each of the two situations? Judge them in order. Scenario 1: '+q+' Scenario 2: '+second)
            options=x['options']
            assert answer==''.join(j[0] for j in options[g].split(', '))
        else:
            correct=opts.pop(0);random.Random(85172+n).shuffle(opts)
            opts.insert(g,correct);options=opts
        assert len(set(options))==4 and q.strip().casefold() not in seen
        seen.add(q.strip().casefold())
        built.append(dict(**r,topic=topic,new=q,new_options=options,gold=g,original=x['original'],options=x['options']))
    N=NormalDist()
    assert round((N.inv_cdf(.995)/N.inv_cdf(.975)-1)*100)==31
    assert round((N.cdf(1.5)-N.cdf(.5))/(1-N.cdf(.5)),2)==.78
    assert round(.6+.3-.6*.3,2)==.72 and 8**2+15**2==17**2
    return built
if __name__=='__main__':
    a=create();save(Z/'forms.json',a)
    dump(Z/'questions.csv',[dict(index=x['index'],id=x['id'],subject=x['subject'],pair=x['pair'],group=x['group'],
       topic=x['topic'],original=x['original'],original_options=json.dumps(x['options'],ensure_ascii=False),new=x['new'],
       **dict(zip('ABCD',x['new_options'])),answer='ABCD'[x['gold']]) for x in a])
    print('frozen',len(a),fingerprint(a))
