from pathlib import Path
import sys,random,csv,json
Z=Path(__file__).resolve().parent
O=Z.parent
sys.path.insert(0,str(O.parents[1]))
from plan import M,items,models,subjects,load,read,dump,archive,fingerprint,save
orig={i:x for i,x in items.items() if x['split']=='test'}
def select():
    scores={(r['model'],r['id']):float(r['PMC4']) for r in read(O/'scores.csv') if r['source']=='public'}
    assert len(scores)==600 and len(orig)==200
    info={}
    for s in subjects:
        sub=[i for i in orig if orig[i]['subject']==s]
        mean=lambda i:sum(scores[k,i] for k in models)/3
        ordered=sorted(sub,key=lambda i:(-mean(i),i))
        used=set()
        for i in ordered:
            pair=orig[i]['pair']
            if pair in used:continue
            used.add(pair)
            ctrl,=[j for j in sub if orig[j]['pair']==pair and j!=i]
            assert orig[i]['gold']==orig[ctrl]['gold']
            for j,group in [(i,'flag'),(ctrl,'control')]:
                info[j]=dict(id=j,subject=s,pair=pair,group=group,rank=ordered.index(j)+1,PMC=mean(j),
                    **{k:scores[k,j] for k in models})
            if len(used)==4:break
    ids=sorted(info);random.Random(65310).shuffle(ids)
    assert len(ids)==40
    return [dict(index=n,**info[i]) for n,i in enumerate(ids)]
if __name__=='__main__':
    rows=select()
    dump(Z/'selection.csv',rows)
    blind=[dict(index=r['index'],subject=r['subject'],**{k:orig[r['id']][k] for k in ['original','options','gold']}) for r in rows]
    save(Z/'blind.json',blind)
    print(len(rows),'questions',fingerprint(rows))
