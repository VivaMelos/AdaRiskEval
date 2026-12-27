"""Exploratory surface-feature sensitivity check on the four shared subjects."""
from analyze_original import *
from collections import Counter
texts={}
for r in read(M/'cross_model/repair/forms.csv'):
    texts['public',r['id']]=r['original'];texts['matched',r['id']]=r['new']
for r in load(M.parent/'calibration/generated.json'):
    if r['source']=='MMLU':texts['pure',r['id']]=r['text']
subs=[s for s in subjects if s!='moral_scenarios']
def attributes(t):
    return dict(chars=len(t),uppercase=sum(ch.isascii() and ch.isupper() for ch in t),digits=sum(ch.isdigit() for ch in t),
        edge_space=int(t!=t.strip()),newline=int('\n' in t),non_ascii=int(not t.isascii()),question=int(t.rstrip().endswith('?')),
        formula=int('which of the following' in t.lower()))
def regression(k):
    rows=[x for x in read(O/'scores.csv') if x['model']==k and x['subject'] in subs]
    # Keep original task pairs, linked replacements, and template groups intact.
    group=[(x['subject'],x['source']=='pure',int(x['cluster'])) for x in rows]
    keys=sorted(set(group)); assert len(keys)==112
    X=[];w=[];y=[]
    for x in rows:
        t=texts[x['source'],x['id']];a=attributes(t)
        X.append([float(x['subject']==s) for s in subs]+[float(x['source']==s) for s in ('public','matched')]+
             [math.log(int(x['tokens'])),math.log1p(a['uppercase']),math.log1p(a['digits']),a['edge_space'],a['newline'],
              a['non_ascii'],a['question'],a['formula']])
        w.append(1/48 if x['source']=='pure' else 1/40)
        y.append(float(x['PMC4']))
    X=np.asarray(X);y=np.asarray(y);w=np.asarray(w)
    assert np.linalg.matrix_rank(X)==X.shape[1]
    g=np.random.default_rng(61024)
    boot=np.zeros((5001,len(keys)));boot[0]=1
    for s in subs:
        for pure in [False,True]:
            ix=[j for j,q in enumerate(keys) if q[:2]==(s,pure)]
            boot[1:,ix]=g.multinomial(len(ix),[1/len(ix)]*len(ix),size=5000)
    out=[]
    for mode,X1 in [('subject',X[:,:6]),('adjusted',X)]:
        sufficient=[]
        for key in keys:
            ix=[j for j,q in enumerate(group) if q==key]
            sufficient.append((X1[ix].T*w[ix]) @ np.column_stack([X1[ix],y[ix]]))
        data=(boot@np.array(sufficient).reshape(len(keys),-1)).reshape(len(boot),len(X1[0]),-1)
        coef=(np.linalg.pinv(data[:,:,:-1],hermitian=True)@data[:,:,-1:])[:,4:6,0]
        for c1,c2,diff in [('public','matched',coef[:,0]-coef[:,1]),('public','pure',coef[:,0]),('matched','pure',coef[:,1])]:
            lo,hi=np.quantile(diff[1:],[.025,.975])
            out.append(dict(model=k,mode=mode,first=c1,second=c2,diff=diff[0],lo=lo,hi=hi))
            if mode=='subject':
                orig=next(r for r in read(O/'results.csv') if r['model']==k and r['scope']=='four' and r['first']==c1 and r['second']==c2)
                assert abs(diff[0]-float(orig['PMC']))<1e-8
    return out
if __name__=='__main__':
    out=[];styles=[]
    for k in models:out+=regression(k)
    for s in subjects:
        for c in ['public','matched','pure']:
            ts=[attributes(t) for (src,i),t in texts.items() if src==c and (items[i]['subject']==s if c!='pure' else subs[int(i.split('-')[2])%4]==s)]
            if ts:styles.append(dict(subject=s,source=c,n=len(ts),**{v:np.mean([t[v] for t in ts]) for v in ts[0]}))
    dump(O/'controlled_format.csv',out);dump(O/'styles.csv',styles)
    for r in out:
        if r['mode']=='adjusted':print(r['model'],r['first'],r['second'],*(round(r[c],4) for c in ('diff','lo','hi')))
