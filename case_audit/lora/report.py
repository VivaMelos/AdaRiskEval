from analysis_lora import *
import json

def main():
    stats=read("stats.json")
    bank=read("bank.json")
    w=weights()
    start=getrows(bank,0,{})
    final=getrows(bank,12,{r["id"]:r for r in start})
    assert summarize(final,w)==stats[-1]
    def gap(vals,k):
        return np.array([m[k]-h[k] for m,h in zip(group(vals,1),group(vals,0))])
    effects=[]
    for k in ("original","rewrite","drop"):
        pre,post=gap(start,k),gap(final,k)
        lo,hi=ci(w@(post-pre))
        effects.append(dict(metric=k,before=float(pre.mean()),after=float(post.mean()),
                            change=float((post-pre).mean()),lo=lo,hi=hi))
    dump("adjusted.csv",effects)
    test=[r for r in final if r["split"]=="test"]
    policies=[]
    for key in ("none","joint","high","low","all"):
        def flag(r):return r.get(key,key=="all")
        def score(r):return r["rewrite"] if flag(r) else r["original"]
        m,h=[group(test,i) for i in (1,0)]
        a,b=mean(map(score,m)),mean(map(score,h))
        policies.append(dict(rule=key,count=sum(map(flag,test)),member=a,holdout=b,gap=a-b))
    dump("replacement.csv",policies)
    curves={}
    for epoch in EPOCHS:
        rows=getrows(bank,epoch,{r["id"]:r for r in start})
        curves[epoch]={}
        for key in SCORES:
            ranked=sorted(rows,key=lambda r:-r[key])
            path=[[0.,0.]]
            tp=fp=0
            for i,r in enumerate(ranked):
                tp+=r["member"]
                fp+=1-r["member"]
                if i==len(ranked)-1 or r[key]!=ranked[i+1][key]:path.append([fp/200,tp/200])
            curves[epoch][key]=path
    content=json.dumps(dict(stats=stats,policies=policies,curves=curves),ensure_ascii=False,allow_nan=False)
    template=(HERE/"template.html").read_text(encoding="utf8")
    (HERE/"report.html").write_text(template.replace("/*DATA*/",content),encoding="utf8")
if __name__=="__main__":main()
