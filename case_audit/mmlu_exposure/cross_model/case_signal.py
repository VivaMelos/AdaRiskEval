"""Supplementary case-only ranking and paired AUROC increments on the same test pairs."""
from analysis_transfer import *

def compare(key):
    with archive(key):
        data=detect.features()
    w=weights(20)
    fits=load(M/"position_detector"/"fits.json")
    scores={}
    for branch in "AB":
        _,test=detect.parts(data,branch)
        subjects=[r["subject"] for r in test[:100]]
        assert len(set(subjects))==5 and all(len(set(subjects[i:i+20]))==1 for i in range(0,100,20))
        for method in ("P","C","PC","Q","PQ","PCQ"):
            model=fits[branch+method]["model"] if len(method)>1 else {}
            z=apply(test,method,model)
            scores[branch,method]=auc(z[:100],z[100:],w)
    rows=[]
    for first,second in [("C",""),("P",""),("PC",""),("Q",""),("PQ",""),("PCQ",""),("PC","P"),("PCQ","PQ")]:
        area,bs=[sum(scores[br,first][j]-(scores[br,second][j] if second else 0)
                    for br in "AB")/2 for j in range(2)]
        lo,hi=ci(bs)
        rows.append(dict(model=key,comparison=first+("-"+second if second else ""),estimate=area,lo=lo,hi=hi))
    return rows

def main():
    rows=[r for key in MODELS for r in compare(key)]
    summary=load(OUT/"summary.json")
    for key in MODELS:
        ref={r["method"]:r["auc"] for r in summary["metrics"] if r["model"]==key and r["branch"]=="both"
             and r["mode"]==("local" if key=="q25" else "transfer")}
        for r in rows:
            if r["model"]==key and r["comparison"] in ref:
                assert abs(ref[r["comparison"]]-r["estimate"])<1e-10
    dump("case_signal",rows)
if __name__=="__main__":main()
