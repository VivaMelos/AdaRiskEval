from compare_ppl import FOLDERS,bank,rows_for,stats,tag,export,ROOT,read,quantile
import math
from extra import extra


def analysis():
    out=[]
    detail=[]
    items=extra()
    assert items==read(ROOT/"extra_controls.json")
    for k in FOLDERS:
        rows=list(rows_for(k,items,"_extra"))
        cal=[r for r in rows if r["split"]=="cal"]
        val=[r for r in rows if r["split"]=="holdout"]
        public=next(r for r in rows_for(k,bank()) if r["id"]=="HaluEval-36")
        baseline=stats(cal)
        tested=[tag(r,cal,baseline) for r in val]
        t=tag(public,cal,baseline)
        def bits(u):
            return math.log2(u["ppl"])*u["tokens"]/len((" "+u["text"]).encode())
        low=quantile([bits(u) for u in cal],.05)
        high=quantile([u["delta_bits_per_byte"] for u in cal],.95)
        item=dict(model=k,ref_n=len(cal),min_tokens=min(r["tokens"] for r in cal),
            max_tokens=max(r["tokens"] for r in cal),median_tokens=baseline["median_tokens"],
            ref_ppl=baseline["ppl_median"],ref_lower=baseline["lower_ppl_median"],
            ref_ratio=baseline["ratio_median"],cut_ppl=baseline["ppl_p05"],cut_ratio=baseline["ratio_p95"],
            original_ppl=t["ppl"],lower_ppl=t["lower_ppl"],ratio=t["ratio"],tokens=t["tokens"],
            joint=t["joint"],near_joint=t["matched_joint"],outside=t["outside"],holdout_n=len(val),
            holdout_joint=sum(v["joint"] for v in tested),lower_tokens=t["lower_tokens"],
            bpb=bits(t),bpb_delta=t["delta_bits_per_byte"],cut_bpb=low,cut_bpb_delta=high,
            joint_byte=int(bits(t)<low and t["delta_bits_per_byte"]>high))
        print(item)
        out.append(item)
        detail.extend([tag(v,cal,baseline) for v in cal]+tested+[t])
    export("followup",out)
    export("org_scores",detail)

if __name__=="__main__":
    analysis()
