from calibrate import *
def main():
    def numeric(file,keep):
        records=rows(OUT/file)
        def parse(k,v):
            if v=="" or k in keep:return v
            return float(v)
        return [{k:parse(k,v) for k,v in r.items()} for r in records]
    keys={"model","fit_source","method","task","id","source","text","source_id","split"}
    bank={r["id"]:r["original"] for r in build() if r["split"]=="test"}
    predictions=numeric("predictions.csv",keys)
    public=numeric("public.csv",keys)
    data=dict(metrics=numeric("metrics.csv",keys),bins=numeric("reliability.csv",keys),
        review=numeric("review.csv",keys),models=MODELS,bank=bank,
        public={r["id"]+r["model"]:[r["ppl"],r["case_ratio"],r["outside"],r["old_joint"]] for r in public},
        pred=[{k:r[k] for k in ["model","fit_source","method","member","id","ppl","prob50","prior10","prior05","prior01"]} for r in predictions])
    template=(OUT/"template.html").read_text(encoding="utf8")
    (OUT/"report.html").write_text(template.replace("/*DATA*/",json.dumps(data,separators=(",",":"),ensure_ascii=False).replace("<",r"\u003c")),encoding="utf8")
if __name__=="__main__":main()
