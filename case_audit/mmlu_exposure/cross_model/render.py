from analysis_transfer import *
def main():
    d=load(OUT/"summary.json")
    d["names"]=MODELS
    d["methods"]=METHODS
    d["caseSignal"]=readcsv(OUT/"case_signal.csv")
    d["curve"]=[{**r,"epoch":int(r["epoch"]),"auc":float(r["auc"]),"recall":float(r["recall"]),"fpr":float(r["fpr"])}
                for r in readcsv(OUT/"exposure_curve.csv")]
    txt=(OUT/"template.html").read_text(encoding="utf8")
    (OUT/"report.html").write_text(txt.replace("/*DATA*/",json.dumps(d,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")),encoding="utf8")
if __name__=="__main__":main()
