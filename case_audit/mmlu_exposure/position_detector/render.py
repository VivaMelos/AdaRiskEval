from detect import *
def main():
    d=read("position_detector/summary.json")
    bank={x["id"]:x["original"] for x in read("bank.json") if x["split"]=="test"}
    lookup={(x["branch"],x["id"]):x for x in features() if x["split"]=="test"}
    for r in table("position_detector/predictions.csv"):
        lookup[r["branch"],r["id"]][r["method"]]=float(r["score"])
    d.update(rows=list(lookup.values()),bank=bank)
    txt=(OUT/"template.html").read_text(encoding="utf8")
    (OUT/"report.html").write_text(txt.replace("/*DATA*/",json.dumps(d,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")),encoding="utf8")
if __name__=="__main__":main()
