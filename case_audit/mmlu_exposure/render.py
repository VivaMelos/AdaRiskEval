from common import *
def main():
    summary=read("summary.json")
    bank=read("bank.json")
    # All predictions are from the saved run, including baseline evaluated once.
    for tag in ("base","A1","A4","A12","B1","B4","B12"):
        d={x["id"]:x for x in read(tag+".json") if x["form"]=="original"}
        for x in bank:
            r=d[x["id"]]
            x[tag]=[r["pred"],round(r["ppl"],4)]
    summary["items"]=bank
    s=(HERE/"template.html").read_text(encoding="utf8")
    payload=json.dumps(summary,ensure_ascii=False,separators=(",",":"),allow_nan=False).replace("<",r"\u003c")
    (HERE/"report.html").write_text(s.replace("/*DATA*/",payload),encoding="utf8")
if __name__=="__main__":main()
