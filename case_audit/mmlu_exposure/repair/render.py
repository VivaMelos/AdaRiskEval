from build import *
def main():
    d=read("repair/summary.json")
    d["policies"]=read("repair/positions_summary.json")
    d["forms"]=build()
    d["rows"]=[r for r in csvread("repair/policy.csv") if r["selected"]=="1" and r["member"]=="1"]
    d["scores"]=[r for r in csvread("repair/trials.csv") if r["shift"]=="0"]
    txt=(OUT/"template.html").read_text(encoding="utf8")
    data=json.dumps(d,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    (OUT/"report.html").write_text(txt.replace("/*DATA*/",data),encoding="utf8")
if __name__=="__main__":main()
