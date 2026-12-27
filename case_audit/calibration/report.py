"""Generate a local inspection page. No web dependencies."""
import csv,json
from compare_ppl import ROOT


def csvdata(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def build():
    data=dict(summary=csvdata("summary"),rows=csvdata("scores"),extra=csvdata("followup"))
    template=(ROOT/"template.html").read_text(encoding="utf8")
    content=json.dumps(data,ensure_ascii=False,separators=(",",":")).replace("</","<\\/")
    (ROOT/"report.html").write_text(template.replace("__DATA__",content),encoding="utf8")


if __name__=="__main__":
    build()
