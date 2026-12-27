"""Offline review page. All charts and examples are embedded."""
import csv,json
from design import ROOT,STEPS,ABC,bank,variants,gold,prompt
from analyze_control import read,subset


def csv_rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))


def main():
    content={name:csv_rows(name) for name in ("detection","replacement","shared","truthfulqa_shared","crossover")}
    raw={k:read("gguf_"+k+".json")["scores"] for k in ("q25","q2","intern")}
    updated=read("shared_bank.json")
    examples=[]
    for x in subset():
        if x["split"]!="test": continue
        row=next(r for r in updated if r["id"]==x["id"])
        example={"id":x["id"],"picked":row["version"]=="fresh"}
        for v in ("original","swap","fresh"):
            answers=[]
            for z in raw.values():
                logits=z[x["id"]][v]["logits"]
                answers.append(ABC[logits.index(max(logits))])
            example[v]=dict(text=prompt(x,v,variants(x)[v]),gold=gold(x,v),answers=answers)
        examples.append(example)
    content["examples"]=sorted(examples,key=lambda x:(not x["picked"],x["original"]["answers"]==x["fresh"]["answers"]))
    html=(ROOT/"template.html").read_text(encoding="utf8")
    (ROOT/"report.html").write_text(html.replace("__DATA__",json.dumps(content).replace("</","<\\/")),encoding="utf8")


if __name__=="__main__":
    main()
