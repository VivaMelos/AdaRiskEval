"""Embed local data and auditable examples for an offline report."""
import csv,json
from tasks import HERE,SEEDS,ABC,FORMS,make,prompt,variants,graph,gold
from metrics import load,GGUF


def table(stem):
    with (HERE/f"{stem}.csv").open(encoding="utf-8-sig") as f:
        rows=list(csv.DictReader(f))
    for r in rows:
        for k,v in r.items():
            try:
                r[k]=float(v) if "." in v or "e-" in v else int(v)
            except ValueError:
                pass
    return rows


def examples():
    def pred(d,i,v):
        z=d[i][v]["logits"]
        return ABC[z.index(max(z))]
    raw=[load(HERE/f"gguf_{m}.json")["scores"] for m in GGUF]
    folder=HERE/str(SEEDS[0])
    fitted=[load(d/"epoch_20.json")["scores"] for d in (folder,folder/"reverse")]
    updated=load(HERE/"shared_bank.json")
    rows=[]
    for x,u in zip(make(SEEDS[0]),updated,strict=True):
        i=x["id"]
        m=x["member"]
        assert u["id"]==i
        row=dict(id=i,depth=x["depth"],chosen=u["version"]=="rename")
        for v,t in variants(x).items():
            _,edges,target,opts=graph(x,v)
            path=[target]
            for e in edges:
                path.append(dict(e)[path[-1]])
            row[v]=dict(text=prompt(x,v,t),path=path,gold=gold(x,v),
                        pred=[pred(d,i,v) for d in (fitted[1-m],fitted[m],*raw)])
        rows.append(row)
    return rows


def main():
    data={s:table(s) for s in ("controlled","frozen","budget")}
    data["examples"]=examples()
    html=(HERE/"template.html").read_text(encoding="utf8")
    assert html.count("__RESULTS__")==1
    (HERE/"report.html").write_text(html.replace("__RESULTS__",json.dumps(data,ensure_ascii=False,
                  allow_nan=False,separators=(",",":")).replace("</","<\\/")),encoding="utf8")


if __name__=="__main__":
    main()
