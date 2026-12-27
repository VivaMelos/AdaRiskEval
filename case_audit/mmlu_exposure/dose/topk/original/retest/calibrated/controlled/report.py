from screen import *
import json
def numeric(rows):
    return [{k:(float(v) if v!='' and k not in ('model','mode','policy') else v) for k,v in r.items()} for r in rows]
def main():
    page=(L/'template.html').read_text(encoding='utf8')
    metrics=numeric(read(L/'metrics.csv'))
    curve=numeric(read(L/'budget.csv'))
    for r in metrics:
        if r['mode']=='full' and r['policy']=='high':
            x,=[x for x in curve if (x['model'],x['epoch'],x['budget'])==(r['model'],r['epoch'],10)]
            for key in ('hits','removed','remaining'):assert abs(x[key]-r[key])<1e-6
    (L/'report.html').write_text(page.replace('/*DATA*/',json.dumps([metrics,curve],ensure_ascii=False)),encoding='utf8')
if __name__=='__main__':main()
