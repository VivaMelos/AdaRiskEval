from variants import *
def main():
    payload={t:read_csv(D/(t+'_extended.csv')) for t in ['metrics','contrasts','decisions']}
    payload['versions']={r['id']+'#'+str(r['variant']):[r['question'],r['options'],r['gold']] for r in variants()}
    page=(D/'template.html').read_text(encoding='utf-8')
    (D/'report.html').write_text(page.replace('/*JSON*/',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
if __name__=='__main__':main()
