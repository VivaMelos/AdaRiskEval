from forms import *
def main():
    payload={t:read_csv(OUT/(t+'.csv')) for t in ['summary','controls','contrasts','decisions']}
    payload['forms']={r['id']:r for r in load(OUT/'forms.json')}
    page=(OUT/'template.html').read_text(encoding='utf8')
    (OUT/'report.html').write_text(page.replace('/*JSON*/',json.dumps(payload,ensure_ascii=False,separators=(',',':')).replace('<',r'\u003c')),encoding='utf8')
if __name__=='__main__':main()
