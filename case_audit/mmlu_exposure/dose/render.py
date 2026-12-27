"""Build a self-contained HTML report from measured curves, including controls."""
from plan import D,read,models
import json
def build(available=None):
    if available is None:
        data={name:read(D/(name+'.csv')) for name in ['curve','summary','parts','placebo']}
    else:
        data=available
    source=(D/'template.html').read_text(encoding='utf8')
    html=source.replace('/*PAYLOAD*/',json.dumps(data,ensure_ascii=False,allow_nan=False))
    if available is None:(D/'report.html').write_text(html,encoding='utf8')
    return html
if __name__=='__main__':build()
