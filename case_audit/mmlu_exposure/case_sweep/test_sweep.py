"""Checks use archived baseline data; fixtures never write to the live result directory."""
import unittest, tempfile
import analyze_sweep as a
import summary_sweep as web
from prepare import *
class Checks(unittest.TestCase):
    def test_forms(self):
        for x in a.bank:
            orig=x['original']
            n=sum(c.isascii() and c.isalpha() for c in orig)
            out=list(forms(x))
            self.assertEqual(out,list(forms(x)))
            self.assertEqual(len(out),24)
            self.assertEqual(out[1][2],x['lower'])
            for rep in range(1,6):
                prev=set()
                for f,r,s in out:
                    if r!=rep:continue
                    ix={i for i,(u,v) in enumerate(zip(orig,s)) if u!=v}
                    self.assertEqual(len(ix),(n*int(f[1:])+50)//100)
                    self.assertTrue(prev<=ix)
                    self.assertTrue(all(orig[j].isascii() and orig[j].isalpha() and s[j]==orig[j].swapcase() for j in ix))
                    prev=ix
    def test_baselines(self):
        # All missing experimental features replaced in memory with copies of the *old* lowercase baseline.
        # Only the regression tests against the published lower and PCQ AUROCs are meaningful here.
        stats=[];contrasts=[];subjects=[]
        for k in keys:
            data=[]
            for tag in tags:
                d={(r['id'],r['form']):r for r in load(archive(k)/(tag+'.json'))}
                for x in a.bank:
                    orig=d[x['id'],'original']
                    z=a.np.array(orig['logits'])
                    row=dict(branch=tag[0],epoch=int(tag[1:]),pair=x['pair'],member=x['member_'+tag[0]],
                             split=x['split'],subject=x['subject'],P=-orig['nll'],Q=float(a.np.exp(z[x['gold']]-a.np.logaddexp.reduce(z))))
                    for m in a.methods:
                        row[m]=row[m+'_byte']=d[x['id'],'lower']['nll']-orig['nll']
                        row[m+'_token_ratio']=1.
                        row[m+'_changes']=1
                    data.append(row)
            if k=='q25':frozen=a.build(data)
            r,b,c=a.evaluate(k,data,frozen)
            stats.extend(r);contrasts.extend(b);subjects.extend(c)
        old=web.D
        try:
            with tempfile.TemporaryDirectory(dir=D) as tmp:
                web.D=Path(tmp)
                web.report(keys,frozen,stats,contrasts,subjects)
                assert (web.D/'report.html').stat().st_size>1000
        finally:web.D=old
    def test_outputs(self):
        for k in keys:
            d=load(D/(k+'_tokens.json'))
            self.assertEqual(len(d['rows']),9600)
            self.assertEqual(d['digest'],fingerprint(d['rows']))
            todo={i for i,r in enumerate(d['rows']) if r['form'] not in ('original','lower')}
            for f in sorted((D/k).glob('chunk*.json')):
                c=load(f)
                self.assertEqual(c['digest'],d['digest'])
                self.assertEqual(set(c['scores']),set(tags))
                for v in c['scores'].values():
                    self.assertEqual(len(v),len(c['ids']))
                    self.assertTrue(all(math.isfinite(t) and t>=0 for t in v))
                if f.stem=='chunk00':
                    self.assertTrue(c['checks']['passed'])
                    continue
                for i in c['ids']:todo.remove(i)
            if (D/k/'done.json').exists():self.assertFalse(todo)
if __name__=='__main__':unittest.main()
