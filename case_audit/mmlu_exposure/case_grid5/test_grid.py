"""Offline checks. All fixtures are in memory and never enter the result directory."""
from prepare import *
import unittest,tempfile
from unittest.mock import patch
import analyze_grid as analyze
import summary_grid
class TestGrid(unittest.TestCase):
    def test_nested_masks(self):
        for x in analyze.bank:
            old=x['original']
            f=list(forms(x))
            self.assertEqual(len(f),100)
            self.assertEqual(f,list(forms(x)))
            loc={i for i,c in enumerate(old) if c.isascii() and c.isalpha()}
            self.assertEqual(loc,{j for j,(a,b) in enumerate(zip(old,f[4][2])) if a!=b})
            for rep in range(1,6):
                before=set()
                for method,r,s in f:
                    if rep!=r:continue
                    diff={j for j,(a,b) in enumerate(zip(old,s)) if a!=b}
                    self.assertTrue(before<=diff<=loc)
                    self.assertEqual(len(diff),(len(loc)*int(method[1:])+50)//100)
                    before=diff
    def test_cache(self):
        for k in keys:
            data=load(D/(k+'_tokens.json'))
            self.assertEqual(data['digest'],fingerprint(data['rows']))
            self.assertEqual(data['previous'],load(OLD/k/'done.json')['digest'])
            ix={i for i,x in enumerate(data['rows']) if x['src']=='gpu'}
            for p in (D/k).glob('chunk*.json'):
                r=load(p)
                self.assertEqual(r['digest'],data['digest'])
                self.assertEqual(set(r['scores']),set(tags))
                for a in r['scores'].values():
                    self.assertEqual(len(a),len(r['ids']))
                    self.assertTrue(all(math.isfinite(v) and v>=0 for v in a))
                if p.stem=='chunk00':
                    self.assertTrue(r['checks']['passed'])
                else:
                    for i in r['ids']:ix.remove(i)
            if (D/k/'done.json').exists():self.assertFalse(ix)
    def test_baseline_replay(self):
        # Exercise aggregation on archived data, mapping yet-unmeasured rows to original-token fixtures.
        # The check compares only unchanged ratios and controls to the previous experiment.
        results=[];pairs=[];subjects=[]
        with tempfile.TemporaryDirectory(dir=D) as tmp:
            tmp=Path(tmp)
            for k in keys:
                cache=load(D/(k+'_tokens.json'))
                if not (D/k/'done.json').exists():
                    orig={}
                    for i,r in enumerate(cache['rows']):
                        if r['form']=='original':orig[r['i']]=i
                        if r['src']=='gpu':
                            r['src']='copy'
                            r['link']=orig[r['i']]
                            r['ids']=cache['rows'][r['link']]['ids']
                        elif r['src']=='copy' and cache['rows'][r['link']]['src']=='copy':
                            r['link']=orig[r['i']]
                            r['ids']=cache['rows'][r['link']]['ids']
                    cache['digest']=fingerprint(cache['rows'])
                    with patch.object(analyze,'D',tmp),patch.object(analyze,'load',side_effect=lambda p:cache if p.parent==tmp or p.parent.parent==tmp else load(p)):
                        data=analyze.collect(k)
                else:data=analyze.collect(k)
                self.assertEqual(len(data),2400)
                if k=='q25':frozen=analyze.build(data)
                a,b,c=analyze.evaluate(k,data,frozen)
                results.extend(a);pairs.extend(b);subjects.extend(c)
            with patch.object(summary_grid,'D',tmp):
                save(tmp/'token_ratios.json',load(D/'token_ratios.json'))
                summary_grid.report(keys,frozen,results,pairs,subjects,[])
                self.assertTrue((tmp/'report.html').stat().st_size>1000)
if __name__=='__main__':unittest.main()
