import unittest
from evaluate_repair import *

class TestTransferRepair(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows=read_csv(OUT/'decisions.csv')
        cls.summary=read_csv(OUT/'summary.csv')
        cls.diffs=read_csv(OUT/'contrasts.csv')
    def test_forms(self):
        rows=make()
        self.assertEqual(rows,load(OUT/'forms.json'))
        self.assertEqual(Counter(r['subject'] for r in rows),Counter({s:40 for s in SUBS}))
        self.assertEqual(sum(bool(r['suspect']) for r in rows),8)
        self.assertEqual(len(EXTRA & {r['id'] for r in rows}),3)
        self.assertEqual(len(set(r['new'] for r in rows)),200)
        self.assertEqual(len(self.rows),1200)
    def test_scoring(self):
        for k in KEYS:
            encoded=load(OUT/(k+'_encoded.json'))
            self.assertEqual(encoded['hash'],fingerprint(make()))
            seq={(r['id'],r['form'],r['shift']):r for r in encoded['seq']}
            self.assertEqual(len(seq),1000)
            raw=load(OUT/(k+'_output.json'))
            self.assertEqual(raw['forms_hash'],encoded['hash'])
            self.assertEqual(len(raw['scores']),3000)
            lookup={}
            for r in raw['scores']:
                e=seq[r['id'],r['form'],r['shift']]
                self.assertEqual(e['order'],[(z+r['shift'])%4 for z in range(4)])
                choice=e['order'][r['logits'].index(max(r['logits']))]
                self.assertEqual(choice,r['pred'])
                lookup[r['tag'],r['id'],r['form'],r['shift']]=choice
            self.assertEqual(len(lookup),3000)
            for x in self.rows:
                if x['model']!=k:continue
                right=int(x['gold'])
                for j in range(4):
                    self.assertEqual(lookup[x['branch']+'12',x['id'],'new',j],int(x['pred'+str(j)]))
                self.assertEqual(int(x['new']),int(x['pred0']==x['gold']))
                self.assertEqual(int(x['base_new']),int(lookup['base',x['id'],'new',0]==right))
                self.assertEqual(x['repaired'],x['new'] if x['PCQ']=='1' else x['original'])
    def test_isolation(self):
        pred=read_csv(C/'predictions.csv')
        p={(r['model'],r['branch'],r['id']):r for r in pred if r['method']=='PCQ' and r['mode']==('local' if r['model']=='q25' else 'transfer')}
        self.assertEqual(len(p),1200)
        for x in self.rows:
            r=p[x['model'],x['branch'],x['id']]
            self.assertEqual(x['PCQ'],r['flag'])
            self.assertEqual(x['member'],r['member'])
            self.assertEqual(x['PCQ_top'],r['top'])
        self.assertEqual(len({r['id'] for r in self.rows if r['PCQ']=='1'}),158)
    def test_random(self):
        for k in KEYS:
            for br in 'AB':
                for s in SUBS:
                    group=[x for x in self.rows if (x['model'],x['branch'],x['subject'])==(k,br,s)]
                    self.assertEqual(len(group),40)
                    for policy in ['random','matched']:
                        self.assertAlmostEqual(sum(float(x[policy]) for x in group),sum(int(x['PCQ']) for x in group),places=5)
                        for x in group:
                            scope=[z for z in group if policy=='random' or z['original']==x['original']]
                            self.assertAlmostEqual(float(x[policy]),sum(int(z['PCQ']) for z in scope)/len(scope))
    def test_totals(self):
        for k in KEYS:
            group=[r for r in self.rows if r['model']==k]
            tab={x['method']:x for x in self.summary if x['model']==k and x['scope']=='all'}
            self.assertEqual(len(tab),10)
            self.assertEqual(sum(int(x['member']) for x in group),200)
            for method,t in tab.items():
                a=b=0
                for x in group:
                    f={'original':0,'oracle':x['member'],'all_new':1,'PCQ_rotated':x['PCQ']}.get(method,x.get(method))
                    q=float(x['new']) if method!='PCQ_rotated' else sum(x['pred'+str(i)]==x['gold'] for i in range(4))/4
                    y=(1-float(f))*int(x['original'])+float(f)*q
                    if x['member']=='1':a+=y
                    else:b+=y
                for label,value in [('trained',a/2),('holdout',b/2),('mixed',(a+b)/4),('gap',(a-b)/2),('bias',(a+b)/4-float(tab['original']['holdout']))]:
                    self.assertAlmostEqual(float(t[label]),value,places=5)
            for d in self.diffs:
                if d['model']==k:self.assertAlmostEqual(float(d['delta']),float(tab[d['second']]['gap'])-float(tab[d['first']]['gap']))
            if k=='q25':
                self.assertEqual(float(tab['PC']['mixed']),81.25)
                self.assertEqual(float(tab['PC']['reduction']),5)
    def test_bootstrap(self):
        r,_=records('q25')
        w=weights(r)
        self.assertTrue(np.all(w.sum(axis=1)==400))
        for s in SUBS:self.assertTrue(np.all(w[:,[x['subject']==s for x in r]].sum(axis=1)==80))
        for p in set(x['pair'] for x in r):
            cols=w[:,[x['pair']==p for x in r]]
            self.assertTrue(np.all(cols==cols[:,:1]))
    def test_benchmark(self):
        forms={r['id']:r for r in make()}
        for k in KEYS:
            for br in 'AB':
                data=read_csv(OUT/('benchmark_'+k+'_'+br+'.csv'))
                self.assertEqual(len(data),200)
                self.assertEqual(set(r['id'] for r in data),set(forms))
                decisions={r['id']:r for r in self.rows if r['model']==k and r['branch']==br}
                for r in data:
                    x=decisions[r['id']]
                    q=forms[r['id']]
                    change=x['PCQ']=='1'
                    self.assertEqual(r['question'],q['new' if change else 'original'])
                    self.assertEqual([r[c] for c in 'ABCD'],q['new_options' if change else 'options'])
                    pred=x['pred0'] if change else x['original_pred']
                    self.assertEqual(int(x['repaired']),int('ABCD'[int(pred)]==r['answer']))
if __name__=='__main__':unittest.main()
