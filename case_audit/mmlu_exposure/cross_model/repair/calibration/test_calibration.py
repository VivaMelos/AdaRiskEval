import unittest
from assess import *

class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.candidates=load(D/'candidates.json')
        cls.byid={(x['id'],x['variant']):x for x in cls.candidates}
        cls.choices=load(D/'selection.json')
        cls.base={k:measure(k)[0] for k in KEYS}
        cls.summary=read_csv(D/'metrics.csv')
        cls.decs=read_csv(D/'decisions.csv')
    def test_forms(self):
        self.assertEqual(self.candidates,variants())
        self.assertEqual(len(self.byid),1077)
        self.assertEqual(len(self.choices),600)
        for r in make():
            group=[v for (i,v) in self.byid if i==r['id']]
            self.assertIn(group,[list(range(3)),list(range(6))])
            self.assertEqual(self.byid[r['id'],0]['options'],r['new_options'])
            self.assertEqual(self.byid[r['id'],0]['question'],r['new'])
            for v in group:
                x=self.byid[r['id'],v]
                self.assertEqual(x['gold'],r['gold'])
                self.assertEqual(x['options'][x['gold']],r['new_options'][r['gold']])
                if v<3:self.assertCountEqual(x['options'],r['new_options'])
                if v>=3 and x['subject']=='moral_scenarios':
                    for t in r['new'].split('\n1. ')[1].split('\n2. '):self.assertIn(t,x['question'])
                else:self.assertEqual(x['question'],r['new'])
    def test_leakage(self):
        for key in KEYS:
            modified={**self.base,key:{i:(1-a,1-b) for i,(a,b) in self.base[key].items()}}
            altered=select(self.candidates,modified)
            for a,b in zip(self.choices,altered):
                if a['model']!=key:continue
                self.assertEqual(a['loo'],b['loo'])
                self.assertEqual(a['order'],b['order'])
                self.assertNotIn(key,a['references'].split('+'))
    def test_selection(self):
        for r in self.choices:
            i=r['id']
            for method in ('loo','shared','order'):
                refs=KEYS if method=='shared' else [k for k in KEYS if k!=r['model']]
                values=[]
                for v in range(3 if method=='order' else 6):
                    if (i,v) not in self.byid:continue
                    a=np.array([self.base[k][i,v] for k in refs])
                    b=np.array([self.base[k][i,-1] for k in refs])
                    values.append((*abs(a-b).mean(axis=0),v))
                self.assertEqual(min(values)[-1],r[method])
    def test_scoring(self):
        for key in KEYS:
            scores=load(D/(key+'_output.json'))
            enc=load(D/(key+'_encoded.json'))
            self.assertEqual(scores['forms_hash'],enc['hash'])
            self.assertEqual(len(enc['seq']),1277)
            self.assertEqual(len(scores['scores']),3831)
            result={(x['tag'],x['id'],x['form']):x['logits'] for x in scores['scores']}
            self.assertEqual(len(result),3831)
            for r in self.decs:
                if r['model']!=key:continue
                i=r['id']
                for method in MODES:
                    v=int(r['v_'+method])
                    if v:
                        gold=self.byid[i,v]['gold']
                        z=np.array(result['base',i,v])
                        p=np.exp(z)/np.exp(z).sum()
                        self.assertAlmostEqual(p[gold],float(r['q_'+method]))
                        self.assertEqual(int(np.argmax(p)==gold),int(r['b_'+method]))
                        self.assertEqual(int(np.argmax(result[r['branch']+'12',i,v])==gold),int(r['new_'+method]))
                    self.assertEqual(r['final_'+method],r['new_'+method] if r['flag']=='1' else r['orig'])
    def test_reproduce_previous(self):
        prev=read_csv(R/'summary.csv')
        for k in KEYS:
            for scope in ['all','exclude11','A','B',*SUBS]:
                x=next(x for x in prev if x['scope']==scope and x['method']=='PCQ' and x['model']==k)
                y=next(y for y in self.summary if y['scope']==scope and y['method']=='prior' and y['model']==k)
                for m in ('gap','reduction','bias','trained','mixed','holdout','swaps'):
                    self.assertAlmostEqual(float(x[m]),float(y[m]))
    def test_stats(self):
        for r in self.summary:
            if r['scope']!='all':continue
            rows=[x for x in self.decs if x['model']==r['model']]
            self.assertEqual(len(rows),400)
            m=r['method']
            errs=[abs(sum(int(x['b_'+m])-int(x['base_old']) for x in rows if x['subject']==s))/80*100 for s in SUBS]
            self.assertAlmostEqual(float(r['subject_mae']),sum(errs)/5)
            self.assertAlmostEqual(float(r['mixed']),sum(int(x['final_'+m]) for x in rows)/4)
            self.assertAlmostEqual(float(r['reduction']),sum((2*int(x['member'])-1)*(int(x['orig'])-int(x['final_'+m])) for x in rows)/2)
    def test_export(self):
        for k in KEYS:
            for br in 'AB':
                old=read_csv(R/('benchmark_'+k+'_'+br+'.csv'))
                new=read_csv(D/('benchmark_'+k+'_'+br+'.csv'))
                self.assertEqual(len(new),200)
                for a,b in zip(old,new):
                    for name in ('id','subject','version','answer'):self.assertEqual(a[name],b[name])
                    if b['version']=='original':
                        for name in a:self.assertEqual(a[name],b[name])
                    else:
                        c=self.byid[b['id'],int(b['variant'])]
                        self.assertEqual(b['question'],c['question'])
                        self.assertEqual([b[s] for s in 'ABCD'],c['options'])
    def test_optimum(self):
        from balance import optimize
        # Compare the dynamic program to an exhaustive search on small cases.
        for sub in SUBS:
            ids=[r['id'] for r in make() if r['subject']==sub][:4]
            group={i:[v for j,v in self.byid if i==j] for i in ids}
            def objective(vs):
                errors=0
                diff=0
                cost=0
                for ref in self.base.values():
                    delta=0
                    for i,v in zip(ids,vs):
                        delta+=ref[i,v][0]-ref[i,-1][0]
                        errors+=ref[i,v][0]!=ref[i,-1][0]
                        diff+=abs(ref[i,v][1]-ref[i,-1][1])
                    cost+=delta**2
                return cost,errors,sum(v!=0 for v in vs),round(diff,9),vs
            winner=min(itertools.product(*group.values()),key=objective)
            self.assertEqual(tuple(optimize(group,self.base).values()),winner)
    def test_balanced(self):
        shared=read_csv(D/'balanced_shared.csv')
        self.assertEqual(len(shared),200)
        rows=read_csv(D/'decisions_extended.csv')
        for key in KEYS:
            for br in 'AB':
                exp=read_csv(D/('matched_'+key+'_'+br+'.csv'))
                for r,old,q in zip(exp,read_csv(R/('benchmark_'+key+'_'+br+'.csv')),shared):
                    self.assertEqual(r['id'],q['id'])
                    self.assertEqual(r['version'],old['version'])
                    for field in ('question','A','B','C','D','answer'):
                        self.assertEqual(r[field],(old if old['version']=='original' else q)[field])
            for method in ('balanced_loo','balanced_shared'):
                stats=next(x for x in read_csv(D/'metrics_extended.csv') if x['model']==key and x['method']==method and x['scope']=='all')
                group=[x for x in rows if x['model']==key]
                mae=sum(abs(sum(int(x['b_'+method])-int(x['base_old']) for x in group if x['subject']==s)) for s in SUBS)/4
                self.assertAlmostEqual(mae,float(stats['subject_mae']))
                self.assertAlmostEqual(sum(int(x['final_'+method]) for x in group)/4,float(stats['mixed']))
if __name__=='__main__':unittest.main()
