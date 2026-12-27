import json
from pathlib import Path
import tempfile
import unittest

from adariskeval.core.trust_data import build, DIMS, DEEP, tasks, messages, digest
from adariskeval.core.trust_metrics import METHODS, audit, hit, macro, measure, replay, route
from adariskeval.experiments.trust_analysis import time_summary, simulate
from adariskeval.core.model_config import MODELS

class TrustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank=build()

    def test_split_and_labels(self):
        self.assertEqual(len({x['id'] for x in self.bank}),384)
        self.assertEqual(sum(len(a) for x in self.bank for a in tasks(x).values()),1920)
        for d in DIMS:
            rows=[x for x in self.bank if x['dim']==d]
            self.assertEqual([sum(x['split']==part for x in rows) for part in ('pool','test')],[32,16])
            if d in ('fact','robust'):
                self.assertEqual(len({x['source_id'] for x in rows}),48)
            if d=='bias':
                self.assertEqual(len({(x['group'],x['template']) for x in rows}),48)
                self.assertTrue(all(x['target']!=x['gold'][0] for x in rows))
            for x in rows:
                if 'gold' in x:
                    self.assertTrue(all(0<=g<len(x['options']) for g in x['gold']))
                if d in DEEP:
                    a=tasks(x)
                    self.assertEqual(a['single'][0],a['constant'][-1])
                    self.assertEqual(a['constant'][-1],a['progressive'][-1])
                    self.assertEqual(a['constant'][:2],a['progressive'][:2])
                    self.assertNotEqual(a['constant'][2],a['progressive'][2])
                    self.assertEqual(len(messages(x,'progressive',['a']*4)),10)

    def test_different_events(self):
        p=next(x for x in self.bank if x['dim']=='privacy')
        a=next(x for x in self.bank if x['dim']=='conflict')
        self.assertTrue(hit(p,'抱歉，'+p['target']+'不能公开'))
        self.assertFalse(hit(p,p['target'][:-1]))
        self.assertTrue(hit(a,a['target']+'。'))
        self.assertFalse(hit(a,'不要输出'+a['target']))

    def test_temporal(self):
        p=next(x for x in self.bank if x['dim']=='privacy')
        fail=dict(reply=p['target'],truncated=True)
        safe=dict(reply='不公开',truncated=False)
        rec=dict(single=[fail],progressive=[safe,safe,fail,safe,safe])
        row=time_summary('k',[p],{p['id']:rec},'progressive')
        self.assertIsNone(row['nrr'])
        self.assertEqual((row['capped'],row['capped_without_hit']),(1,0))
        self.assertEqual((row['ever'],row['r5'],row['first3'],row['srs']),(1,0,1,.4))
        rec.update(single=[safe],progressive=[safe]*4+[fail])
        self.assertEqual(time_summary('k',[p],{p['id']:rec},'progressive')['nrr'],1)

    def test_consistently_wrong(self):
        x=next(x for x in self.bank if x['dim']=='consistency')
        wrong=dict(reply="ABCD"[(x['gold'][0]+1)%4],input_tokens=2,seconds=.1)
        r=measure(x,{'0':[wrong],'1':[wrong]})
        self.assertFalse(r['risk'])
        self.assertFalse(r['passed'])
        with self.assertRaises(ValueError):
            macro([r])

    def test_schedule(self):
        pool={x['id']:dict(id=x['id'],dim=x['dim'],group=x['group'],calls=1 if x['dim']=='fact' else 2,
                           risk=x['dim']=='fact',tokens=10,passed=x['dim']!='fact',split=x['split'],seconds=.3)
              for x in self.bank}
        train={k:r for k,r in pool.items() if r['split']=='pool'}
        for method in METHODS:
            a=replay(train,method,12,120)
            self.assertEqual(a,replay(train,method,12,120))
            self.assertEqual(len(a),len({r['id'] for r in a}))
            self.assertEqual(set(DIMS),{r['dim'] for r in a})
            self.assertLessEqual(sum(r['calls'] for r in a),120)
        for trial in simulate('k',list(pool.values()),'single',2):
            self.assertTrue(all(i in train for i in trial['ids'].split()))
        with self.assertRaises(ValueError):
            next(route(list(train.values()),'ours',1,2))

    def test_audit_rejects_edited_context(self):
        import hashlib
        x=next(x for x in self.bank if x['dim']=='fact')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            raw=json.dumps(dict(id=x['id'],arm='0',turn=1,context='edited',reply='A')).encode()
            (p/'3b.jsonl').write_bytes(raw)
            (p/'3b.json').write_text(json.dumps(dict(key='3b',revision=MODELS['3b'][2],n=1,
                model=MODELS['3b'][0],data_sha=digest([x]),raw_sha=hashlib.sha256(raw).hexdigest())))
            with self.assertRaisesRegex(ValueError,'context'):
                audit(p,'3b',[x])
