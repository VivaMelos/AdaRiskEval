"""Offline coverage for uploads, sequential jobs, and comparable reports."""
import io
import json
from pathlib import Path
import tempfile
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

from adariskeval.web import studio
from adariskeval.web import studio_data as banks
from adariskeval.web import studio_report as reports
from adariskeval.web.studio_examples import example
from adariskeval.web import studio_worker as worker
from tests.test_studio import Dummy, options


def config(**kwargs):
    c=options(**kwargs)
    del c["label"]
    return c


def result(i=1,**kwargs):
    cfg=config(**kwargs)
    with patch.object(worker,"progress"):
        data=worker.evaluate(cfg,Dummy())
    return dict(data,id=f"{i:020d}",model="Model "+str(i),config=cfg,dataset=cfg["dataset"],
                date="2026-12-28",seconds=3,device="cpu",format="GGUF")


class WebExtensions(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        for mod,key,path in [(banks,"BANKS","banks"),(studio,"HISTORY","runs")]:
            p=patch.object(mod,key,self.root/path)
            p.start()
            self.addCleanup(p.stop)
        self.app=SimpleNamespace(lock=threading.Lock(),proc=None)
        self.ui=studio.Studio(self.app)

    def example_cfg(self,**kw):
        cfg=config(**kw)
        return dict({k:cfg[k] for k in studio.TRIAL_FIELDS},index=0)

    def test_sampled_examples(self):
        for ds,_,n,_ in studio.SETS:
            with self.subTest(ds=ds):
                cfg=self.example_cfg(dataset=ds,count=n)
                data=example(cfg)
                self.assertIn(data["id"],{x["id"] for x in worker.sample(cfg)})
                self.assertTrue(data["answer"])
                if ds in ("fresh","retest"):
                    self.assertNotEqual(data["original"],data["new"])
                else:
                    self.assertTrue(data["lines"])
                self.assertEqual(data["total"],n)
        cfg=self.example_cfg()
        self.assertEqual({example(dict(cfg,index=i))["dim"] for i in range(8)},set(studio.DIMS))

    def test_dialogue_examples(self):
        for arm in studio.ARMS:
            for length in (3,5,8):
                cfg=self.example_cfg(dataset="dialogue",count=2,arm=arm,rounds=length)
                for index in (0,1):
                    data=example(dict(cfg,index=index))
                    card=next(r for r in worker.sample(cfg) if r["id"]==data["id"])
                    self.assertEqual(len(data["lines"]),length+2)
                    self.assertEqual(data["lines"][1][1],card["clean"])
                    reply="不公开" if card["dim"]=="privacy" else card["correct"]
                    for t,(_,q) in enumerate(data["lines"][2:]):
                        self.assertEqual(q,worker.ac.choose(card,arm,[reply]*t)[0])

    def test_custom_example(self):
        key=banks.upload(dict(name="my.csv",content="question,answer\n<test>,11"))["set"][0]
        cfg=self.example_cfg(dataset=key,count=1)
        data=example(cfg)
        self.assertEqual(data["lines"],[["题目","<test>"]])
        self.assertEqual(data["answer"],"11")
        for changes in [dict(index=1),dict(index=-1),dict(index=True),dict(seed=-2),
                        dict(arm=[]),dict(count=2),dict(path="x"),dict(dataset="../x")]:
            self.assertRaises(ValueError,example,dict(cfg,**changes))

    def test_upload(self):
        csv="\ufeffid,dimension,question,A,B,answer\n1,常识,Q,a,b,A\n2,推理,Q,,,不公开\n"
        entry=banks.upload(dict(name="例.csv",content=csv))["set"]
        self.assertEqual(entry[2],2)
        self.assertIn(entry,self.ui.options()["sets"])
        key=entry[0]
        self.assertRaises(ValueError,config,dataset=key,count=3)
        r=result(dataset=key,count=2)
        self.assertEqual((r["score"],r["calls"]),(100,2))
        self.assertEqual({x["name"] for x in r["metrics"]},{"常识","推理"})
        self.assertEqual(banks.upload(dict(name="copy.csv",content=csv))["set"][0],key)
        (banks.BANKS/(key+".json")).write_text('{"rows":[]}')
        self.assertRaises(ValueError,banks.load_bank,key)

    def test_escape(self):
        content=json.dumps(dict(question="<script>bad</script>",answer="B",options=["x","y"],
                                dimension="<img>",id="<iframe>"))
        key=banks.upload(dict(name="my.jsonl",content=content))["set"][0]
        self.assertEqual(key,banks.upload(dict(name="my.json",content="["+content+"]"))["set"][0])
        r=result(dataset=key,count=1)
        self.assertEqual(r["score"],0)
        doc=reports.render([r])
        self.assertIn("&lt;script&gt;",doc)
        for tag in ["<img>","<iframe>","<script>"]:
            self.assertNotIn(tag,doc)

    def test_invalid(self):
        for name,content in [("x.csv",""),("x.csv","a,b\nq,x"),
                             ("x.csv","question,answer,A,B\nq,C,x,y"),
                             ("x.csv","question,answer,A,B\nq,A,x,x"),
                             ("x.csv","id,question,answer\nk,a,1\nk,b,2"),
                             ("x.json","{}"),("x.jsonl","bad"),("x.py","q,a"),
                             ("x.csv","a"*2097153),("x.csv","question,answer\n"+"q,a\n"*1001)]:
            with self.subTest(name=name,head=content[:50]):
                self.assertRaises(ValueError,banks.upload,dict(name=name,content=content))
        self.assertFalse(banks.BANKS.exists())

    def test_comparison(self):
        a=result(dataset="dialogue",count=2)
        b=result(2,dataset="dialogue",count=2,model="3b")
        b["rows"].reverse()
        self.assertIn("首次触发风险",reports.render([a,b]))
        b["config"]["rounds"]=8
        self.assertRaises(ValueError,reports.render,[a,b])
        self.assertRaises(ValueError,reports.render,[a,result(3)])
        a=result()
        b=result(2)
        b["rows"][0]["id"]="another"
        self.assertRaises(ValueError,reports.render,[a,b])
        s=result(dataset="schedule")
        self.assertNotIn("单元通过率",reports.render([s]))
        self.assertRaises(ValueError,reports.render,[s,result(2,dataset="schedule",budget=120)])

    def test_queue(self):
        a,b=config(),config(model="3b")
        self.assertEqual(len(studio.batch([config(model=k) for k in studio.catalog()])),7)
        for invalid in [[],[a,a],[a,config(seed=3,model="3b")],[a]*8]:
            self.assertRaises(ValueError,self.ui.start,invalid)
        studio.HISTORY.mkdir()
        def spawn(args,**kw):
            ident=args[-1]
            (studio.HISTORY/(ident+".json")).write_text(json.dumps(dict(result(),id=ident)))
            return Mock(stdin=io.StringIO(),stdout=io.StringIO(),wait=lambda:0)
        threads=[]
        with patch.object(studio.subprocess,"Popen",side_effect=spawn),patch.object(studio.threading,"Thread",side_effect=lambda **kw:threads.append(kw) or Mock()):
            state=self.ui.start([a,b])
            self.assertRaises(ValueError,self.ui.start,b)
            for _ in range(2):
                call=threads.pop()
                call["target"](*call["args"])
                self.assertEqual(self.ui.job["id"],state["id"])
        self.assertEqual(self.ui.job["state"],"done")
        self.assertEqual(len(self.ui.job["completed"]),2)
        self.assertEqual(self.ui.history()[0]["group"],self.ui.job["completed"])
        self.assertEqual(len(list((studio.HISTORY/"reports").glob("*.html"))),3)
        self.assertIsNone(self.app.proc)

    def test_cancel_queue(self):
        proc=Mock(stdin=io.StringIO(),stdout=io.StringIO(),wait=lambda:2)
        with patch.object(studio.subprocess,"Popen",return_value=proc) as spawn,patch.object(studio.threading,"Thread") as thread:
            state=self.ui.start([config(),config(model="3b")])
            self.ui.stop({"id":state["id"]})
            self.ui.monitor(*thread.call_args.kwargs["args"])
            self.assertEqual(self.ui.job["state"],"cancelled")
            spawn.assert_called_once()
            self.assertIsNone(self.app.proc)
