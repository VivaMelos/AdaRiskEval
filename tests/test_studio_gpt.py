"""Local tests for the generation pipeline. No sign-in, inference or network."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from types import SimpleNamespace
from threading import Lock
from io import StringIO
import time
from unittest.mock import patch, Mock

from adariskeval.web import studio
from adariskeval.web import studio_worker
from adariskeval.web import studio_gpt as g
from adariskeval.web.studio_examples import example
from adariskeval.web.studio_report import render
from tests.test_studio_extensions import result, config


class GPTTests(unittest.TestCase):
    def setUp(self):
        t=TemporaryDirectory()
        self.addCleanup(t.cleanup)
        folder=patch.object(g,"FOLDER",Path(t.name))
        folder.start()
        self.addCleanup(folder.stop)
        drafts=patch.object(g,"_drafts",{})
        drafts.start()
        self.addCleanup(drafts.stop)
        self.spec={"subject":"formal_logic","count":2}
        self.source=g.read_source(self.spec)
        self.raw=dict(items=[dict(id=c["id"],question=f"Distinct test question number {i}?",
                                 options=["first","second","third","fourth"],answer="C",
                                 explanation="<test>") for i,c in enumerate(self.source)])
        self.review=dict(items=[dict(id=c["id"],answer="C",unique=True,same_topic=True) for c in self.source])

    def test_generation(self):
        job=g.Generator()
        with patch.object(g,"account",return_value="connected"),patch.object(job,"call",side_effect=[(self.raw,"gpt-test"),(self.review,"gpt-test")]) as call:
            job.work(self.spec)
        self.assertEqual(job.state["state"],"done")
        key=job.state["dataset"][0]
        self.assertTrue(job.state["temporary"])
        self.assertFalse(list(g.FOLDER.glob("*.json")))
        self.assertIn(key,studio.Studio(None).options()["drafts"])
        description=g.load(key)["description"]
        self.assertEqual(description["source_dataset"],"MMLU")
        self.assertIn("形式逻辑",description["source"])
        self.assertIn("迁移",description["purpose"])
        self.assertEqual(description["topics"][0]["source_id"],self.source[0]["id"])
        self.assertIn("谓词参数",description["topics"][0]["objective"])
        self.assertEqual(call.call_count,2)
        second=call.call_args_list[1].args[0]
        self.assertNotIn("<test>",second)
        self.assertNotIn('"answer":',second)
        self.assertNotIn('"gold":',second)
        self.assertNotIn('"group":',second)
        self.assertIn(job.state["dataset"],studio.Studio(None).options()["sets"])
        cfg=dict(dataset=key,count=2,seed=0)
        question=example(dict(cfg,rounds=5,arm="feedback",method="adaptive",budget=60,index=0))
        self.assertEqual(question["new_options"]["ABCD".index(question["gold"])],"third")
        self.assertEqual(question["objective"],description["topics"][0]["objective"])
        r=result(**cfg)
        self.assertIn("retest",r)
        self.assertEqual(r["rows"][0]["explanation"],"<test>")
        self.assertIn("&lt;test&gt;",render([r]))
        self.assertRaises(ValueError,config,dataset=key,count=1,seed=0)
        self.assertRaises(ValueError,config,dataset=key,count=2,seed=1)
        self.assertRaises(ValueError,job.save,{"key":key,"cards":[]})
        job.save({"key":key})
        self.assertNotIn(key,g.drafts())
        self.assertEqual(g.load(key)["description"],description)
        self.assertEqual(json.loads((g.FOLDER/(key+".json")).read_bytes())["description"],description)
        self.assertRaises(ValueError,job.save,{"key":key})
        (g.FOLDER/(key+".json")).write_text("{}")
        self.assertRaises(ValueError,g.load,key)

    def test_temporary_evaluation(self):
        job=g.Generator()
        view=studio.Studio(SimpleNamespace(generator=job,lock=Lock(),proc=None))
        with patch.object(g,"account",return_value="connected"),patch.object(job,"call",side_effect=[(self.raw,"gpt-test"),(self.review,"gpt-test")]):
            job.work(self.spec)
        key=job.state["dataset"][0]
        cfg=config(dataset=key,count=2,seed=0)
        ident="20261228000000000000"
        row=result(dataset=key,count=2,seed=0)
        with patch.object(studio,"HISTORY",g.FOLDER),patch.object(studio_worker,"HISTORY",g.FOLDER),patch("sys.stdout",new_callable=StringIO) as out:
            studio_worker.save_result(dict(cfg,label="test"),SimpleNamespace(device="cpu"),row,ident,time.perf_counter(),"")
            self.assertTrue(out.getvalue().startswith("@@temporary "))
            memory=json.loads(out.getvalue().removeprefix("@@temporary "))
            self.assertTrue(memory["temporary"])
            self.assertFalse(list(g.FOLDER.iterdir()))
            view.temporary[ident]=memory
            self.assertTrue(view.history()[0]["temporary"])
            self.assertIn("临时报告",view.visual([ident]))
            self.assertIn("MMLU",view.visual([ident]))
            view.discard({"key":key})
            self.assertEqual(view.history(),[])
            self.assertRaises(ValueError,g.load,key)
            self.assertFalse(list(g.FOLDER.iterdir()))

    def test_legacy_pack(self):
        legacy=dict(version=1,subject="formal_logic",model="gpt",cards=self.source)
        key=g.persist(legacy)
        self.assertEqual(g.load(key)["description"]["source_dataset"],"MMLU")
        self.assertEqual(json.loads((g.FOLDER/(key+".json")).read_bytes()),legacy)

    def test_objectives_cover_all_topics(self):
        info=g.describe(g.retest.sample(dict(dataset="retest",count=40,seed=0)))
        self.assertEqual(len(info["topics"]),40)
        self.assertTrue(all(t["objective"].endswith("？") for t in info["topics"]))

    def test_disagreement(self):
        job=g.Generator()
        self.review["items"][1]["answer"]="D"
        with patch.object(g,"account",return_value="connected"),patch.object(job,"call",side_effect=[(self.raw,"gpt"),(self.review,"gpt")]*2) as call:
            job.work(self.spec)
        self.assertEqual(call.call_count,4)
        self.assertEqual(job.state["state"],"error")
        self.assertIn("盲答",job.state["message"])
        self.assertTrue(job.state["retryable"])
        self.assertFalse(list(g.available()))

    @staticmethod
    def simulated(text,schema):
        inputs=json.loads(text.split("\n",1)[1])
        if schema==g.WRITE:
            items=[dict(id=c["id"],question="An original scenario for "+c["id"]+"?",
                        options=["first","second","third","fourth"],answer="B",explanation="第二个内容正确") for c in inputs]
        else:
            items=[dict(id=c["id"],answer="B",unique=True,same_topic=True) for c in inputs]
        return dict(items=items),"gpt-test"

    def test_100_cards_reuse_and_report(self):
        for subject,capacity in g.limits()["capacity"].items():
            spec=dict(subject=subject,count=100)
            sources=g.read_source(spec)
            self.assertEqual(len({x["id"] for x in sources}),100)
            self.assertEqual(len({x["source_id"] for x in sources}),capacity)
            for a,b in zip(sources[::2],sources[1::2]):
                self.assertEqual((a["group"],b["group"]),("flag","control"))
                self.assertEqual(a["pair"],b["pair"])
        job=g.Generator()
        with patch.object(g,"account",return_value="connected"),patch.object(job,"call",side_effect=self.simulated) as call:
            job.work(dict(subject="all",count=100))
        self.assertEqual(call.call_count,20)
        self.assertEqual(job.state["completed"],100)
        key=job.state["dataset"][0]
        pack=g.load(key)
        self.assertEqual(len(pack["batches"]),10)
        self.assertEqual(pack["description"]["distinct_sources"],38)
        self.assertEqual(pack["cards"][38]["source_id"],pack["cards"][0]["id"])
        self.assertIn("An original scenario",call.call_args_list[6].args[0])
        r=result(dataset=key,count=100,seed=0)
        self.assertEqual(r["calls"],200)
        self.assertEqual(render([r]).count("<details>"),100)
        job.save(dict(key=key))
        self.assertEqual(pack,g.load(key))

    def test_failed_batch_resume_and_partial(self):
        for resume in (True,False):
            job=g.Generator()
            job.state["id"]="first"
            calls=[]
            def flaky(text,schema):
                calls.append(job.status())
                if len(calls)==3:
                    raise ValueError("simulated outage")
                return self.simulated(text,schema)
            with patch.object(g,"account",return_value="connected"),patch.object(job,"call",side_effect=flaky):
                job.work(dict(self.spec,count=12))
                self.assertEqual(job.state["state"],"error")
                self.assertEqual(job.state["completed"],8)
                self.assertEqual(job.state["batch"],2)
                self.assertRaises(ValueError,job.retry,{"id":"stale"})
                if resume:
                    with patch.object(g.threading,"Thread") as thread:
                        job.retry({"id":"first"})
                        job.work(*thread.call_args.kwargs["args"])
                    self.assertEqual(len(calls),5)
                    self.assertEqual(calls[3]["completed"],8)
                else:
                    job.use_completed({"id":"first"})
                    self.assertEqual(len(calls),3)
            self.assertEqual(job.state["state"],"done")
            data=g.load(job.state["dataset"][0])
            self.assertEqual(len(data["cards"]),12 if resume else 8)
            self.assertEqual(data["requested"],12)

    def test_cross_batch_duplicate_retried(self):
        job=g.Generator()
        calls=[]
        def duplicate(text,schema):
            calls.append(job.status())
            raw,model=self.simulated(text,schema)
            if len(calls)==3:
                raw["items"][0]["question"]=job.cards[0]["new"]
            return raw,model
        with patch.object(g,"account",return_value="connected"),patch.object(job,"call",side_effect=duplicate):
            job.work(dict(self.spec,count=10))
        self.assertEqual(job.state["completed"],10)
        self.assertEqual([x["attempt"] for x in calls],[1,1,1,2,2])
        self.assertEqual(len(g.drafts()),1)

    def test_incomplete_and_repeated(self):
        for changes in [dict(id="x"),dict(question=self.source[0]["original"]),dict(answer="E"),
                        dict(options=["yes"," YES ","no","maybe"]),dict(explanation="")]:
            data=deepcopy(self.raw)
            data["items"][0].update(changes)
            self.assertRaises(ValueError,g.validate,data,self.source)
        self.assertRaises(ValueError,g.load,"../test")
        for subj in g.retest.SUBJECTS:
            data=g.read_source(dict(subject=subj,count=6))
            self.assertEqual(len(data),6)
            self.assertTrue(all(c["pair"]!=153 for c in data))
            self.assertEqual([c["group"] for c in data],["flag","control"]*3)
        for spec in (dict(subject="all",count=True),dict(subject="all",count=3),dict(subject="all",count=102),
                     dict(subject="all",count=0),dict(subject="all",count=4.5),
                     dict(subject="other",count=2),dict(self.spec,prompt="extra")):
            self.assertRaises(ValueError,g.read_source,spec)

    def test_account_and_privacy(self):
        with patch.object(g,"executable",return_value=["codex"]),patch.object(g.subprocess,"run") as run:
            for output,status,rc in [(b"Logged in using ChatGPT","connected",0),
                                     (b"Logged in using an API key: redacted","api_key",0),
                                     (b"Not logged in","signed_out",1)]:
                run.return_value=Mock(stdout=output,returncode=rc)
                self.assertEqual(g.account(),status)
        with patch.dict(g.os.environ,{"OPENAI_API_KEY":"secret","CODEX_API_KEY":"secret","OPENAI_BASE_URL":"https://example.org"}):
            self.assertFalse(set(g.environment()) & {"OPENAI_API_KEY","CODEX_API_KEY","OPENAI_BASE_URL"})
        job=g.Generator()
        self.assertRaises(ValueError,job.login,{"password":"x"})
        with patch.object(g,"account",return_value="signed_out"),patch.object(job,"call") as call:
            job.work(self.spec)
            call.assert_not_called()
            self.assertEqual(job.state["state"],"error")
        job.state=dict(state="writing",id="x")
        job.process=Mock()
        job.process.poll.return_value=None
        self.assertRaises(ValueError,job.stop,{"id":"stale"})
        job.stop({"id":"x"})
        job.process.kill.assert_called_once()
        self.assertTrue(job.cancelled)
