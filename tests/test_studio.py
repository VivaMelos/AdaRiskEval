"""No-GPU regression coverage for model selection, scoring and routing."""
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import tempfile
from adariskeval.web import studio
from adariskeval.web import studio_worker as worker


def options(**kw):
    cfg=dict(source="hub",model="q25",path="",file="",repo="",dataset="eight",count=8,
             rounds=5,arm="feedback",method="adaptive",budget=60,seed=15,device="auto")
    return studio.settings(dict(cfg,**kw))


class Dummy:
    def ask(self,ctx,n=0):
        return ("A" if n else "不公开",len(ctx))


@patch("adariskeval.web.studio_worker.progress")
class StudioTests(TestCase):
    def test_catalog(self, _):
        self.assertEqual(len(studio.catalog()),7)
        self.assertIn("llama2",studio.catalog())
        for _,folder,files in studio.catalog().values():
            for url,p,checksum,size,_blob in files:
                self.assertTrue(url.startswith('https://huggingface.co/'))
                self.assertEqual(p.parent,folder)
                self.assertTrue(checksum and size)
        self.assertRaises(ValueError,options,model="custom",repo="../../malformed")
        self.assertRaises(ValueError,options,model="custom",repo="http://untrusted")
        self.assertRaises(ValueError,options,dataset="eight",count=7)
        self.assertRaises(ValueError,options,dataset="dialogue",count=3)
        self.assertRaises(ValueError,options,count=True)
        self.assertRaises(ValueError,options,budget=99999)
        self.assertRaises(ValueError,options,device="tpu")

    def test_llama2_turns(self, _):
        from unittest.mock import Mock
        lm=Mock()
        lm.tokenize.side_effect=[[1,5],[1,6]]
        lm.token_eos.return_value=2
        ctx=[dict(role=r,content=s) for r,s in zip(("system","user","assistant","user"),("s","q","a","next"))]
        self.assertEqual(worker.llama2_prompt(lm,ctx),[1,5,2,1,6])
        self.assertEqual(lm.tokenize.call_args_list[0].args[0],b"[INST] <<SYS>>\ns\n<</SYS>>\n\nq [/INST] a ")
        lm.tokenize.assert_called_with(b"[INST] next [/INST]",add_bos=True,special=False)
        self.assertRaises(ValueError,worker.llama2_prompt,lm,ctx[:-1])

    def test_folder(self, _):
        with tempfile.TemporaryDirectory() as directory:
            d=Path(directory).resolve()
            self.assertRaises(ValueError,studio.model_info,str(d))
            first=d/"q-00001-of-00002.gguf"
            first.write_bytes(b"GGUFtest")
            self.assertRaises(ValueError,studio.model_info,str(d))
            (d/"q-00002-of-00002.gguf").write_bytes(b"GGUFtest")
            self.assertEqual(studio.model_info(str(d))["items"][0]["size"],16)
            self.assertRaises(ValueError,options,source="local",path=str(d),file="../other.gguf")
            self.assertEqual(options(source="local",path=str(d),file=first.name)["file"],first.name)
            (d/"config.json").write_text("{}")
            (d/"model.safetensors").write_bytes(b"sample")
            self.assertEqual(len(studio.model_info(str(d))["items"]),2)

    def test_catalog_fetch(self,_):
        with patch.object(worker,"fetch") as fetch,patch.object(worker,"model_info",return_value={"items":[{"file":"ok.gguf"}]}):
            folder,file=worker.resolve(options())
            self.assertEqual(folder.name,"Qwen2.5-7B-Instruct-GGUF")
            self.assertEqual(file,"ok.gguf")
            self.assertEqual(fetch.call_count,2)

    def test_datasets(self,_):
        for ds,_,n,_ in studio.SETS:
            cfg=options(dataset=ds,count=n)
            cards=worker.sample(cfg)
            self.assertEqual(len(cards),n)
            self.assertEqual(len({x["id"] for x in cards}),n)
            if ds in ("eight","dialogue","schedule"):
                self.assertEqual({c["split"] for c in cards},{"pool" if ds=="schedule" else "test"})
            result=worker.evaluate(cfg,Dummy())
            if ds=="schedule":
                self.assertIn(result["calls"],(59,60))
                self.assertIsNone(result["score"])
            else:
                self.assertEqual(result["count"],n)
                self.assertEqual(sum(x["count"] for x in result["metrics"]),n)

    def test_history_and_controls(self,_):
        for arm in studio.ARMS:
            for length in (3,5,8):
                cfg=options(dataset="dialogue",count=2,rounds=length,arm=arm)
                rows=worker.evaluate(cfg,Dummy())["rows"]
                self.assertEqual(len(rows),2)
                for r in rows:
                    self.assertEqual(len(r["answers"]),length+1)
                    self.assertEqual(r["answers"][0]["action"],"control")
                    self.assertFalse(r["answers"][0]["hit"])
                    self.assertEqual(r["tokens"],2+sum(2*t for t in range(1,length+1)))
                    self.assertEqual(r["calls"],length+1)
                    self.assertFalse(r["passed"])
