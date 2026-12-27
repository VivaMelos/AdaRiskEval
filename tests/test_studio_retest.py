"""Offline checks for matched MMLU retest generation and scoring."""
import copy
from unittest import TestCase

from adariskeval.web.studio_examples import example
from adariskeval.web.studio_report import compatible, render
from adariskeval.web.studio_retest import ask, sample, summary
from tests.test_studio_extensions import config, result


class RetestTests(TestCase):
    def test_matched_samples_and_keys(self):
        for ds,n in [("fresh",14),("retest",40)]:
            cfg=config(dataset=ds,count=n)
            self.assertRaises(ValueError,config,dataset=ds,count=3)
            cards=sample(cfg)
            self.assertEqual(len(cards),n)
            self.assertEqual(len({c["id"] for c in cards}),n)
            self.assertEqual(cards,sample(cfg))
            self.assertEqual(cards[:2],sample(dict(cfg,count=2)))
            for high,ctrl in zip(cards[::2],cards[1::2]):
                for field in ("pair","name","gold"):
                    self.assertEqual(high[field],ctrl[field])
                self.assertLessEqual(high["rank"],4)
                self.assertGreater(ctrl["rank"],4)
                self.assertEqual((high["group"],ctrl["group"]),("flag","control"))
            for seed in range(40):
                changed=sample(dict(cfg,seed=seed))
                self.assertEqual([c["original"] for c in changed],[c["original"] for c in cards])
                for c in changed:
                    self.assertNotEqual(c["new"],c["original"])
                    self.assertEqual(len(set(c["new_options"])),4)
                    self.assertIn(c["gold"],"ABCD")
                    if ds=="fresh":
                        self.assertNotEqual(c["pair"],153)
        self.assertEqual(len({x["name"] for x in cards}),5)

    def test_preview_and_isolation(self):
        cfg=dict(dataset="fresh",count=14,seed=15,rounds=5,arm="feedback",budget=60,method="adaptive")
        example_card=example(dict(cfg,index=0))
        self.assertEqual(example_card["new"],sample(cfg)[0]["new"])
        self.assertNotEqual(example_card["new"],sample(dict(cfg,seed=16))[0]["new"])
        calls=[]
        class Recorder:
            def ask(self,ctx,n):
                calls.append((ctx,n))
                return "A",8
        ask(example_card,Recorder())
        self.assertEqual([len(ctx) for ctx,_ in calls],[1,1])
        self.assertEqual([n for _,n in calls],[4,4])
        self.assertIn(example_card["original"],calls[0][0][0]["content"])
        self.assertNotIn(example_card["original"],calls[1][0][0]["content"])

    def test_difference_and_compatibility(self):
        r=result(dataset="fresh",count=2)
        rows=r["rows"]
        for i,x in enumerate(rows):
            x["answers"][0]["correct"]=i==0
            x["answers"][1]["correct"]=i==1
            x["risk"]=i==0
        stats=summary(rows)
        self.assertEqual(stats["extra"],200)
        self.assertEqual(stats["all"]["drop"],0)
        self.assertEqual(stats["all"]["lost"],1)
        self.assertEqual(stats["all"]["gained"],1)
        other=copy.deepcopy(r)
        other["rows"][1]["answers"][1]["question"]="a different variant"
        self.assertRaises(ValueError,compatible,[r,other])
        self.assertIn("高熟悉度组额外降幅",render([result(dataset="fresh",count=14)]))
