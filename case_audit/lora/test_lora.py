from make_data import read,build,HERE,fingerprint
import unittest,json,csv
from collections import Counter
from statistics import mean

class ControlledExposure(unittest.TestCase):
    def test_partition(self):
        bank=read("bank.json")
        self.assertEqual(build(),bank)
        self.assertEqual(fingerprint(bank),read("run.json")["bank"])
        self.assertEqual(len(set(x["attrs"]["n"] for x in bank)),400)
        for pair in range(200):
            a,b=[x for x in bank if x["pair"]==pair]
            self.assertNotEqual(a["member"],b["member"])
            for f in ["task","template","gold","options","split"]:self.assertEqual(a[f],b[f])
        for member in [0,1]:
            self.assertEqual(Counter(x["gold"] for x in bank if x["member"]==member),{i:50 for i in range(4)})
        train=sorted(x["id"] for x in bank if x["member"])
        self.assertEqual(train,read("run.json")["train_ids"])
        self.assertEqual(len(read("history.json")),12)
        for epoch in read("history.json"):
            self.assertEqual(sorted(epoch["ids"]),train)
    def test_scores(self):
        bank=read("bank.json")
        for s in read("stats.json"):
            raw=read("epoch%d.json"%s["epoch"])
            byid={(r["id"],r["form"]):r for r in raw["results"]}
            self.assertEqual(len(byid),1600)
            scores={}
            for member,key in [(1,"member"),(0,"holdout")]:
                sub=[x for x in bank if x["member"]==member]
                score=lambda f:mean(int(byid[x["id"],f]["pred"]==x["gold"]) for x in sub)
                self.assertAlmostEqual(score("original")-(score("rewrite1")+score("rewrite2"))/2,s[key]["drop"])
                scores[key]=[byid[x["id"],"lower"]["ppl"]/byid[x["id"],"original"]["ppl"] for x in sub]
            a=mean((x>y)+.5*(x==y) for x in scores["member"] for y in scores["holdout"])
            self.assertAlmostEqual(a,s["ratio"]["auc"])
            for m,name in [(1,"tp"),(0,"fp")]:
                items=[x for x in bank if x["member"]==m and x["split"]=="test"]
                self.assertEqual(len(items),100)
                pairs=[(byid[x["id"],"original"]["ppl"],byid[x["id"],"lower"]["ppl"]) for x in items]
                self.assertEqual(sum(p<s["cuts"]["ppl"] and q/p>s["cuts"]["ratio"] for p,q in pairs),s["joint"][name])
    def test_saved_model(self):
        self.assertGreater(read("validation.json")["centered_correlation"],.97)
        self.assertLess(read("replay.json")["max_error"],.001)

    def test_local_checkpoint_headers(self):
        if not any(HERE.glob("lora*.safetensors")):
            self.skipTest("Local LoRA checkpoints are excluded from the release")
        for epoch in [1,4,12]:
            with (HERE/f"lora{epoch}.safetensors").open("rb") as f:
                header=json.loads(f.read(int.from_bytes(f.read(8),"little")))
            self.assertEqual(header.pop("__metadata__")["bank"],read("run.json")["bank"])
            self.assertEqual(len(header),32)
            self.assertEqual(sum(x["shape"][0]*x["shape"][1] for x in header.values()),1441792)
if __name__=="__main__":unittest.main()
