import unittest
from common import *
from collections import Counter
from statistics import mean

class TestExposure(unittest.TestCase):
    def test_randomization(self):
        b=read("bank.json")
        self.assertEqual(len(b),400)
        self.assertEqual(len(set(" ".join(r["lower"].split()) for r in b)),400)
        self.assertEqual(len(set(r["id"] for r in b)),400)
        for s in SUBJECTS:
            group=[r for r in b if r["subject"]==s]
            self.assertEqual(len(group),80)
            self.assertEqual(Counter((r["member_A"],r["split"]) for r in group),
                             {(i,f):20 for i in (0,1) for f in ("cal","test")})
        for i in range(200):
            x,y=[r for r in b if r["pair"]==i]
            self.assertEqual((x["subject"],x["gold"],x["split"]),(y["subject"],y["gold"],y["split"]))
            self.assertNotEqual(x["member_A"],y["member_A"])
        for r in b:self.assertEqual(r["member_A"]+r["member_B"],1)

    def test_local_source_hashes(self):
        if not (ROOT/"data/raw").exists():
            self.skipTest("Raw source shards are excluded from the release")
        for src in read("sources.json"):
            path=ROOT/"data/raw"/(src["subject"]+".parquet")
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),src["sha256"])
    def test_exposure(self):
        b=read("bank.json")
        for branch in "AB":
            hist=read(branch+"_history.json")
            ids=sorted(r["id"] for r in b if r["member_"+branch])
            self.assertEqual(len(hist),12)
            for h in hist:self.assertEqual(sorted(h["ids"]),ids)
            self.assertLess(read(branch+"12_check.json")["diff"],.001)
        self.assertEqual(read("run.json")["bank"],fingerprint(b))
        self.assertGreater(read("validation.json")["corr"],.97)
    def test_accuracy(self):
        b=read("bank.json")
        lookup={x["id"]:x for x in b}
        for e in (0,1,4,12):
            cond={i:{} for i in (0,1)}
            for branch in "AB":
                raw=read((branch+str(e) if e else "base")+".json")
                self.assertEqual(len(raw),800)
                for r in raw:
                    if r["form"]!="original":continue
                    x=lookup[r["id"]]
                    cond[x["member_"+branch]][r["id"]]=int(r["logits"].index(max(r["logits"]))==x["gold"])
            row=next(x for x in read("summary.json")["accuracy"] if x["epoch"]==e and x["subject"]=="all" and x["branch"]=="both")
            self.assertEqual(len(cond[0]),400)
            self.assertEqual(len(cond[1]),400)
            self.assertAlmostEqual(row["trained"],sum(cond[1].values())/4)
            self.assertAlmostEqual(row["holdout"],sum(cond[0].values())/4)
            self.assertAlmostEqual(row["mixed"]-row["holdout"],row["gap"]/2)
            self.assertAlmostEqual(row["gap"],(row["gained"]-row["lost"])/4)
    def test_detection(self):
        with (HERE/"trials.csv").open(encoding="utf-8-sig") as f:rows=list(csv.DictReader(f))
        self.assertEqual(len(rows),3200)
        for r in read("summary.json")["detectors"]:
            k=r["method"]
            if r["branch"]=="both" or k not in ("P","C","G"):continue
            sets=[[],[]]
            for x in rows:
                if x["branch"]!=r["branch"] or x["split"]!="test" or int(x["epoch"])!=r["epoch"]:continue
                sets[int(x["member"])].append(float(x[k]))
            n,p=sets
            self.assertEqual(len(n),100)
            self.assertEqual(len(p),100)
            self.assertAlmostEqual(mean((a>b)+.5*(a==b) for a in p for b in n),r["auc"])
            self.assertEqual(sum(a>r["threshold"] for a in p),r["tp"])
            self.assertEqual(sum(a>r["threshold"] for a in n),r["fp"])
if __name__=="__main__":unittest.main()
