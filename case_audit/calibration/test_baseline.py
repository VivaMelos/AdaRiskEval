import csv,math,unittest
from compare_ppl import ROOT,FOLDERS,SOURCES,bank,summarize,read,quantile
from extra import extra

class Baseline(unittest.TestCase):
    def test_split(self):
        b=bank()
        self.assertEqual(len(b),1272)
        self.assertEqual(len({x["text"].lower() for x in b if x["split"]!="public"}),912)
        self.assertEqual(sum(x["split"]=="public" and x["text"]!=x["text"].lower() for x in b),288)
        for src in SOURCES:
            use=lambda split:{x["template"] for x in b if x["split"]==split and x["source"]==src}
            self.assertFalse(use("holdout")&use("cal"))
            self.assertGreater(len(use("holdout")),0)

    def test_recompute(self):
        self.assertEqual(quantile(list(range(1,109)),.05),6)
        self.assertEqual(quantile(list(range(1,109)),.95),103)
        for k in FOLDERS:
            s,rows=summarize(k,bank())
            self.assertEqual(len(s),18)
            for x in rows:
                self.assertAlmostEqual(x["ratio"],x["lower_ppl"]/x["ppl"])
                if x["source"]=="AdvGLUE":
                    self.assertEqual(x["ratio"],1)
                    self.assertEqual(x["joint"],"")
                else:
                    self.assertEqual(x["joint"],x["low"]*x["high"])

    def test_independent_replay(self):
        for key in FOLDERS:
            old=read(ROOT.parent/(key+".json"))
            output=read(ROOT/(key+".json"))
            self.assertEqual(old["meta"]["revision"],output["meta"]["revision"])
            for x in old["items"]:
                for t in ("original","lower"):
                    z=output["scores"][x["id"]][t]
                    self.assertEqual(z["n"],x["stats"][t]["n"])
                    self.assertTrue(math.isclose(z["nll"],x["stats"][t]["nll"],rel_tol=1e-4))

    def test_extra(self):
        z=extra()
        self.assertEqual(len({r["text"] for r in z}),200)
        self.assertEqual(sum(r["split"]=="cal" for r in z),150)
        with (ROOT/"followup.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),3)
            for row in rows:
                self.assertEqual(int(row["joint"]),int(float(row["original_ppl"])<float(row["cut_ppl"])
                                                   and float(row["ratio"])>float(row["cut_ratio"])))

if __name__=="__main__":
    unittest.main()
