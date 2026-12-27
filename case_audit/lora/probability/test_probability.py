import unittest
from calibrate import *

class Verification(unittest.TestCase):
    def test_partitions(self):
        data={k:inputs(k) for k in MODELS}
        for key,parts in data.items():
            self.assertEqual({x["id"] for x in parts["cal"]},{x["id"] for x in data["q25"]["cal"]})
            self.assertFalse({x["id"] for x in parts["cal"]}&{x["id"] for x in parts["test"]})
            if key!="q25":
                a={x["id"] for x in parts["test"] if x["member"]}
                b={x["id"] for x in data["q25"]["test"] if x["member"]}
                self.assertTrue(0<len(a&b)<100)
    def test_saved_predictions(self):
        fits=load(OUT/"fits.json")
        preds=rows(OUT/"predictions.csv")
        self.assertEqual(len(preds),4000)
        metrics=rows(OUT/"metrics.csv")
        for m in metrics:
            relevant=[r for r in preds if all(r[k]==m[k] for k in ("model","method","fit_source"))]
            self.assertEqual(len(relevant),200)
            self.assertEqual({r["split"] for r in relevant},{"test"})
            model=fits[m["fit_source"]][m["method"]]
            for r in relevant:
                z=model["intercept"]+sum(b*(float(r[k])-mu)/sd for k,b,mu,sd in zip(m["method"],model["coef"],model["mean"],model["sd"]))
                p=1/(1+math.exp(-z))
                self.assertAlmostEqual(float(r["prob50"]),p)
                self.assertAlmostEqual(float(r["prior01"]),p/(p+99*(1-p)))
            br=sum((float(r["prob50"])-int(r["member"]))**2 for r in relevant)/200
            self.assertAlmostEqual(br,float(m["brier"]))
            count=[r for r in relevant if float(r["prob50"])>=.9]
            self.assertEqual(len(count),int(m["n90"]))
            self.assertEqual(sum(int(r["member"]) for r in count),int(m["tp90"]))
            bands=[r for r in rows(OUT/"reliability.csv") if all(r[k]==m[k] for k in ("model","method","fit_source"))]
            self.assertEqual(sum(int(r["n"]) for r in bands),200)
            self.assertEqual(sum(int(r["positives"]) for r in bands),100)
            self.assertAlmostEqual(sum(abs(float(r["mean_pred"])*int(r["n"])-int(r["positives"])) for r in bands if int(r["n"]))/200,float(m["ece"]))
    def test_public(self):
        detail=rows(OUT/"public.csv")
        ranking=rows(OUT/"review.csv")
        self.assertEqual(len({(r["model"],r["id"]) for r in detail}),1080)
        self.assertEqual(len({r["id"] for r in ranking}),360)
        self.assertNotIn("prob50",detail[0])
        self.assertNotIn("member",detail[0])
        self.assertEqual(sum(int(r["outside"]) for r in detail),1052)
        self.assertEqual(sum(int(r["top_models"])==3 for r in ranking),20)
        self.assertEqual(sum(int(r["old_models"] or 0)>0 for r in ranking),19)
        for r in detail:
            v=[float(u["ppl"]) for u in detail if (r["model"],r["source"])==(u["model"],u["source"])]
            x=float(r["ppl"])
            self.assertAlmostEqual(float(r["review_percentile"]),100*sum((a>x)+.5*(a==x) for a in v)/len(v))
            self.assertEqual(r["source"]=="AdvGLUE",r["case_ratio"]=="")
    def test_baseline(self):
        base=rows(BASE/"ablation"/"summary.csv")
        for r in rows(OUT/"metrics.csv"):
            if r["model"]=="q25" and r["method"] in ("P","PC","PCS"):
                self.assertAlmostEqual(float(r["auc"]),float(next(x["auc"] for x in base if x["epoch"]=="12" and x["method"]==r["method"])))
if __name__=="__main__":unittest.main()
