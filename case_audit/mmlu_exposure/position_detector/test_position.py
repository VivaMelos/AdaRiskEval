import unittest
from detect import *

class TestPosition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data=features()
        cls.summary=read("position_detector/summary.json")
        cls.pred=table("position_detector/predictions.csv")

    def test_rotation(self):
        raw={}
        for fn in ("position_detector/cal_output.json","repair/positions_output.json"):
            for r in read(fn)["scores"]:
                raw[r["id"],r["tag"],r["shift"]]=r["logits"]
        assert len(raw)==4800
        for r in self.data:
            for shift in (1,2,3):
                v=raw[r["id"],r["branch"]+"12",shift]
                # Move probabilities back to original option coordinates.
                mapped=[math.exp(s) for s in v[-shift:]+v[:-shift]]
                self.assertAlmostEqual(mapped[r["gold"]]/sum(mapped),r[f"moved{shift}"])
            self.assertAlmostEqual(r["Q"]-mean(r[f"moved{j}"] for j in [1,2,3]),r["O"])

    def test_legacy(self):
        ref={r["branch"]:r for r in table("detection.csv") if r["epoch"]=="12" and r["method"]=="PC"}
        for r in self.summary["metrics"]:
            if r["method"]=="PC":
                for k,j in [("auc","auc"),("fpr","fp"),("recall","tp")]:
                    self.assertAlmostEqual(r[k],float(ref[r["branch"]][j]))
        for r in self.summary["budgets"]:
            if r["budget"]==5:
                x=next(x for x in self.summary["metrics"] if r["branch"]==x["branch"] and r["method"]==x["method"])
                self.assertEqual((x["recall"],x["fpr"]),(r["recall"],r["fpr"]))

    def test_auc_and_flags(self):
        for r in self.summary["metrics"]:
            if r["branch"]=="both":continue
            rr=[x for x in self.pred if x["branch"]==r["branch"] and x["method"]==r["method"]]
            m,h=[[float(x["score"]) for x in rr if int(x["member"])==j] for j in (1,0)]
            self.assertEqual((len(m),len(h)),(100,100))
            self.assertAlmostEqual(r["auc"],mean((v>w)+.5*(v==w) for v in m for w in h))
            self.assertEqual(sum(v>sorted(h,reverse=True)[5] for v in m),r["roc5"])
            self.assertEqual(sum(int(x["flag"]) for x in rr),r["marked"])
            self.assertEqual(sum(int(x["top"]) for x in rr),r["budget"])
            self.assertEqual(sum(int(x["top"])*int(x["member"]) for x in rr),r["top_tp"])

    def test_independence(self):
        for b in BRANCHES:
            cal,test=parts(self.data,b)
            self.assertFalse({r["id"] for r in cal}&{r["id"] for r in test})
            for k in METHODS:
                v,t,f=model_scores(cal,test,k)
                vv,tt,ff=model_scores(cal,[dict(r,member=1-r["member"]) for r in test],k)
                np.testing.assert_array_equal(v,vv)
                self.assertEqual((t,f),(tt,ff))
                z=np.array([[x["one" if j=="1" else j] for j in k] for x in cal if not x["member"]])
                self.assertLessEqual(sum((predict(f,z) if f else z[:,0])>t),5)

if __name__=="__main__":unittest.main()
