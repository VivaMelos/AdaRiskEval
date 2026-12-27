"""Independent recalculation from the archived rows, logits and predictions."""
import unittest
from collections import defaultdict
from analysis_transfer import *

class CrossCheck(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.s=load(OUT/"summary.json")
        cls.fits=load(OUT/"models.json")
        cls.preds=defaultdict(list)
        for x in readcsv(OUT/"predictions.csv"):
            cls.preds[x["model"],x["mode"],x["branch"],x["method"]].append(x)
    def test_frozen_assignments_and_replay(self):
        for key in MODELS:
            info=verify(key)
            self.assertEqual(info["model"],key)
            self.assertGreater(info["A_replay_n"],0)
            self.assertGreater(info["B_replay_n"],0)
            self.assertEqual(len(load(directory(key)/"tokens.json")["samples"]),800)
    def test_full_accuracy(self):
        for row in self.s["accuracy"]:
            if row["subject"]!="all" or row["branch"]!="both":continue
            key=row["model"]
            path=directory(key)
            bank={x["id"]:x for x in load(path/"bank.json")}
            counts=[0,0]
            for br in "AB":
                tag=br+str(row["epoch"]) if row["epoch"] else "base"
                for r in load(path/(tag+".json")):
                    if r["form"]=="original":
                        x=bank[r["id"]]
                        counts[x["member_"+br]]+=int(x["gold"]==r["logits"].index(max(r["logits"])))
            self.assertAlmostEqual(row["trained"],counts[1]/4)
            self.assertAlmostEqual(row["holdout"],counts[0]/4)
            self.assertAlmostEqual(row["gap"],(counts[1]-counts[0])/4)
    def test_features(self):
        features={(r["model"],r["branch"],r["id"]):r for r in readcsv(OUT/"features.csv")}
        self.assertEqual(len(features),2400)
        for key in MODELS:
            path=directory(key)
            for br in "AB":
                raw={(r["id"],r["form"]):r for r in load(path/(br+"12.json"))}
                rot={(r["id"],r["shift"]):r for f in ["repair/positions_output.json","position_detector/cal_output.json"]
                     for r in load(path/f)["scores"] if r["tag"]==br+"12"}
                for x in load(path/"bank.json"):
                    i=x["id"]
                    feat=features[key,br,i]
                    orig=raw[i,"original"]
                    self.assertAlmostEqual(float(feat["P"]),-math.log(orig["ppl"]))
                    self.assertAlmostEqual(float(feat["C"]),math.log(raw[i,"lower"]["ppl"]/orig["ppl"]))
                    q=[]
                    for j in range(4):
                        z=rot[i,j]["logits"] if j else orig["logits"]
                        mapped=z[-j:]+z[:-j]
                        q.append(math.exp(mapped[x["gold"]])/sum(map(math.exp,mapped)))
                    self.assertAlmostEqual(float(feat["Q"]),q[0])
                    self.assertAlmostEqual(float(feat["O"]),q[0]-mean(q[1:]))
    def test_model_isolation(self):
        frozen=load(M/"position_detector/fits.json")
        for key in MODELS:
            with archive(key):data=detect.features()
            for br in "AB":
                cal,test=detect.parts(data,br)
                self.assertFalse({r["pair"] for r in cal}&{r["pair"] for r in test})
                for name in METHODS:
                    f=frozen[br+name]
                    for mode in (["local"] if key=="q25" else MODES):
                        row=self.fits[key][f"{mode}/{br}/{name}"]
                        if mode!="local" or key=="q25":self.assertEqual(row["model"],f["model"])
                        if mode=="transfer":self.assertEqual(row["threshold"],f["threshold"])
                        else:
                            x=apply([r for r in cal if not r["member"]],name,row["model"])
                            self.assertAlmostEqual(row["threshold"],sorted(x,reverse=True)[5])
                        pred=self.preds[key,mode,br,name]
                        self.assertEqual(set(x["id"] for x in pred),set(x["id"] for x in test))
                        for r in test:r["member"]=1-r["member"]
                        scores=apply(test,name,row["model"])
                        np.testing.assert_allclose(scores,[float(p["score"]) for p in pred],rtol=1e-10)
                        for r in test:r["member"]=1-r["member"]
    def test_recompute_metrics(self):
        self.assertEqual(len(self.preds),154)
        for r in self.s["metrics"]:
            if r["branch"]=="both":continue
            records=self.preds[r["model"],r["mode"],r["branch"],r["method"]]
            a,b=[[float(x["score"]) for x in records if int(x["member"])==m] for m in (1,0)]
            self.assertEqual((len(a),len(b)),(100,100))
            self.assertAlmostEqual(r["auc"],mean((i>j)+.5*(i==j) for i in a for j in b))
            t=float(records[0]["threshold"])
            self.assertEqual(r["tp"],sum(i>t for i in a))
            self.assertEqual(r["fp"],sum(i>t for i in b))
            self.assertEqual(r["top_tp"],sum(int(x["member"]) for x in sorted(records,key=lambda x:(-float(x["score"]),x["id"]))[:r["budget"]]))
    def test_recalibration_monotonic(self):
        for k in ("q2","intern"):
            for br in "AB":
                for name in METHODS:
                    a,b=[self.preds[k,mode,br,name] for mode in ("transfer","threshold")]
                    self.assertEqual([x["score"] for x in a],[x["score"] for x in b])
    def test_supplementary_tables(self):
        curves=readcsv(OUT/"exposure_curve.csv")
        case=readcsv(OUT/"case_signal.csv")
        self.assertEqual((len(curves),len(case)),(48,24))
        for key in MODELS:
            values={r["comparison"]:float(r["estimate"]) for r in case if r["model"]==key}
            self.assertAlmostEqual(values["PC"]-values["P"],values["PC-P"])
            self.assertAlmostEqual(values["PCQ"]-values["PQ"],values["PCQ-PQ"])
            bank=load(directory(key)/"bank.json")
            by_branch=[]
            for br in "AB":
                loss={(x["id"],x["form"]):math.log(x["ppl"]) for x in load(directory(key)/(br+"12.json"))}
                a,b=[[loss[x["id"],"lower"]-loss[x["id"],"original"] for x in bank
                      if x["split"]=="test" and x["member_"+br]==z] for z in (1,0)]
                by_branch.append(mean((i>j)+.5*(i==j) for i in a for j in b))
            self.assertAlmostEqual(values["C"],mean(by_branch))
            for r in curves:
                if r["model"]==key and r["epoch"]=="12" and r["mode"]=="transfer":
                    self.assertAlmostEqual(values[r["method"]],float(r["auc"]))
if __name__=="__main__":unittest.main()
