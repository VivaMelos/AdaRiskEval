import unittest
from compare import *

def table(name):
    with (ROOT/(name+".csv")).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def load(name):return json.loads((ROOT/name).read_bytes())

class Check(unittest.TestCase):
    def test_inputs(self):
        data=table("scores")
        bank={r["id"]:r for r in read("bank.json")}
        self.assertEqual(len(data),1600)
        for epoch in EPOCHS:
            raw={(r["id"],r["form"]):r for r in read(f"epoch{epoch}.json")["results"]}
            rows=[r for r in data if int(r["epoch"])==epoch]
            self.assertEqual(set(r["id"] for r in rows),set(bank))
            for r in rows:
                i=r["id"]
                self.assertEqual(int(r["member"]),bank[i]["member"])
                self.assertEqual(r["split"],bank[i]["split"])
                loss=lambda k:raw[i,k]["nll"]
                self.assertAlmostEqual(float(r["P"]),-loss("original"))
                self.assertAlmostEqual(float(r["C"]),loss("lower")-loss("original"))
                self.assertAlmostEqual(float(r["S"]),(loss("rewrite1")+loss("rewrite2"))/2-loss("original"))
    def test_auc(self):
        scores=table("scores")
        for row in table("summary"):
            k=row["method"]
            a,b=[[float(r[k]) for r in scores if r["split"]=="test" and r["epoch"]==row["epoch"] and int(r["member"])==j] for j in (1,0)]
            self.assertEqual((len(a),len(b)),(100,100))
            self.assertAlmostEqual(sum((u>v)+.5*(u==v) for u in a for v in b)/10000,float(row["auc"]))
            pts=load("results.json")["curves"][row["epoch"]][k]
            self.assertAlmostEqual(sum((x2-x1)*(y1+y2)/20000 for (x1,y1),(x2,y2) in zip(pts,pts[1:])),float(row["auc"]))
    def test_budget(self):
        data=table("scores")
        for row in table("thresholds"):
            k,b=row["method"],int(row["budget"])
            sub=[x for x in data if x["epoch"]==row["epoch"]]
            cut=float(row["threshold"])
            self.assertLessEqual(sum(float(x[k])>cut for x in sub if x["member"]=="0" and x["split"]=="cal"),b)
            p,n=[[float(x[k]) for x in sub if int(x["member"])==m and x["split"]=="test"] for m in (1,0)]
            self.assertEqual(sum(v>cut for v in p),int(row["test_tp"]))
            self.assertEqual(sum(v>cut for v in n),int(row["test_fp"]))
            self.assertEqual(sum(v>sorted(n,reverse=True)[b] for v in p),int(row["roc_tp"]))
    def test_no_test_label_input(self):
        rows=getrows(read("bank.json"),0,{})
        cal,test=split(rows,"cal"),split(rows,"test")
        self.assertFalse({r["pair"] for r in cal}&{r["pair"] for r in test})
        for method in METHODS:
            orig=detector(cal,test,method)
            flipped=detector(cal,[dict(x,member=1-x["member"]) for x in test],method)
            for a,b in zip(orig[:2],flipped[:2]):np.testing.assert_array_equal(a,b)
            self.assertEqual(orig[2],flipped[2])
    def test_legacy(self):
        ref={str(x["epoch"]):x for x in read("stats.json")}
        for r in table("previous"):
            z=ref[r["epoch"]][{"P":"low","C":"high","joint":"joint"}[r["method"]]]
            self.assertEqual((int(r["original_tp"]),int(r["original_fp"])),(z["tp"],z["fp"]))
if __name__=="__main__":unittest.main()
