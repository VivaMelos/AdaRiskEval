import unittest
from build import *
class Check(unittest.TestCase):
    def test_forms(self):
        forms=build()
        self.assertEqual(forms,read("repair/forms.json"))
        old={x["id"]:x for x in read("bank.json")}
        stems={r["original"].strip().lower() for r in old.values()}
        for x in forms:
            self.assertNotIn(x["new"].strip().lower(),stems)
            for k in ["original","options","gold"]:
                self.assertEqual(x[k],old[x["id"]][k])
            for v in ("original","rewrite","new"):
                self.assertEqual({option_order(x,v,j)[1].index(x["gold"]) for j in range(4)},set(range(4)))
            if x["i"] in LOGIC:
                names,_,check=LOGIC[x["i"]]
                valid=[]
                for j,s in enumerate(x["new_options"]):
                    if s=="Valid":continue
                    d=dict(re.findall("([A-Z])=([TF])",s))
                    if check(*(d[t]=="T" for t in names)):valid.append(j)
                self.assertEqual(valid,[x["gold"]])
    def test_policy(self):
        a=csvread("repair/policy.csv")
        self.assertEqual(len(a),400)
        self.assertEqual(len(set(r["id"] for r in a)),200)
        for br,n,tp in [("A",35,31),("B",34,33)]:
            hit=[r for r in a if r["branch"]==br and int(r["flag"])]
            self.assertEqual(len(hit),n)
            self.assertEqual(sum(int(r["member"]) for r in hit),tp)
        for r in a:
            for k in ["new","rewrite"]:
                self.assertEqual(r["policy_"+k],r[k] if int(r["flag"]) else r["original"])
    def test_replay(self):
        for tag,n in [("",64),("positions_",200)]:
            obj=read("repair/"+tag+"output.json")
            for c in obj["checks"].values():
                self.assertEqual(c["n"],n)
                self.assertLess(c["max_logit_diff"],.2)
                self.assertLessEqual(len(c["conflicts"]),1 if tag else 0)
        gold={x["id"]:x["gold"] for x in read("bank.json")}
        true={x["id"]:x["member_A"] for x in read("bank.json")}
        counts=[0,0]
        archive={(x["id"],tag):x["pred"] for tag in ("A12","B12") for x in read(tag+".json") if x["form"]=="original"}
        for r in read("repair/positions_output.json")["scores"]:
            if r["tag"]!="base":
                m=int(true[r["id"]]==(r["tag"]=="A12"))
                pred=r["pred"] if r["shift"] else archive[r["id"],r["tag"]]
                counts[m]+=int(pred==gold[r["id"]])
        summary={r["policy"]:r for r in read("repair/positions_summary.json")}
        self.assertAlmostEqual(counts[0]/8,summary["balanced"]["holdout"])
        self.assertAlmostEqual(counts[1]/8,summary["balanced"]["trained"])
        for x in summary.values():
            self.assertAlmostEqual(x["gap"]+x["reduction"],29.5)
if __name__=="__main__":unittest.main()
