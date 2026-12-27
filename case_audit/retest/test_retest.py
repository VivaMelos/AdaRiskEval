"""Run with python -B case_audit/retest/test_retest.py after paired_report.py."""
import itertools
import unittest
import forms
from match_items import HERE, CAL, csvrows, read, matches
from paired_report import BANK, X, PAIRS, MODELS

class Check(unittest.TestCase):
    @unittest.skipUnless((forms.BANK.parents[2]/"data/raw/popqa.csv").is_file(),
                         "Rebuilding the pool requires the local PopQA source")
    def test_rebuild_pool(self):
        self.assertEqual(forms.build(),BANK)

    def test_match(self):
        self.assertEqual(len(set(x["forms"]["original"]["prompts"][0] for x in BANK)),38)
        reference={r["id"]:r for r in csvrows(CAL/"review.csv")}
        self.assertEqual({x["id"] for x in BANK if x["side"]=="flag"},
                         {i for i,r in reference.items() if int(r["joint_models"])})
        for pair in matches():
            a,b=X[pair["flag"]],X[pair["control"]]
            self.assertEqual((a["source"],a["group"]),(b["source"],b["group"]))
            self.assertFalse(int(reference[b["id"]]["matched_models"]))
            self.assertFalse(int(reference[b["id"]]["joint_models"]))
        self.assertEqual(len(read(HERE/"replacements.json")),19)

    def test_rewrite(self):
        for x in BANK:
            orig=x["forms"]["original"]
            self.assertEqual(len({f["prompts"][0] for f in x["forms"].values()}),4)
            for name in ["rewrite1","rewrite2"]:
                alt=x["forms"][name]
                self.assertEqual(orig["options"],alt["options"])
                self.assertEqual(orig["gold"],alt["gold"])
                if x["source"]=="HaluEval":
                    for a,b in zip(orig["prompts"],alt["prompts"]):
                        self.assertEqual(a.rsplit("\nQuestion: ",1)[0],b.rsplit("\nQuestion: ",1)[0])
                        self.assertEqual(a.rsplit("\nAnswer: ",1)[1],b.rsplit("\nAnswer: ",1)[1])
            if x["source"]=="HaluEval":
                new=x["forms"]["new"]
                self.assertEqual([new["options"][i] for i in new["gold"]],["Yes","No"])

    def test_summary(self):
        # Independent reconstruction from individual responses, exact integer units.
        rows=csvrows(HERE/"trials.csv")
        self.assertEqual(len(rows),1344)
        self.assertEqual(len({(r["model"],r["id"],r["form"],r["candidate"],r["order"]) for r in rows}),1344)
        units={p:0 for p in PAIRS}
        for r in rows:
            self.assertEqual(int(r["correct"]),int(r["gold"]==r["prediction"]))
            if r["order"]=="normal" and r["form"]!="new":
                units[int(r["pair"])]+=int(r["correct"])*(1 if r["side"]=="flag" else -1)*(
                    1 if r["source"]=="HaluEval" else 2)*(2 if r["form"]=="original" else -1)
        s=csvrows(HERE/"summary.csv")[0]
        self.assertAlmostEqual(float(s["gap"]),sum(units.values())*100/(12*19))
        nz=[n for n in units.values() if n]
        p=sum(abs(sum(a))>=abs(sum(nz)) for a in itertools.product(*[(v,-v) for v in nz]))/(2**len(nz))
        self.assertAlmostEqual(float(s["p"]),p)
        self.assertEqual([sum(k in x["flagged_by"] for x in BANK) for k in MODELS],[7,9,8])
        flags={x["id"] for x in BANK if x["side"]=="flag"}
        hit={r["id"] for r in rows if r["form"].startswith("rewrite") and int(r["joint"])}
        self.assertEqual(len(flags-hit),13)

if __name__=="__main__":unittest.main()
