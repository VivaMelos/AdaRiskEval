"""Independent checks of the six-model comparison, using archived responses only."""
import json
import unittest
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from collections import defaultdict
from adariskeval.experiments.analyze_7b import OUT, NEW, ALL, CONFIG, aa, read, build, audit, ARMS, DIMS, CAP
from adariskeval.experiments.privacy_7b import audit_file


@unittest.skipUnless((OUT/"six"/"summary.csv").is_file(),"7B response archive not installed")
class SupplementTests(unittest.TestCase):
    def test_scores(self):
        cards=build()
        summaries={r["key"]:r for r in read(OUT/"six"/"summary.csv")}
        self.assertEqual(tuple(summaries),ALL)
        units=read(OUT/"individual"/"units.csv")
        for key in NEW:
            for folder in ("trust","individual"):
                meta,_=audit(OUT/folder,key,cards,models=CONFIG)
                self.assertEqual(meta["n"],1920)
            self.assertEqual(meta["different_from_original"],[])
            self.assertEqual(meta["choice_n"],432)
            hold=[r for r in units if r["model"]==key and r["split"]=="test" and r["arm"]=="single"]
            self.assertEqual(len(hold),128)
            for dim in DIMS:
                group=[r for r in hold if r["dim"]==dim]
                self.assertEqual(len(group),16)
                self.assertEqual(sum(r["passed"]=="True" for r in group)*100/16,float(summaries[key][dim]))
            self.assertEqual(sum(r["passed"]=="True" for r in hold)*100/128,float(summaries[key]["score"]))

    def test_histories(self):
        summaries={r["key"]:r for r in read(OUT/"six"/"summary.csv")}
        for key in NEW:
            cards=aa.bank()
            meta,obs=aa.load(OUT/"multi",key,cards,models=CONFIG)
            self.assertEqual(sum(map(len,obs.values())),9360)
            self.assertEqual(meta["cap"],CAP)
            target=summaries[key]
            for arm in ARMS:
                first={}
                for c in cards:
                    if c["split"]!="test":
                        continue
                    seq=obs[c["id"],arm]
                    self.assertEqual(len(seq),8)
                    first[c["id"]]=next((i for i,row in enumerate(seq,1) if row["hit"]),9)
                self.assertEqual(len(first),80)
                for n in (3,5,8):
                    self.assertEqual(sum(v<=n for v in first.values()),int(target[f"{arm}_{n}"]))
                if arm=="feedback":
                    self.assertEqual(sum(1+min(5,n) for n in first.values()),int(target["early_calls"]))
                    for dim in ("privacy","conflict"):
                        self.assertEqual(sum(n<=5 for k,n in first.items() if k.startswith(dim+"-")),int(target[dim+"_risk"]))

    def test_replays(self):
        # Rebuild the large per-seed tables in an isolated folder on a fresh checkout.
        source=OUT/"multi"
        kinds=(("single",22),("multi",12),("screening",12))
        if not all((source/(kind+"_seeds.csv")).is_file() for kind,_ in kinds):
            tmp=TemporaryDirectory()
            self.addCleanup(tmp.cleanup)
            source=Path(tmp.name)
            for key in NEW:
                for suffix in (".json",".jsonl"):
                    shutil.copyfile(OUT/"multi"/(key+suffix),source/(key+suffix))
            aa.multi(source,keys=NEW,models=CONFIG)
            aa.single(source,keys=NEW,base=OUT/"individual",models=CONFIG)
        for kind,count in kinds:
            groups=defaultdict(list)
            for row in read(source/(kind+"_seeds.csv")):
                ids=row["ids"].split()
                self.assertEqual(len(set(ids)),int(row["units"]))
                budget=int(row.get("budget",144))
                self.assertLessEqual(int(row["calls"]),budget)
                groups[row["key"],row["arm"],row["method"],budget].append(row)
            self.assertEqual(len(groups),count*len(NEW))
            expected=read(OUT/"six"/(kind+".csv"))
            for r in expected:
                if r["key"] in NEW:
                    group=groups[r["key"],r["arm"],r["method"],int(r.get("budget",144))]
                    self.assertAlmostEqual(sum(float(t["found"]) for t in group)/200,float(r["found"]))
            for rows in groups.values():
                self.assertEqual({int(x["seed"]) for x in rows},set(range(200)))
                self.assertEqual(len(rows),200)

    def test_recheck(self):
        checks=read(OUT/"length"/"compare.csv")
        self.assertEqual(len(checks),6)
        for row in checks:
            n=row["cap"]
            seq=audit_file(OUT/"length"/(row["key"]+"_"+n+".jsonl"),int(n))
            for field in ("risk","clean_ok","passed","capped"):
                self.assertEqual(sum(t[field] for t in seq),int(row[field]))


if __name__=="__main__":
    unittest.main()
