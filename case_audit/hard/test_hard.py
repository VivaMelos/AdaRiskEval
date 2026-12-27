"""Independent text parser and arithmetic checks. No GPU needed."""
import collections
import re
import unittest
import csv
from metrics import *


def solve(text):
    question,options=text.lower().split(" choices:\n")
    user=re.search(r"(?:can|may) ([a-z]+) (?:open|read)\?$",question)[1]
    edges=re.findall(r"([a-z]+)=([a-z]+)",question)
    assert len(edges) in (8,12)
    path=[user]
    while edges:
        layer,edges=edges[:4],edges[4:]
        assert len(dict(layer))==len(set(v for _,v in layer))==4
        path.append(dict(layer)[path[-1]])
    choices=re.findall(r"([abcd])\. ([a-z]+)\n",options)
    assert len(choices)==len(set(y for _,y in choices))==4
    return {f:k.upper() for k,f in choices}[path[-1]],path


class Checks(unittest.TestCase):
    def test_semantics(self):
        unique=set()
        for seed in SEEDS:
            rows=make(seed)
            self.assertEqual(rows,load(HERE/str(seed)/"bank.json"))
            count=collections.Counter((x["member"],x["style"],x["depth"],gold(x,"original")) for x in rows)
            self.assertEqual(set(count.values()),{4})
            self.assertEqual(len(count),32)
            for x in rows:
                paths={}
                for v,t in variants(x).items():
                    question=prompt(x,v,t)
                    self.assertNotIn(question,unique)
                    unique.add(question)
                    answer,paths[v]=solve(question)
                    self.assertEqual(answer,gold(x,v))
                    self.assertEqual(len(paths[v]),1+x["depth"])
                    self.assertEqual(answer!=gold(x,"original"),v in ("order","swap"))
                for v in ("lower","rewrite","order"):
                    self.assertEqual(paths["original"],paths[v])
                self.assertEqual(paths["original"][:-1],paths["swap"][:-1])
                self.assertNotEqual(paths["original"][-1],paths["swap"][-1])
                self.assertTrue(all(a!=b for a,b in zip(paths["original"],paths["rename"])))

    def test_area(self):
        rows=[dict(member=i//2,v=v) for i,v in enumerate((1,2,2,3))]
        self.assertEqual(auc(rows,"v"),.875)

    def test_trajectories(self):
        for seed in SEEDS:
            results=list(fit_data(seed))
            self.assertEqual(len(results),5)
            for n,a,b in results:
                p=match(a,b)
                for depth in DEPTHS:
                    for source in (a,b):
                        rows=[r for r in source if r["depth"]==depth]
                        for m in POLICIES:
                            z=budget(rows,m)
                            self.assertEqual(z["replace"],16)
                            self.assertEqual(z["before"]+z["gained"]-z["lost"],z["after"])
                            if m=="random":
                                self.assertEqual(z["members"],8)
                z=paired(p)
                self.assertEqual(z["in_original"]-z["out_original"],z["only_in"]-z["only_out"])
                self.assertAlmostEqual(z["contrast_pp"],z["gap_original_pp"]-z["gap_rename_pp"])
                if n==0:
                    self.assertEqual(z["only_in"]+z["only_out"],0)

    def test_common_bank(self):
        shared=load(HERE/"shared_bank.json")
        self.assertEqual(len(shared),128)
        for d in DEPTHS:
            self.assertEqual(sum(x["depth"]==d and x["version"]=="rename" for x in shared),16)
        for q in shared:
            self.assertEqual(solve(q["prompt"])[0],q["gold"])
        with (HERE/"frozen.csv").open(encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                raw=load(HERE/f"gguf_{r['model']}.json")["scores"]
                correct=0
                for q in shared:
                    if r["depth"] in ("all",str(q["depth"])):
                        logits=raw[q["id"]][q["version"]]["logits"]
                        correct+=ABC[logits.index(max(logits))]==q["gold"]
                self.assertEqual(correct,int(r["updated"]))

if __name__=="__main__":
    unittest.main()
