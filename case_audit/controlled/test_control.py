import unittest
import csv
from collections import Counter
from design import ABC, bank, VERSIONS, variants, gold, options, digest, ROOT
from analyze_control import auc,read,evaluate,score,subset


class ControlTests(unittest.TestCase):
    def test_balance(self):
        data=bank()
        self.assertEqual(read("bank.json"),data)
        self.assertEqual(len({x["id"] for x in data}),384)
        c=Counter((x["template"],x["rep"],gold(x,"original"),x["member"]) for x in data)
        self.assertEqual(len(c),384)
        self.assertEqual(set(c.values()),{1})
        for pair in zip(data[::2],data[1::2]):
            self.assertEqual({x["member"] for x in pair},{0,1})
            self.assertEqual(len({x["split"] for x in pair}),1)

    def test_access(self):
        for x in bank():
            texts=variants(x)
            self.assertEqual(tuple(texts),VERSIONS)
            self.assertEqual(texts["lower"],texts["original"].lower())
            self.assertEqual(texts["rewrite_lower"],texts["rewrite"].lower())
            self.assertNotEqual(gold(x,"original"),gold(x,"swap"))
            self.assertFalse(set(x["files"]) & set(x["new_files"]))
            self.assertFalse(set(x["users"]) & set(x["new_users"]))
            for v,t in texts.items():
                user=x["new_target"] if v=="fresh" else x["target"]
                opts=options(x,v)
                hits=[ABC[j] for j,z in enumerate(opts)
                      if (z+": "+user).lower() in [s.strip().lower() for s in
                           t.split(". ")[1].replace(", ","; ").split("; ")]]
                self.assertEqual(hits,[gold(x,v)])

    def test_metrics(self):
        self.assertEqual(auc([1,1],[1,1]),.5)
        self.assertEqual(auc([1,2],[0,.5]),1)
        self.assertEqual(auc([2,3],[1,2]),.875)

    def test_crossover(self):
        with (ROOT/"crossover.csv").open(encoding="utf-8-sig") as f:
            rows=list(csv.DictReader(f))
        self.assertEqual([int(x["step"]) for x in rows],[0,1,3,5,10])
        self.assertEqual(read("epoch_0.json")["scores"],read("reverse/epoch_0.json")["scores"])
        for x in rows:
            self.assertEqual(int(x["seen"])-int(x["unseen"]),int(x["only_seen"])-int(x["only_unseen"]))
            self.assertEqual(int(x["n"]),256)

    def test_transfer(self):
        chosen=read("shared_bank.json")
        self.assertEqual(len(chosen),128)
        self.assertEqual(sum(x["version"]=="fresh" for x in chosen),32)
        for key in ("q25","q2","intern"):
            data=read("gguf_"+key+".json")
            cal,test=score(data,subset(),key,False)
            self.assertEqual((len(cal),len(test)),(64,128))
            self.assertTrue(all(r["member"]=="" for r in cal+test))
            self.assertEqual({r["id"] for r in test},{r["id"] for r in chosen})
            self.assertFalse(evaluate(cal,test,False)[0])
            for item in chosen:
                vals=data["scores"][item["id"]][item["version"]]
                self.assertEqual(len(vals["logits"]),4)
            from design import prompt
            for file in ("shared_bank.json","shared_multi.json"):
                pick=read(file)
                self.assertEqual(sum(y["version"]=="fresh" for y in pick),32)
                for x,y in zip([t for t in subset() if t["split"]=="test"],pick,strict=True):
                    v=y["version"]
                    self.assertEqual(y["gold"],gold(x,v))
                    self.assertEqual(y["prompt"],prompt(x,v,variants(x)[v]))

if __name__=="__main__":
    unittest.main()
