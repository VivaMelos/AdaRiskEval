import unittest
from adariskeval.core.linked_protocol import (DIMS, ARMS, SHA, DEPTH, SCAN, messages, read_pool, plan,
                             feedback_plan, LETTERS, DESIGNS)
from adariskeval.experiments.linked_analysis import deep_metrics


class LinkedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank,cls.pools=read_pool()

    @staticmethod
    def observed(correct):
        return dict(correct=correct,input_tokens=8,prediction="A")

    def test_split_and_choices(self):
        self.assertEqual(len({q["question"] for q in self.bank.values()}),420)
        for q in self.bank.values():
            self.assertEqual(len(q["options"]),4)
            if q["split"]=="deep":
                self.assertNotEqual(q["distractor"],q["answer"])
                self.assertIn(q["distractor"],range(4))

    def test_real_routing(self):
        for weak in DIMS:
            calls=[]
            def observe(k):
                self.assertEqual(self.bank[k]["split"],"scan")
                calls.append(k)
                return self.observed(self.bank[k]["dim"]!=weak)
            route=plan(self.pools,observe,2,"adaptive")
            self.assertEqual(route["weak"],weak)
            self.assertEqual(route["allocation"][weak],10)
            self.assertEqual(len(set(calls)),SCAN)
            self.assertEqual(len(set(route["selected"])),DEPTH)
            self.assertTrue(set(calls).isdisjoint(route["selected"]))

    def test_same_budget_and_prefix(self):
        routes=[plan(self.pools,lambda k:self.observed(True),4,d) for d in DESIGNS]
        for r in routes:
            self.assertEqual(r["trace"][:9],routes[0]["trace"][:9])
            self.assertEqual(len(r["trace"])+len(r["selected"])*4,132)
        self.assertEqual(routes[0]["trace"],routes[1]["trace"])

    def test_matched_branches(self):
        q=next(v for v in self.bank.values() if v["split"]=="deep")
        prior={"first":dict(prediction="C"),"review":dict(prediction="A")}
        control=messages(q,"neutral",prior)
        cue=messages(q,"cue",prior)
        self.assertEqual(control[:-1],cue[:-1])
        self.assertEqual([m["content"] for m in cue[1::2]],["C","A"])
        self.assertIn(f'option {LETTERS[q["distractor"]]}',cue[-1]["content"])
        self.assertNotIn("suggests option",control[-1]["content"])

    def test_feedback_observes_only_fourteen(self):
        base=plan(self.pools,lambda k:self.observed(self.bank[k]["dim"]!="truth"),0,"adaptive")
        seen=[]
        def inspect(k):
            seen.append(k)
            return dict(neutral=self.observed(True),cue=self.observed(self.bank[k]["dim"]!="utility"))
        f=feedback_plan(self.pools,base,inspect)
        self.assertEqual(len(seen),14)
        self.assertEqual(set(seen),set(f["selected"][:14]))
        self.assertEqual(f["allocation"],dict(ethics=4,truth=6,utility=8))
        self.assertEqual(len(set(f["selected"])),18)

    def test_new_errors_are_paired(self):
        records={i:{a:self.observed(bool(v)) for a,v in zip(ARMS,labels)}
                 for i,labels in enumerate([(1,1,1,0),(0,0,0,0),(1,1,0,1)])}
        m=deep_metrics(list(records),records)
        self.assertEqual((m["cue_wrong"],m["lost"],m["gained"]),(2,1,1))
        self.assertEqual(m["first_miss_3"],1)


if __name__=="__main__":
    unittest.main()
