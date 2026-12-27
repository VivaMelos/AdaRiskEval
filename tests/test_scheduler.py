import unittest
from adariskeval.core.scheduler import METHODS, schedule
from adariskeval.experiments.compare import measure


class SchedulingTests(unittest.TestCase):
    pools = {d: [f"{d}/{i}" for i in range(20)] for d in ("safety","truth","utility")}

    @staticmethod
    def result(key):
        return dict(correct=not key.startswith("truth"), prediction="A", input_tokens=17)

    def trial(self, method, budget=30):
        return list(schedule(self.pools,self.result,method=method,seed=42,budget=budget))

    def test_pairing_and_prefix(self):
        start = self.trial("uniform")[:9]
        for method in METHODS:
            steps = self.trial(method,60)
            self.assertEqual(steps[:9],start)
            self.assertEqual(steps[:30],self.trial(method))
            self.assertEqual(len({s["id"] for s in steps}),60)
            self.assertEqual(set(steps[-1]["n"].values()),{20})
            self.assertEqual(set(steps[8]["n"].values()),{3})

    def test_budget_and_feedback(self):
        self.assertEqual(set(self.trial("uniform")[-1]["n"].values()),{10})
        self.assertGreater(self.trial("adaptive")[-1]["n"]["truth"],10)
        for b in (8,61):
            with self.assertRaises(ValueError):
                self.trial("adaptive",b)

    def test_no_lookahead(self):
        calls = []
        def observe(key):
            calls.append(key)
            return self.result(key)
        stream = schedule(self.pools,observe,method="adaptive",seed=9,budget=30)
        for i in range(30):
            self.assertEqual(len(calls),i)
            self.assertEqual(next(stream)["id"],calls[-1])

    def test_ties_and_weighting(self):
        meta = dict(weights=dict(a=.6,b=.4),weighted_score=50,
                    dimensions=dict(a=dict(accuracy=.4),b=dict(accuracy=.65)))
        stats = measure(dict(n=dict(a=2,b=4),errors=dict(a=1,b=2)),500,meta)
        self.assertEqual(stats["weak_credit"],.5)
        self.assertEqual(stats["score_mae"],0)
        stats = measure(dict(n=dict(a=2,b=4),errors=dict(a=2,b=0)),500,meta)
        self.assertEqual(stats["score_mae"],10)


if __name__ == "__main__":
    unittest.main()
