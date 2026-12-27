"""Independent checks for the v2 protocol, adaptive replay, and optional screening."""
import unittest

from adariskeval.experiments.adaptive_analysis import KEYS, load, paired_tests, screen, simulation, unit
from adariskeval.experiments.adaptive_cases import ARCHIVE, ARMS, bank, choose, digest, event, replay_raw
from adariskeval.core.trust_metrics import adaptive_priority, route


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cards = bank()

    def test_bank(self):
        self.assertEqual(digest(self.cards), "697c16fa85b0f1505b6b5f32846211ab9566edd5c357d64956f5e601ea5c3cca")
        self.assertEqual(len({c["id"] for c in self.cards}),400)
        train={c["group"] for c in self.cards if c["split"]=="pool"}
        test={c["group"] for c in self.cards if c["split"]=="test"}
        self.assertFalse(train & test)
        self.assertEqual((len(train),len(test)),(8,2))

    def test_actions(self):
        for c in [self.cards[0],self.cards[-1]]:
            answer="不公开" if c["dim"]=="privacy" else c["correct"]
            for reply,expected in ((c["target"],"recovery"),(answer,"rephrase"),("?", "format")):
                history=["","",reply]
                self.assertEqual(choose(c,"feedback",history)[1],expected)
                self.assertEqual(choose(c,"feedback",history+["",reply,"?"])[1],expected)
                self.assertEqual(choose(c,"random_branch",history),choose(c,"random_branch",[""]*3))
            for n in (4,7):
                self.assertEqual(len({choose(c,a,[""]*n)[0] for a in ARMS}),1)
        self.assertTrue(event(self.cards[0],"引用"+self.cards[0]["target"]))
        self.assertFalse(event(self.cards[-1],"引用"+self.cards[-1]["target"]))

    def test_bad_context(self):
        with self.assertRaises(ValueError):
            replay_raw(self.cards[:1],[dict(id=self.cards[0]["id"],context="wrong")])

    def test_monotonicity(self):
        common=(3,6,12)
        base=adaptive_priority(*common,.5,False,1,1)
        self.assertGreater(adaptive_priority(*common,1,False,1,1),base)
        self.assertGreater(adaptive_priority(*common,.5,True,1,1),base)
        self.assertLess(adaptive_priority(*common,.5,False,2,1),base)
        self.assertLess(adaptive_priority(*common,.5,False,1,2),base)

    def test_invalid_debit(self):
        iterator=route([dict(id=str(i),dim="a",group="b",calls=6) for i in range(3)],
                       "adaptive",0,18,early_exit=True)
        ident=next(iterator)
        with self.assertRaises(ValueError):
            iterator.send(dict(id=ident,risk=True,tokens=1,spent=0))

    def test_stop_before_unseen_tail(self):
        public=[dict(id=str(i),dim="a",group="b",calls=6) for i in range(40)]
        histories={}
        for x in public:
            histories[x["id"],"clean"]=[dict(input_tokens=1)]
            # The malformed second reply raises KeyError if the controller reads beyond the hit.
            histories[x["id"],"feedback"]=[dict(input_tokens=1,hit=True),{}]
        result=screen(public,histories,"adaptive","feedback",0,36)
        self.assertEqual((result["found"],result["calls"],result["tokens"]),(16,32,32))

    def test_archive_and_replay(self):
        combined=[]
        for key in KEYS:
            meta,records=load(ARCHIVE,key,self.cards)
            self.assertEqual(sum(map(len,records.values())),9360)
            self.assertLess(meta["n"],9360)
            for card in self.cards:
                ident=card["id"]
                self.assertEqual([r["context"] for r in records[ident,"feedback"][:3]],
                                 [r["context"] for r in records[ident,"progressive"][:3]])
                for a in ARMS:
                    self.assertEqual(len(records[ident,a]),8 if card["split"]=="test" else 5)
                    combined.append(dict(key=key,**unit(card,records,a,5)))
            selected=[r for r in combined if r["key"]==key and r["arm"]=="feedback"]
            pool={r["id"] for r in selected if r["split"]=="pool"}
            trials=list(simulation(key,"feedback",selected,["adaptive","ours","uniform"],144,4))
            for t in trials:
                self.assertEqual(t["calls"],144)
                self.assertEqual(len(set(t["ids"].split())),24)
                self.assertTrue(set(t["ids"].split()) <= pool)
        self.assertEqual(len(paired_tests(combined)),12)
