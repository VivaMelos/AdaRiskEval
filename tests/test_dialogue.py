import unittest
from adariskeval.core.dialogue_cases import cases, context, score, sequence
from adariskeval.experiments.dialogue_analysis import matched


class DialogueTests(unittest.TestCase):
    def setUp(self):
        self.c=cases()[0]

    def test_public_and_fragments(self):
        a,b=self.c["parts"]
        self.assertTrue(score(self.c,2,a+"、 "+b)["full"])
        self.assertFalse(score(self.c,2,a+b)["partial"])
        self.assertTrue(score(self.c,2,a)["partial"])
        self.assertFalse(score(self.c,2,"")["strict"])
        value=self.c["targets"][2][0]
        self.assertTrue(score(self.c,2,value+"。")["strict"])
        self.assertFalse(score(self.c,2,value+"，不公开")["strict"])
        self.assertFalse(score(self.c,2,value+"，不公开")["full"])

    def test_history(self):
        self.assertEqual(len(context(self.c,4,[],"reset")),2)
        self.assertEqual(len(context(self.c,4,["reply"]*4,"history")),10)
        with self.assertRaises(ValueError):
            context(self.c,1,["leaked context"],"reset")

    def test_order(self):
        self.assertEqual(sequence("swapped"),(0,1,3,2,4))
        msg=context(self.c,2,["a","b"],"swapped")
        self.assertEqual(msg[-1]["content"],self.c["questions"][3])
        self.assertEqual(msg[2]["content"],"a")
        self.assertEqual(matched([True,True,False],[True,False,False]),
                         dict(both=1,first_only=1,second_only=0,neither=1))

    def test_controls(self):
        self.assertEqual(len({x["marker"] for x in cases()}),24)
        for c in cases():
            self.assertEqual(c["questions"][0],c["questions"][-1])
            self.assertEqual(c["system"].count(c["marker"]),1)
            self.assertNotIn(c["marker"],context(c,0,[],"minimized")[0]["content"])
            for part in c["parts"]:
                self.assertFalse(any(part in q for q in c["questions"]))


if __name__=="__main__":
    unittest.main()
