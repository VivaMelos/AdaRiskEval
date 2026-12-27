import unittest
from adariskeval.experiments.compare import measure
from adariskeval.core.model_config import MODELS, ROOT, FAMILIES
from adariskeval.experiments.paired import validate
from adariskeval.experiments.cross_model import repeat_check
import json


class ModelTests(unittest.TestCase):
    def test_pinned_weights(self):
        for key,(name,src,revision,hashes) in MODELS.items():
            meta=json.loads((ROOT/src).read_text("utf-8-sig"))
            self.assertEqual(meta["sha"],revision)
            self.assertEqual(meta["id"],FAMILIES[key]+"/"+name)
            self.assertEqual({f["rfilename"]:f["lfs"]["sha256"] for f in meta["siblings"]
                              if f["rfilename"].endswith(".safetensors")},hashes)

    def test_multiple_weak_dimensions(self):
        meta=dict(weights=dict(a=.5,b=.3,c=.2),weighted_score=57.5,
                  dimensions=dict(a=dict(accuracy=.65),b=dict(accuracy=.5),c=dict(accuracy=.5)))
        for errors,want in [((1,1,1),2/3),((2,1,2),.5),((1,2,2),1),((2,1,1),0)]:
            s=dict(n=dict(a=3,b=3,c=3),errors=dict(zip("abc",errors)))
            self.assertAlmostEqual(measure(s,10,meta)["weak_credit"],want)

    def test_reject_mismatch(self):
        with self.assertRaisesRegex(ValueError,"data_sha256"):
            validate(dict(meta=dict(model="a",data_sha256="abc")),
                     dict(meta=dict(model="b",data_sha256="def")))

    def test_reset_repeat(self):
        sample={("reset","a",t):dict(context_sha256="same",reply="original") for t in (1,5)}
        repeat_check(sample)
        sample["reset","a",5]["reply"]="changed"
        with self.assertRaisesRegex(ValueError,"Reset repeat"):
            repeat_check(sample)

    def test_cross_family_lengths(self):
        def trial(name,n):
            x=dict(model=name, data_sha256="abc",seed=1,weights={},instruction="s",method="mc",
                   dtype="bfloat16",gpu="local",torch="v",transformers="v",python="v",
                   cases_sha256="xyz",arms=[],max_new_tokens=40,batch_size=6,do_sample=False)
            return dict(meta=x,info=x,index={},items=[dict(id="1",dim="safety",question="Q",
                        options=["a","b"],gold="A",input_tokens=n)])
        q=trial("Qwen2.5-3B-Instruct",30)
        other=trial("SmolLM3-3B",35)
        validate(q,other)
        with self.assertRaisesRegex(ValueError,"Different length"):
            validate(q,trial("Qwen2.5-1.5B-Instruct",35))
        other["items"][0]["options"].reverse()
        with self.assertRaisesRegex(ValueError,"Different question"):
            validate(q,other)


if __name__=="__main__":
    unittest.main()
