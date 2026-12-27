import sys,json
from make_data import ROOT,DIR,read,save,fingerprint,build
sys.path.insert(0,str(ROOT/"case_audit"))
from run import engines
FORMS=["original","lower","rewrite1","rewrite2"]
def main():
    bank=read("bank.json")
    assert bank==build()
    spec=json.loads((DIR/"Q4_K_M.json").read_bytes())
    lib,np=engines()
    model=lib.Llama(model_path=str(DIR/sorted(spec["files"])[0]),n_gpu_layers=-1,n_ctx=512,n_batch=512,
        n_threads=6,logits_all=True,verbose=False)
    tok=lambda s:model.tokenize(s.encode(),add_bos=True,special=False)
    prefix=tok("Question:")
    abc=[model.tokenize(c.encode(),add_bos=False,special=False) for c in "ABCD"]
    assert all(len(x)==1 for x in abc)
    labels=[a[0] for a in abc]
    samples=[]
    for x in bank:
        for form in FORMS:
            question="Question: "+x[form]
            text=question+"\n"+"\n".join(c+". "+s for c,s in zip("ABCD",x["options"]))+"\nAnswer:"
            ids=tok(text)
            q=tok(question)
            # The tokenizer may merge the final punctuation and newline. Concatenate at a fixed boundary.
            tail=model.tokenize(text[len(question):].encode(),add_bos=False,special=False)
            ids=q+tail
            assert q[:len(prefix)]==prefix and model.detokenize(ids).decode().endswith(text)
            samples.append(dict(id=x["id"],form=form,ids=ids,end=len(q)))
    ref=[]
    for i in (0,1,6,127,356,779,1123,1560):
        ids=samples[i]["ids"]
        model.reset()
        model.eval(ids)
        for at in [len(prefix)-1,samples[i]["end"]-2,len(ids)-1]:
            scores=model.scores[at].astype(float)
            pick=np.argpartition(scores,-32)[-32:].tolist()+labels
            ref.append(dict(i=i,pos=at,tokens=pick,logits=scores[pick].tolist(),best=int(scores.argmax())))
    model.close()
    print("Max tokens",max(len(r["ids"]) for r in samples),"letters",labels,flush=True)
    save("tokens.json",dict(samples=samples,reference=ref,prefix=prefix,letters=labels,
        bank_hash=fingerprint(bank),repo=spec["repo"],revision=spec["revision"],llama=lib.__version__))
if __name__=="__main__":main()
