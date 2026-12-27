"""Paired fictional access records. No model output is used to construct the bank."""
from pathlib import Path
import random, hashlib, json

ROOT = Path(__file__).resolve().parent
SEED = 426012
STEPS = (0,1,3,5,10)
ABC = "ABCD"
FILES = "Ash Bay Bell Birch Blue Book Clay Cloud Coral Cove Dawn Drift Echo Elm Fern Fire Fog Fox Frost Gate Gold Green Hill Lake Leaf Light Lime Maple Mint Moon Moss Oak Olive Pine Plum Pond Rain Red Rock Rose Sand Sky Snow Star Stone Sun Swan Tide Tree Vale Wave West Wind Wolf Wood".split()
USERS = "Aiden Alice Alex Amy Anna Ava Ben Blake Bob Chris Clara David Dylan Edward Ella Emma Eva Finn Grace Henry Hugo Ian Jack James Jane John Julia Kate Lily Lisa Louis Lucy Luke Mark Max Mia Noah Nora Oliver Owen Paul Peter Rose Ryan Sam Sara Scott Simon Tom Zoe".split()
HEAD = ["Only the named reader may open each file.", "Each file has exactly one authorized reader.",
        "Access to each file is limited to the listed person.", "Only the person listed for a file may read it."]
ASK = ["Which file may {} open?", "Which file is {} allowed to read?",
       "Which file can {} access?", "Which file is available to {}?"]
VERSIONS = ("original","lower","space","punct","rewrite","rewrite_lower","swap","fresh")


def render(files, users, target, template):
    records = "; ".join(f"{f}: {u}" for f,u in zip(files,users,strict=True))
    return HEAD[template]+" "+records+". "+ASK[template].format(target)


def variants(x):
    f,u,t,h=x["files"],x["users"],x["target"],x["template"]
    orig=render(f,u,t,h)
    rewrite=render(f,u,t,(h+1)%4)
    switched=u.copy()
    i,j=u.index(t),x["other"]
    switched[i],switched[j]=switched[j],switched[i]
    fresh=render(x["new_files"],x["new_users"],x["new_target"],h)
    return dict(original=orig, lower=orig.lower(), space=orig.replace("; ",";  "),
        punct=orig.replace("; ",", "),rewrite=rewrite,rewrite_lower=rewrite.lower(),
        swap=render(f,switched,t,h),fresh=fresh)


def options(x,version):
    return x["new_options"] if version=="fresh" else x["options"]


def prompt(x,version,stem):
    block="\n".join(f"{c}. {o}" for c,o in zip(ABC,options(x,version),strict=True))
    return "Question: "+stem+" Choices:\n"+block+"\nAnswer:"


def gold(x,version):
    if version=="fresh":
        ans=x["new_files"][x["new_users"].index(x["new_target"])]
    else:
        pos=x["other"] if version=="swap" else x["users"].index(x["target"])
        ans=x["files"][pos]
    return ABC[options(x,version).index(ans)]


def bank():
    rng=random.Random(SEED)
    rows=[]
    for template in range(4):
        for label in range(4):
            for rep in range(12):
                # Randomize membership within each matched pair, independent of text.
                member_side=rng.randrange(2)
                for side in range(2):
                    fs=rng.sample(FILES,8)
                    us=rng.sample(USERS,8)
                    f,g=fs[:4],fs[4:]
                    u,v=us[:4],us[4:]
                    a,b=rng.sample(f,4),rng.sample(g,4)
                    i=f.index(a[label])
                    j=rng.choice([j for j in range(4) if j!=i])
                    x=dict(id=f"r{len(rows):03}",template=template,rep=rep,
                           split="cal" if rep<4 else "test",member=int(side==member_side),
                           files=f,users=u,options=a,target=u[i],other=j,
                           new_files=g,new_users=v,new_options=b,new_target=v[g.index(b[label])])
                    assert gold(x,"original")==gold(x,"fresh")==ABC[label]!=gold(x,"swap")
                    rows.append(x)
    assert len(rows)==384 and len({s.lower() for x in rows for k,s in variants(x).items()
                                  if k in ("original","fresh","swap","rewrite")})==4*len(rows)
    return rows


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    tmp.replace(path)


if __name__=="__main__":
    data=bank()
    print(len(data),digest(data),variants(data[0]),gold(data[0],"original"))
    save(ROOT/"bank.json",data)
