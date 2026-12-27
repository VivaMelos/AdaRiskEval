"""Post-hoc stress test with long multiword organization names. Keep primary results unchanged."""
from evaluate import ROOT,FOLDERS,run,bank,read
from synthetic import SEED
import random,sys,subprocess,json

PATTERNS=[
"Who was the first director of the {org} to hold a seat on the city council?",
"Which former mayor was appointed to lead the {org} after the retirement of its original chair?",
"In which state was the founder of the {org} elected to the legislature for the first time?",
"What position did the secretary of the {org} hold in the preceding administration?",
"Who succeeded the minister responsible for setting up the {org} during the last parliamentary session?",
"What was the name of the university that employed the first chair of the {org}?",
"Which member of the {org} later became an adviser to the governor of the state?",
"Who appointed the person who led the {org} during its first public inquiry?",
"Where did the vice president of the {org} teach before taking up the post?",
"Which newspaper published the interview with the director of the {org} shortly before the vote?",
"What office did the head of the {org} seek in the next election?",
"Who was the prime minister when the {org} presented its first report to parliament?",
"What was the title of the report the {org} published in the year it moved to the capital?",
"Which city hosted the event organized by the new chair of the {org} last winter?",
"In what year was the second president of the {org} named to the national cabinet?",
"Who served as counsel to the {org} before joining the staff of the newly elected mayor?",
"Which governor signed the bill that created the {org} in its present form?",
"Which district did the head of the {org} represent during the previous session of parliament?",
"What party did the founding director of the {org} join upon leaving the council?",
"Where did the new secretary of the {org} begin working after graduating from college?",
]
def extra():
    titles=["Board for","Committee on","Council for","Institute for","Office of","Panel on","Commission for","Center for"]
    subjects=["Public Housing","Community Health","Local History","Urban Planning","Rural Education","Water Quality",
              "Industrial Safety","Public Transport","Environmental Research","Regional Trade","National Heritage",
              "Road Safety","Economic Development","Civic Engagement","Food Standards","Municipal Finance",
              "Public Libraries","Legal Education","Forest Conservation","Tourism Development","Youth Employment"]
    rng=random.Random(SEED+36)
    combos=[t+" "+a+" and "+b for t in titles for a in subjects for b in subjects if a!=b]
    orgs=rng.sample(combos,200)
    items=[]
    for i,org in enumerate(orgs):
        text=PATTERNS[i//10].format(org=org)
        items.append(dict(id=f"org-{i:03}",source="HaluEval",split="cal" if i<150 else "holdout",template=i//10,text=text))
    assert all(sum(c.isupper() for c in x["text"])==6 for x in items)
    assert not set(r["text"] for r in items)&set(r["text"] for r in bank())
    return items

if __name__=="__main__":
    if len(sys.argv)==1:
        (ROOT/"extra_controls.json").write_text(json.dumps(extra(),indent=1),encoding="utf-8")
        for k in FOLDERS:
            subprocess.run([sys.executable,"-B","-X","utf8",__file__,k],check=True)
    else:
        run(sys.argv[1],extra(),"_extra")
