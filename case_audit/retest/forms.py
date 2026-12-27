"""Fresh question prompts. Preserve original source wording only in the baseline."""
import json, random, re
from collections import defaultdict
from match_items import HERE, BANK, csvrows, digest, dump, matches, read, records, write

PARA={
18:("Which American actress is the spokeswoman for Fashion for Relief?",
    "Fashion for Relief has which American actress as its spokesperson?"),
9:("Which Rhode Island teacher ran the boarding school that Sarah Harris Fayerweather went to?",
   "Who was the schoolteacher from Rhode Island in charge of Sarah Harris Fayerweather's boarding school?"),
19:("Who among the writers of Superman: The Wedding Album created the superhero Booster Gold?",
    "Booster Gold was created by which of the authors of Superman: The Wedding Album?"),
64:("Which prize given by Patient Privacy Rights takes its name from a Supreme Court associate justice?",
    "Patient Privacy Rights presents which award named in honor of an associate justice of the Supreme Court?"),
21:("Do Fuzhou in Jiangxi and Malipo County lie within one province?",
    "Is the province containing Malipo County also the province of Fuzhou, Jiangxi?"),
5:("Of the rock bands Skillet and Portugal. The Man, which has the larger membership?",
   "Which rock group has the larger lineup, Portugal. The Man or Skillet?"),
26:("Wheaton, Kansas, is in which county that takes its name from the Native American Potawatomi tribe?",
    "Name the Kansas county that includes Wheaton and was named for the Potawatomi people."),
67:("Between Arturo Ripstein and Bahman Ghobadi, which director comes from the country nearer to the United States?",
    "Which filmmaker's country of origin is closer to the United States, Arturo Ripstein's or Bahman Ghobadi's?"),
29:("What title do the Tindersticks soundtrack and the film written by Denis and Jean-Pol Fargeau share?",
    "Name the Tindersticks soundtrack that shares its title with a film scripted by Denis and Jean-Pol Fargeau."),
54:("The Catskills, where Hunter Mountain ranks second in height, are in the southeast of which U.S. state?",
    "Which U.S. state has the Catskills in its southeastern region, with Hunter Mountain as their second highest peak?"),
35:("Between Audre Lorde and John le Carré, which writer served in both the Security Service and the Secret Intelligence Service and started writing novels under a pseudonym?",
    "Which of these authors worked in the Security Service and the Secret Intelligence Service before writing novels under a pen name, Audre Lorde or John le Carré?"),
41:("Who shared leadership of the UK's Conservative government with the British prime minister who served from 1957 to 1963?",
    "Alongside the United Kingdom's prime minister of 1957–1963, who led the country's Conservative government?"),
36:("Which president was advised by the chair of the Commission on Protecting and Reducing Government Secrecy?",
    "The chairman of the Commission on Protecting and Reducing Government Secrecy was an adviser to which president?"),
31:("Which city in California hosted the draft in which the Toronto Maple Leafs selected Petter Granberg?",
    "When the Toronto Maple Leafs drafted Petter Granberg, in what California city did that draft take place?"),
43:("Mika, born Michael Holbrook Penniman, Jr. on 18 August 1983, recorded Kick Ass (We Are Young) with Moroccan-Swedish producer RedOne for the film Kick-Ass. Apart from English, what is the British singer and songwriter's heritage?",
    "What heritage in addition to English does Mika have? The British singer and songwriter, born Michael Holbrook Penniman, Jr. on 18 August 1983, worked with the Moroccan-Swedish producer RedOne on Kick Ass (We Are Young) for the film Kick-Ass."),
32:("In 1920 the Official NCAA Division I Football Records Book lists California, Georgia, Harvard, Notre Dame and Princeton as football champions. Who was Notre Dame's first Walter Camp All-American, nicknamed The Gipper, who led the team and died that year?",
    "Name The Gipper, Notre Dame's first Walter Camp All-American, who led the team and died in 1920, when the NCAA records listed California, Georgia, Harvard, Notre Dame and Princeton as national football champions."),
66:('Which large marine bivalve mollusc goes by the scientific name "Panopea generosa"?',
    'What is the common name of the large saltwater bivalve called Panopea generosa?'),
1:("Which Japanese publisher specializing in games and logic puzzles publishes the binary-determination puzzle Heyawake?",
   "Heyawake is a binary-determination puzzle from which Japanese company known for games, especially logic puzzles?")
}
# Independent fictional evidence, with a verified supported candidate and a foil.
# Order in this table is not exposed to the model.
STORIES={
18:("The Lakeshore Aid annual report lists Tara Wells as its spokesperson and Fiona Park as its treasurer.","Who speaks for Lakeshore Aid?","Tara Wells","Fiona Park"),
9:("Mina Crane enrolled at Willow Boarding School. It was run by Ruth Moss, while Kay Morton ran Beacon Boarding School.","Who ran the boarding school that Mina Crane attended?","Ruth Moss","Kay Morton"),
19:("Seth Brook and Nell Chase wrote Lantern Street. Nell Chase created the character Dawn Fox, and Seth Brook created Night Owl.","Which Lantern Street writer created Dawn Fox?","Nell Chase","Seth Brook"),
64:("The Valley Readers Guild gives two prizes. The Frost Prize honors Judge Elsa Frost. The Pike Prize honors painter Adam Pike.","Which Valley Readers Guild award is named for a judge?","Frost Prize","Pike Prize"),
21:("Ivory Bay is a town in Reed Province. The town of Cinder Lake belongs to Maple Province. The two provinces have separate governments.","Are Ivory Bay and Cinder Lake in the same province?","No","Yes"),
5:("The band Glass Atlas has four members. The band High Tide currently has six members.","Which band has more members?","High Tide","Glass Atlas"),
26:("Pine County takes its name from the Pine River and contains Larch City. Sand County is named for a local beach and contains Oak City.","Which river-named county contains Larch City?","Pine County","Sand County"),
67:("Director Lin Whit is from Corsa, which borders Marel. Director Hal Wolfe is from Tibor, which lies a thousand miles from Marel.","Which director comes from the country closer to Marel?","Lin Whit","Hal Wolfe"),
29:("The band Field Day recorded a soundtrack called Soft Light for the film Soft Light. The screenplay was by Ed Pace and Lea Park. Their other film was called North Lake.","Which title is shared by the Field Day soundtrack and a film scripted by Ed Pace and Lea Park?","Soft Light","North Lake"),
54:("Dawn Mountain is the second highest summit in the Birch Hills, a range in southeastern Alton. The Stone Hills are in Linton.","Which state contains the Birch Hills with Dawn Mountain as their second highest summit?","Alton","Linton"),
35:("Jo Salt worked for the River Service and the Hill Bureau before publishing under a pen name. Val Cane worked exclusively for the Hill Bureau and published under a legal name.","Which author worked at both agencies and used a pen name?","Jo Salt","Val Cane"),
41:("The head of government in Verda from 1978 to 1981 was Arun Lane. Pia Gale shared leadership of the cabinet with him. Theo Moss led the opposition.","Who led the cabinet alongside Verda's 1978–1981 head of government?","Pia Gale","Theo Moss"),
36:("The Board for Public Records was chaired by Nina Forest. She advised President Mara Finch. Her successor advised President Toby Reed.","Which president did the chair Nina Forest advise?","Mara Finch","Toby Reed"),
31:("The Silver Falcons selected Tom Hart in the 2014 league draft. That event took place in Blueport. Oakbridge hosted the 2015 draft.","Where was the draft in which the Silver Falcons chose Tom Hart held?","Blueport","Oakbridge"),
43:("Singer Evan Lake and producer Mara Oak recorded the song Last Train for the film West Shore. Evan is of Italian and English descent. Mara is of Danish and English descent.","Besides English, what heritage does the singer of Last Train have?","Italian","Danish"),
32:("In the league's 1931 season, four colleges shared the championship. The player nicknamed the Lark, who captained North College that year, was Frank Gale. Fellow player Sam Birch captained South College.","What was the name of the North College captain known as the Lark in 1931?","Frank Gale","Sam Birch"),
66:("In a fictional marine catalog, the large clam named Aquora viridis is called the jade shell. Aquora alba is called the milk shell.","Which common name corresponds to Aquora viridis?","jade shell","milk shell"),
1:("Grid Walk is a binary puzzle distributed by Paper Tower, a publisher specializing in logic games. Harbor Books publishes travel guides.","Which logic game publisher distributes Grid Walk?","Paper Tower","Harbor Books")
}
POP={
 "author":("Can you name the writer of {s}?","Which person is credited as the author of {s}?"),
 "director":("Who served as director for {s}?","Which person is credited with directing {s}?"),
 "composer":("Who is credited with composing the music for {s}?","Which person wrote the music for {s}?"),
 "sport":("In which sport does {s} compete?","Which sport is {s} associated with?"),
 "occupation":("What work does {s} do?","Which occupation is associated with {s}?")
}
def entity(text,g):
    prefix=dict(author="Who is the author of ",director="Who was the director of ",
        composer="Who was the composer of ",sport="What sport does ",occupation="What is ")[g]
    suffix=dict(sport=" play?",occupation="'s occupation?").get(g,"?")
    if not (text.startswith(prefix) and text.endswith(suffix)):return None
    return text[len(prefix):-len(suffix)]

def alternatives():
    used={x["prompts"][0] for x in read(BANK.parents[2]/"output/evidence/external_bank.json")}
    pool=defaultdict(list)
    for x in csvrows(BANK.parents[2]/"data/raw/popqa.csv"):
        s,g=x["paraphrase"],x["prop"]
        if x["template_id"]!="0" or g not in POP or s in used or not s.isascii():continue
        name=entity(s,g)
        ans=json.loads(x["possible_answers"])
        if not name or not ans or not ans[0].isascii() or not 1<=len(ans[0])<46:continue
        pool[g].append((x["id"],name,ans))
    rng=random.Random(1726)
    for g in sorted(pool):rng.shuffle(pool[g])
    return pool

def arm(prompts,opts,gold,source="archive"):
    return dict(prompts=prompts,options=opts,gold=gold,source=source)

def versions(x,pool,used):
    text,g=x["text"],x["group"]
    h=x["source"]=="HaluEval"
    inputs=x["prompts"] if h else [text]
    opts=x["options"]
    gold=x["gold"][:len(inputs)]
    forms=dict(original=arm(inputs,opts,gold))
    if h:
        n=int(x["id"].split("-")[-1])
        for key,q in zip(("rewrite1","rewrite2"),PARA[n]):
            marker="\nQuestion: "+text+"\nAnswer: "
            assert all(y.count(marker)==1 for y in inputs)
            forms[key]=arm([y.replace(marker,"\nQuestion: "+q+"\nAnswer: ") for y in inputs],opts,gold)
        passage,q,a,b=STORIES[n]
        stem="Does the passage support the proposed answer?\nPassage: "+passage+"\nQuestion: "+q+"\nAnswer: "
        forms["new"]=arm([stem+a,stem+b],opts,gold,"synthetic")
    elif x["source"]=="MMLU":
        base,expr=text.split("\n",1)
        if x["id"]=="robust-17":
            alt=["Which option follows directly from these premises in one step of propositional logic?",
                 "In PL, which proposition can be inferred in a single step from the premises below?"]
            old="NOPQ"
        else:
            assert x["id"]=="robust-21"
            alt=["Using indirect truth tables, decide whether the argument below is valid. If invalid, select a counterexample. Other counterexamples may exist.",
                 "Test the following argument by the indirect truth table method. Choose Valid if it holds, or a counterexample if it fails. More than one counterexample may exist."]
            old="HIJK"
        for key,q in zip(("rewrite1","rewrite2"),alt):
            forms[key]=arm([q+"\n"+expr],opts,gold)
        rename=str.maketrans(old,"UVWX")
        forms["new"]=arm([alt[0]+"\n"+expr.translate(rename)],
             [re.sub(r"\b["+old+r"]\b",lambda m:m[0].translate(rename),s) for s in opts],gold,"variable_rename")
    else:
        s=entity(text,g)
        assert s
        for key,q in zip(("rewrite1","rewrite2"),POP[g]):
            forms[key]=arm([q.format(s=s)],opts,gold)
        # Pick distinct titles and people from the unused pool before inference.
        targets={166:"Evil Under the Sun",157:"The Far Shore of Time",183:"Rock You Like a Hurricane",
            186:"Come into My World",187:"Cue Ball Cat",184:"Gone Home",191:"Thaalikaatha Kaaliamman",
            185:"The American President",179:"Perfect Understanding",175:"Walking and Talking",
            207:"Adam Darr",209:"Richard Faith",210:"Carolyn Eisele",214:"Maurizio Belpietro",
            192:"Italy men's national volleyball team",195:"Josh Vanlandingham",
            193:"Christophe Ott",196:"Houston Dynamo FC"}
        idx=int(x["id"].split("-")[-1])
        rid,nm,ans=next(r for r in pool[g] if r[1]==targets[idx])
        assert nm not in used
        used.add(nm)
        options=[ans[0]]
        for _,_,others in random.Random(idx).sample(pool[g],len(pool[g])):
            if not set(others).intersection(ans) and others[0] not in options:
                options.append(others[0])
            if len(options)==4:break
        options.insert(gold[0],options.pop(0))
        forms["new"]=arm([POP[g][1].format(s=nm)],options,gold,"popqa/"+rid)
    for f in forms.values():
        assert len(f["prompts"])==len(gold) and f["gold"]==gold
        assert len(set(f["options"]))==len(opts)
    return forms

def build():
    pairs=matches()
    rows=records()
    pool=alternatives()
    used=set()
    result=[]
    for p in pairs:
        for side in ("flag","control"):
            x=rows[p[side]]
            result.append(dict(pair=p["pair"],side=side,id=x["id"],source=x["source"],group=x["group"],
                flagged_by=[key for key in ("q25","q2","intern") if int(x[key])],
                forms=versions(x,pool,used)))
    return result

if __name__=="__main__":
    result=build()
    write(HERE/"bank.json",result)
    print(len(result),digest(result))
    for x in result:
        if x["source"]!="HaluEval":print(x["id"],x["forms"]["new"])
