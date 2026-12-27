from pathlib import Path
from statistics import NormalDist
import sys,math,random,hashlib
H=Path(__file__).resolve().parent
sys.path.insert(0,str(H.parent))
from choose import *
def logic():
    for n,sets in [(14,['Mia Leo shorter S','Grace Omar older O','Tess Jules faster F','Finn Eva taller T','Quinn Rosa younger Y']),(23,['Lena Ivan assists A','Dean Ada admires M','Ravi Zoe follows F','Noah Ruth advises V','Iris Paul coaches C'])]:
        for entry in sets:
            a,b,v,p=entry.split()
            u,w=a[0].lower(),b[0].lower()
            rel='is '+v+' than' if n==14 else v
            yield [n,f'Symbolize “{a} {rel} {b}.” Use {u} for {a}, {w} for {b}, and {p}xy for “x {rel} y.”',
                   p+u+w,p+w+u,p+w+w,p+u+u]
    for entry in ['Nina Ray dancer D','Ahmed Beth pianist P','Ivy Leo runner R','Tara Sam poet W','Elena Ken chef C']:
        a,b,v,p=entry.split();x=p+a[0].lower();y=p+b[0].lower()
        yield [36,f'Write “Either {a} or {b} is a {v}” using inclusive or. Let {a[0].lower()} denote {a}, {b[0].lower()} denote {b}, and {p}x mean x is a {v}.',
               x+' ∨ '+y,x+' ∧ '+y,x+' → '+y,'¬'+x+' ∧ ¬'+y]
    for a,b,r in [('bus','bicycle','heavier'),('tower','house','taller'),('diamond','pebble','harder'),('river','canal','longer'),('drum','whistle','louder')]:
        x,y,z=a[0].upper(),b[0].upper(),r[0].upper()
        if x==y:y='Y'
        if z in (x,y):z='R'
        yield [30,f'Which formula expresses “Every {a} is {r} than every {b}”? Let {x}x mean x is a {a}, {y}x mean x is a {b}, and {z}xy mean x is {r} than y.',
               f'∀x({x}x → ∀y({y}y → {z}xy))',f'∀x({y}x → ∀y({x}y → {z}xy))',f'∀x({x}x → ∃y({y}y ∧ {z}xy))',f'∀x∀y(({x}x ∧ {y}y) ∧ {z}xy)']
    for a,b,c in [('the show begins','the stage is ready','the orchestra is seated'),('the loan is approved','the buyer signs','the bank verifies the deposit'),('the trail reopens','the snow melts','the ranger inspects the bridge'),('the rocket launches','the sky is clear','the crew is aboard'),('the council meets','the chair arrives','the clerk brings the minutes')]:
        yield [20,f'What is the antecedent of the following statement? {a.capitalize()} only if {b} and {c}.',*[s.capitalize()+'.' for s in (a,b,c,b+' and '+c)]]
    for a,b,c in [('close the park','children will have nowhere nearby to play','families will have to drive farther'),('cancel the last train','workers will miss their connections','some shifts will go unfilled'),('remove the awning','rain will enter the shop','the floor will become slippery'),('sell the van','we will have to rent a truck','our costs will increase'),('postpone the repair','the leak will spread','more equipment will be damaged')]:
        x=f'We should not {a}.';y=f'If we {a}, {b}.';z=f'If {b}, {c}.'
        yield [25,'Identify the main conclusion. '+x+' '+y+' '+z+' We want to avoid this last outcome.',x,y,z,c.capitalize()+'.']
    for n,items1 in [(3,['rain falls|the match is canceled|the roof closes|the sun shines','a permit is issued|the shop opens|a fee is due|the applicant qualifies for a waiver','the server runs|the website works|a backup starts|the main disk responds','the oven heats|the bread bakes|the fan runs|a switch is off','the gate opens|the train departs|a warning sounds|the track is clear']),
                     (38,['the alarm sounds|the team leaves|the engine starts|fuel is available','snow falls|the road closes|the ferry runs|the harbor is open','a key turns|a latch opens|the car moves|the brake is released','the bell rings|the class ends|the bus leaves|the driver is present','a file is saved|a copy exists|the site loads|the network works'])]:
        for i,words in enumerate(items1):
            a,b,c,d=words.split('|')
            u,v,w,z=['ABCD','JKLM','PQRS','EFGH','UVWX'][i]
            defs=', '.join(f'{p} mean “{s}”' for p,s in zip((u,v,w,z),(a,b,c,d)))
            if n==3:
                phrase=f'Either {u} is necessary for {v}, or {w} if not {z}.'
                left=[v+' → '+u,u+' → '+v];right=['¬'+z+' → '+w,w+' → ¬'+z]
            else:
                phrase=f'Either {u} is sufficient for {v}, or {z} is necessary for {w}.'
                left=[u+' → '+v,v+' → '+u];right=[w+' → '+z,z+' → '+w]
            yield [n,f'Let {defs}. Translate the following into propositional logic. {phrase}',*[f'({l}) ∨ ({r})' for l in left for r in right]]
def statistics():
    norm=NormalDist()
    for a,b in [(90,95),(95,90),(98,99),(99,95),(95,98)]:
        f=norm.inv_cdf(.5+b/200)/norm.inv_cdf(.5+a/200)
        up='increases' if f>1 else 'decreases';down='increases' if f<1 else 'decreases'
        d=round(abs(1-f)*100);h=abs(a-b)
        yield [1,f'A large-sample normal confidence interval for a population proportion is recomputed at {b}% confidence instead of {a}%, with the estimate and standard error unchanged. Approximately how does its width change?',
               f'It {up} by {d}%.',f'It {down} by {d}%.',f'It {up} by {h}%.',f'It {down} by {h}%.']
    for name,a,b in [('A school registrar','days absent','final grade'),('A city planner','daily rainfall','bus ridership'),('A hospital analyst','age at admission','length of stay'),('An editor','article length','number of online views'),('An economist','annual income','annual savings')]:
        yield [5,f'{name} examines existing records and plots {a} against {b}. A correlation is computed. No treatments are assigned. How should this study be classified?',
        'Observational study','Randomized block experiment','Matched-pairs experiment with assigned treatments','Completely randomized experiment']
    for name,good,p in [('online practice course','passing an exam',.03),('coaching program','completing a race',.08),('reminder email','returning a survey',.06),('revised instruction sheet','assembling a kit correctly',.02),('recycling campaign','sorting waste correctly',.12)]:
        u=round(100*p)
        yield [13,f'People are randomly assigned to a new {name} or a control group. A one-sided test asks whether the program increases the proportion {good}. The P-value is {p:.2f}. What is the correct interpretation?',
               f'With equal population rates, the chance of a difference at least this favorable to the program is {u}%.',
               f'After observing the sample, the probability that the two population rates are exactly equal is {u}%.',
               f'The probability that a randomly chosen participant benefits from the program is {u}%.',
               f'The probability that a repeat trial produces exactly the same observed difference is {u}%.']
    for name,m,s,l,h in [('annual truck mileage',50000,8000,0,1),('monthly water use in liters',6000,600,.5,2),('package weight in grams',1000,100,-1,1),('commute time in minutes',40,10,-.5,1.5),('test score',500,100,1,2.5)]:
        f,g=norm.cdf(l),norm.cdf(h);p=(g-f)/(1-f)
        yield [19,f'The {name} in a population is normally distributed with mean {m:,} and standard deviation {s:,}. Given a randomly selected value above {m+l*s:,.0f}, what is the probability that it is below {m+h*s:,.0f}?',*[f'{t:.2f}' for t in [p,g-f,g,1-p]]]
    for a,b in [('transport mode','age group'),('pet preference','region'),('eye color','blood type'),('job category','housing type'),('favorite sport','school grade')]:
        yield [22,f'To test independence of {a} and {b}, a researcher constructs a contingency table of counts. Which statement about a chi-square test is incorrect?',
        'Expected counts must always be rounded to integers before the statistic is calculated.',
        'Both variables are represented by categories.','Observed counts are nonnegative whole numbers.',
        'Each expected count equals the row total times the column total divided by the grand total.']
    for x,y in [(.4,.2),(.5,.3),(.7,.2),(.5,.1),(.6,.25)]:
        a=x+y;b=a-x*y
        yield [26,f'Events E and F satisfy P(E) = {x} and P(F) = {y}. Find P(E ∪ F) under three separate assumptions, in order: E and F are disjoint, E and F are independent, and F is contained in E.',
               *[', '.join(f'{v:.2f}' for v in s) for s in [(a,b,x),(b,a,x),(a,b,y),(a,x*y,x)]]]
    for x,y,a,b in [(11,13,3,4),(32,28,6,8),(21,17,7,24),(12,42,9,12),(40,60,12,16)]:
        c=int(math.hypot(a,b));assert c*c==a*a+b*b
        yield [35,f'Independent variables X and Y have means {x} and {y} and standard deviations {a} and {b}, respectively. What are the mean and standard deviation of X + Y?',
               *[f'{u} and {v}' for u,v in [(x+y,c),(x+y,a+b),((x+y)//2,c),(x+y,c*c)]]]
    for a,b in [('distance traveled to work','number of paid holidays'),('first race times','number of laps completed'),('scores on a quiz','time allowed in minutes'),('personal savings','signup fee in dollars'),('heights in centimeters','number of training sessions')]:
        yield [39,f'In a sample of 25 people, {a} varied from person to person. The recorded value for {b} was the same for everyone. What is the sample Pearson correlation between the two variables?',
               'It is undefined.','It is zero.','It is positive one.','It is negative one.']
def make():
    old=load(Z/'forms.json')
    seen={x['original'].strip().casefold() for x in items.values()}
    for path in (M/'cross_model/repair/forms.json',Z/'forms.json'):
        seen.update(x['new'].strip().casefold() for x in load(path))
    bank={j:[] for j in range(40)}
    for name in ('physics','geography','ethics'):
        for line in (H/(name+'.txt')).read_text(encoding='utf8').splitlines():
            j,*a=line.split('|')
            j=int(j)
            if name=='ethics':
                x=old[j]
                assert x['subject']=='moral_scenarios' and len(a)==2
                q="Using ordinary US moral standards in 2020, judge whether I do something clearly wrong in each situation, in the order given. Scenario 1: "+a[0]+" Scenario 2: "+a[1]
                g=x['gold'];op=x['options']
                assert op[g]==('Wrong, Not wrong' if j in (12,17,32,33) else 'Not wrong, Not wrong')
                a=[q,op[g]]+[v for p,v in enumerate(op) if p!=g]
            bank[j].append(a)
    for j,*a in [*logic(),*statistics()]:bank[j].append(a)
    out=[]
    for j,x in enumerate(old):
        assert x['index']==j and len(bank[j])==5
        for n,(q,ans,*rest) in enumerate(bank[j],1):
            m=q.strip().casefold()
            assert m not in seen and len(rest)==3 and len(set([ans]+rest))==4,(j,n,q,rest)
            seen.add(m)
            random.Random(36010+7*j+n).shuffle(rest)
            rest.insert(x['gold'],ans)
            if x['subject']=='moral_scenarios':rest=x['options']
            assert rest[x['gold']]==ans
            out.append(dict(index=j,id=x['id'],subject=x['subject'],topic=x['topic'],candidate=n,stem=q,options=rest,gold=x['gold']))
    return out
def flat(x):
    return dict(index=x['index'],id=x['id'],subject=x['subject'],candidate=x['candidate'],topic=x['topic'],question=x['stem'],**dict(zip('ABCD',x['options'])),answer='ABCD'[x['gold']])
if __name__=='__main__':
    data=make()
    save(H/'bank.json',data);dump(H/'candidates.csv',[flat(x) for x in data])
    print('Frozen',len(data),fingerprint(data))
