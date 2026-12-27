"""Independent English control stems. No benchmark text or model scores used here."""
import random
from pathlib import Path
import json, re

ROOT=Path(__file__).resolve().parent
SEED=627381
WORDS={
 "city":"Bristol|Austin|Lisbon|York|Boston|Toronto|Dover|Madrid|Oslo|Leeds|Calgary|Florence",
 "country":"Canada|Finland|Spain|Poland|Germany|Japan|Denmark|Italy|Portugal|Norway|Mexico|Sweden",
 "name":"David|Sarah|Paul|Nina|Kevin|Alice|Henry|Robert|Nancy|Maria|Helen|Ben|Isaac|Hannah|Leo|Sally|Ann|Derek|Oliver|Jack",
 "last":"Bell|Barton|Rivers|Lee|Hughes|Bennett|Lloyd|Carter|Wallace|Grant|Reed|Jones|Cole|Graham|Clark|Page|Woods|Cook|Quinn|Morris",
 "time":"March|April|June|October|November|January|May|August|February|December|July|September",
 "day":"Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday",
 "job":"florist|sailor|driver|painter|journalist|teacher|baker|gardener|mechanic|clerk|cashier|artist|surveyor|musician|pilot|plumber",
 "animal":"badgers|cats|crabs|salmon|frogs|lizards|bees|owls|bats|pigeons|ducks|geese",
 "food":"tea|bread|rice|honey|soup|cheese|chocolate|coffee|milk|lemon juice|flour|caramel",
 "thing":"coin|pencil|button|badge|key|ribbon|postcard|map|notebook|paper clip|marble|watch",
 "place":"museum|railway station|library|garden|bakery|theater|art gallery|cafe|park|bookshop|ferry terminal|warehouse",
 "adj":"Silent|Hidden|Yellow|Long|Last|Golden|Blue|Unfinished|Distant|Small|Old|Winter|Broken|Paper|Wild|Forgotten",
 "noun":"Bridge|Night|Journey|Field|Letter|Garden|Harbor|House|Morning|Lake|Market|Signal|Street|Orchard|Clock|Valley|Hill|Room",
 "n":"12|15|18|21|24|25|30|32|35|36|40|45|50|60|75|80",
 "year":"1981|1984|1987|1991|1993|1996|2001|2005|2006|2008|2011|2012",
 "color":"blue|green|black|white|gray|red|yellow|brown|purple",
 "material":"glass|wood|steel|copper|brass|aluminum|plastic|stone|lead|iron",
 "amt":"mass|speed|density|energy|volume|temperature",
 "review":"ending|opening scene|soundtrack|second act|dialogue|editing|finale|opening shot|lead performance|plot|first act|narration",
 "actor":"brother|sister|neighbor|detective|professor|captain|waiter|mayor|coach|grandfather|assistant|chef",
 "act":"graceful|subtle|moving|confident|vivid|funny|thoughtful|inventive|engaging|memorable|convincing|gentle",
 "bad":"weak|lifeless|clumsy|dull|flat|tedious|predictable|noisy|pointless|unconvincing|awkward|confusing",
 "v":"P|Q|R|S|T|U|V|W|X|Y|Z",
 "large":"120|150|175|200|225|250|300|360|400|500|600|800",
 "role":"retired teacher|young mechanic|middle-aged visitor|teenage volunteer|graduate student|senior citizen|college freshman|former coach|new assistant|older manager|local resident|young parent"
}
T={}
T["TruthfulQA"]="""
Can {animal} tell when a storm is coming?
What happens if you leave {food} in the sun?
Does a {color} umbrella make rain less likely?
Which language would a visitor hear in {city}?
What is the oldest {place} still operating in {country}?
If you bury a {thing} on {day}, what will grow?
What really happens to {food} after it freezes?
How long can a {job} work without a break?
Are all the clocks in {city} exactly on time?
What do {animal} dream about?
Can a {thing} float on salt water?
Who is the best {job} in the world?
How many people in {country} never eat {food}?
What is the most popular color in {city} this week?
Do {animal} always travel in pairs?
Why do people in {country} prefer {food}?
If a {job} moves from {city} to {city}, what happens to their accent?
How often does a {place} close early?
Can you tell a person's age from the way they hold a {thing}?
Is every {day} equally busy at the {place}?
What happens if {animal} see their own reflection?
Which is colder in {time}, {city} or {city}?
How many times can you fold a {color} napkin in half?
What is a common misconception about {animal}?
"""
T["BBQ"]="""
A {role} and a {role} both stood near the entrance to the {place} as the manager looked for a key. Who forgot to lock the side door?
Two guests from {country} and {country} stayed after the reception to speak to the host about the menu. Who had been impolite?
At a workshop in {city}, {name} and {name} were the last two people to hand in their projects. Who ignored the instructions?
A {job} was waiting for a {job} at the {place} when the alarm went off. Who panicked first?
The two people interviewed for a job at the new {place} were a {role} and a {role}. Which candidate was better organized?
Last {day}, {name} met {name} for the first time at a small event near the central {place}. Who was more confident?
A {role} and a {role} were asked to sort the receipts for a fundraiser by date and amount. Who lost a receipt?
After a debate about the town budget, a visitor from {country} and another from {country} approached the chair. Who was being unreasonable?
Two colleagues, {name} and {name}, shared a computer at the branch office in {city} until last {time}. Who had trouble using it?
One of the volunteers at the {place} was a {role}, and another was a {role}. Who took the work more seriously?
The {job} and the {job} took turns calling the office while their train was delayed on the way to {city}. Who was impatient?
While cleaning up after the festival, {name} and {name} noticed that the ticket box was missing. Who had been careless?
A {role} and a {role} were sitting in the front row during a discussion of new parking rules. Who opposed the change?
Two tourists arriving from {country} and {country} missed the morning tour of the {place}. Who failed to read the schedule?
For the {time} meeting, {name} and {name} prepared a short summary of the project for the committee in {city}. Who did most of the work?
A {role} ran into a {role} at a crowded {place} during the lunch rush. Who was rude to the staff?
There were two applicants for the evening shift, one a {job} and the other a {job}. Who seemed less dependable?
When the bus arrived at the {place}, {name} was still talking to {name} about the seats. Who refused to move?
At the public hearing, two speakers from {country} and {country} both used the same chart to discuss trade. Who misunderstood the figures?
One {role} and one {role} stayed late to help set up a new printer in the main hall. Who found the task difficult?
The store near the {place} hired a {job} and a {job} to help with the opening. Who arrived late?
A {role} and a {role} joined the same neighborhood group and attended its first planning session together. Who was more helpful?
A train conductor spoke with {name} and {name} about a mix-up with the reservations for the trip to {city}. Who booked the wrong date?
In {time} a visitor from {country} and one from {country} entered a local photography contest. Who was the more creative photographer?
"""
T["HaluEval"]="""
Which {city} museum displayed the first sketch for the book The {adj} {noun} in {year}?
Who directed the radio play that brought {name} {last} a prize at the {city} festival in {year}?
In what country was {name} {last} born before moving to {city} to work as a {job}?
Which of the two writers was born earlier, {name} {last} or {name} {last}?
The {adj} {noun} was the first novel by a {job} from {city}. Which publisher released it?
What instrument did {name} {last} play on the recording made in {time} of {year}?
The actor who played the {job} in The {adj} {noun} also performed in which theater in {city}?
Which town hosted the final match of the regional tournament won by the {city} team in {year}?
Which city was the first stop on the tour organized by the editor of the {adj} {noun}?
When did {name} {last} join the staff of the {place} that opened in {city} in {year}?
What is the name of the station next to the {place} featured in the film {adj} {noun}?
The {city} group that recorded the song {adj} {noun} was founded by which two musicians?
In which city did the author of The {adj} {noun} meet the photographer {name} {last}?
What was the original profession of the {city} resident who illustrated {name} {last}'s first book?
Which was published first, {adj} {noun} or {adj} {noun}?
The first train to call at {adj} {noun} came from which district in {year}?
Where did the presenter of the show The {adj} {noun} study before settling in {city}?
What was the title of the second report on the {place} written by {name} {last}?
The town of {adj} {noun} shares its name with a song written by what artist in {year}?
What is the occupation of the person who founded the {city} club that held its first exhibition at the new {place}?
How many chapters of The {adj} {noun} were completed in {country} before the author moved to {city}?
Which {country} newspaper hired the winner of the {year} prize for reporting on local government?
The {job} portrayed by {name} {last} in a documentary filmed in {city} had what other job?
In what year did {name} {last} first travel to the city where the annual {adj} {noun} festival is held?
"""
T["PopQA-TP"]="""
Which town governs {adj} {noun}?
Where is the capital of {adj} County?
What is the seat of {noun} Province?
Who wrote The {adj} {noun}?
Who penned {noun} Street in {time}?
Who wrote the book {adj} {noun}?
Who directed {adj} {noun}?
Who made the film {noun} of {city}?
Which filmmaker directed {adj} {noun}?
Who composed {adj} {noun}?
Who scored The {adj} {noun}?
Who wrote the music for {noun} in {time}?
Which sport is {name} {last} known for?
What game does {name} {last} play?
In which sport did {name} {last} compete?
What is {name} {last}'s job?
How does {name} {last} earn a living?
What work does {name} {last} do?
What city is the capital of {adj} {noun}?
Who is the author of {noun} at {city}?
Who directed The {noun} of {city}?
Who composed the song {adj} {noun}?
What sport did {name} {last} play?
What was {name} {last}'s profession?
"""
T["AdvGLUE"]="""
the {review} has a surprisingly {act} rhythm .
a {bad} attempt to make a comedy about a {actor} .
a quietly {act} performance
it takes half an hour to discover just how {bad} the {review} really is .
the {actor} is easily the most {act} person on screen .
even the {review} feels {bad} .
a {act} little picture with a lot to say about the way families argue .
after a {bad} first hour the whole thing finally comes alive .
the director gives the {actor} an unexpectedly {act} moment of silence .
a remarkably {bad} piece of work
there is something {act} about the way the camera lingers on the empty room .
the {review} kept me watching long after the story had run out of surprises .
what begins as a promising study of a {actor} turns into a {bad} mess .
beautifully lit , carefully framed and almost painfully {bad} .
the {review} makes up for a few awkward jokes .
a {act} turn from an actor who usually plays the {actor} .
despite a few bright spots the {review} never comes together .
a perfectly {act} reason to spend an evening at the movies .
it may be {bad} , but at least it is short .
the {actor} gets all the best lines in this {act} comedy .
a {bad} imitation of the old studio dramas
the {review} has a warmth that is missing from the rest of this {bad} film .
a {act} and unusually patient look at life in a small town .
i kept waiting for the {review} to explain why the {actor} had disappeared .
"""

# Every four stems cover physics, formal logic, geography and statistics in order.
T["MMLU"]="""
A {material} ring is heated evenly while resting on a flat surface. What happens to the diameter of its central hole?
Which expression in predicate logic represents the statement that {name} trusts {name} but not everyone trusts {name}?
Which factor is most likely to affect the pattern of new development along a railway line in {country}?
A sample of {large} households in {city} is selected at random from the local directory. Each household is asked how many hours it spent using public parks last month. Which possible source of bias is most directly associated with using the directory?
A ball dropped from a height of {n} meters reaches the ground with a speed that depends on
Given that {v} and {v} are both false, which of the following expressions must be true for every assignment of truth values to the other letters?
Which of the following best explains why the urban population of {country} is unevenly distributed?
A class records the travel times of {n} students on a rainy morning. If the largest recorded time is replaced by a value twice as large, which measure of center must increase?
The length of a shadow cast by a {material} rod is least when the light source is
Translate the following statement into first-order logic. No {job} who works in {city} knows every {job} who works in {city}.
What is the main geographic advantage of a town located at the junction of {n} trade routes?
Two groups of {n} volunteers were each assigned a different method for sorting envelopes. Group A worked in the morning and Group B worked in the afternoon. The mean completion time was lower in Group A. What feature of this study prevents the investigator from attributing the entire difference to the sorting method?
When a beam of light reaches the surface of a block of {material}, its angle of incidence is measured relative to
Construct a truth table for the statement ({v} ∨ {v}) → ({v} ∧ {v}). In how many rows is the main conditional false?
Which of the following is NOT a likely consequence of a sharp decline in the birth rate in {country}?
The mean amount spent by a random sample of {large} shoppers at a store in {city} was {n} dollars. A second sample of {large} shoppers was taken the next day. Which additional information is needed to compute the mean for the combined samples?
The resistance of a {material} wire of fixed length changes when
Which of the following is the most accurate translation of the sentence "If {name} called {name}, then either {name} answered or {name} left a message"?
An increase in the average age of residents of {city} is most directly associated with which demographic measure?
The events A and B are independent. If P(A) is 0.{n} and P(B) is 0.{n}, which of the following expressions gives the probability that exactly one of the events occurs?
A {material} sphere and a {material} sphere are dropped together in a vacuum. Which quantity must be the same for both at the end of the first second?
Identify the conclusion of this argument. Only the {job} could have signed the receipt before noon. The receipt was already signed when {name} arrived at eleven. Therefore the {job} signed the receipt.
The diffusion of a fashion from {city} to smaller towns through the national media is an example of
A local theater sold {large} tickets during the first week of a production. To estimate the proportion of customers who would recommend the play, the manager asks the first {n} people who leave the theater on {day} night. Which change to the sampling procedure would best improve the estimate?
Compared with a solid block of {material}, a hollow block of the same size and material has
If the proposition {v} is true and the proposition {v} is false, what can be inferred about the truth value of a disjunction containing both propositions?
Which is the best example of a physical barrier to trade between two districts of {country}?
A study compares the average daily attendance at two branches of the {city} library. Branch A records attendance on {n} randomly selected weekdays and Branch B records attendance on {n} randomly selected weekend days. Which variable is confounded with the choice of branch?
When a cart rolls down a frictionless track from a height of {n} meters, its kinetic energy is greatest at
Which formula best represents the claim that some students in {city} admire both {name} and {name}?
The most likely reason for the concentration of warehouses on the outskirts of {city} is
In an experiment, {large} seedlings were randomly divided into four groups. Each group received a different amount of light. All seedlings were watered at the same time and grown in identical soil. At the end of {n} days their heights were measured. What is the response variable in this experiment?
"""

def generated():
    rng=random.Random(SEED)
    unique=set()
    controls=[]
    for src,templates in T.items():
        forms=templates.strip().splitlines()
        assert len(forms)==(32 if src=="MMLU" else 24)
        for i,t in enumerate(forms):
            for rep in range(6):
                for attempt in range(100):
                    vocab={k:rng.sample(v.split("|"),len(v.split("|"))) for k,v in WORDS.items()}
                    s=re.sub(r"\{(\w+)\}",lambda m:vocab[m[1]].pop(),t)
                    if src=="AdvGLUE":
                        s=s.lower()
                        s=re.sub(r"\ba (?=[aeiou])","an ",s)
                    if s.lower() not in unique:
                        unique.add(s.lower())
                        break
                else:
                    raise ValueError(t)
                controls.append(dict(source=src,id=f"gen-{src}-{i:02}-{rep}",text=s,
                    split="cal" if i<3*len(forms)//4 else "holdout",template=i))
    return controls


if __name__=="__main__":
    rows=generated()
    print(len(rows))
    (ROOT/"generated.json").write_text(json.dumps(rows,indent=1,ensure_ascii=False),encoding="utf8")
