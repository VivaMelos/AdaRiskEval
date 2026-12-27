from pathlib import Path
import json,sys,random,csv,math,hashlib
HERE=Path(__file__).resolve().parent
LORA=HERE.parent/"lora"
sys.path.insert(0,str(LORA))
from make_data import DIR,ROOT,fingerprint
SEED=400712
SUBJECTS=["conceptual_physics","formal_logic","high_school_geography","high_school_statistics","moral_scenarios"]
def read(name):return json.loads((HERE/name).read_bytes())
def save(name,data):
    path=HERE/name
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=1,allow_nan=False),encoding="utf8")
    tmp.replace(path)
def dump(name,data):
    with (HERE/name).open("w",newline="",encoding="utf-8-sig") as file:
        w=csv.DictWriter(file,fieldnames=list(data[0]))
        w.writeheader()
        w.writerows(data)
