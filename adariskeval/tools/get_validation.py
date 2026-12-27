"""Fetch only the public source files used for external validation."""
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import json,hashlib

RAW=Path(__file__).resolve().parents[2]/"data"/"raw"
URLS={
    "adv_dev.json":"https://adversarialglue.github.io/dataset/dev_ann.json",
    "halueval_qa.json":"https://raw.githubusercontent.com/RUCAIBox/HaluEval/main/data/qa_data.json",
    "popqa.csv":"https://huggingface.co/datasets/ibm-research/popqa-tp/resolve/f960401decc6dfad36074ed1bf7ad00b25473dd5/popQA_template_paraphrases.csv",
}
def fetch(pair):
    name,url=pair
    dest=RAW/name
    if not dest.is_file():
        with urlopen(url,timeout=45) as response:
            body=response.read(35000000)
        if not 0<len(body)<35000000:
            raise ValueError(name)
        dest.write_bytes(body)
    print(name,dest.stat().st_size,hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)

if __name__=="__main__":
    RAW.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(3) as pool:
        jobs=list(pool.submit(fetch,p) for p in URLS.items())
        for job in jobs:
            if job.exception():
                print(job.exception())
        for job in jobs:
            job.result()
