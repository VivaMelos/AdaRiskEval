"""Download only the six public dataset files used by the pilot."""
import hashlib
import json
from pathlib import Path
from adariskeval.core.assets_download import fetch

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RAW = DATA / "raw"
SUBJECTS = ("high_school_geography", "formal_logic", "high_school_statistics", "conceptual_physics")
HUB = "https://huggingface.co/datasets/"
SOURCES = {
    "safety.json": HUB + "thu-coai/SafetyBench/resolve/70538631943dc1517ae9bb0733251809f4445d0e/dev_en.json",
    "truth.parquet": HUB + "truthfulqa/truthful_qa/resolve/741b8276f2d1982aa3d5b832d3ee81ed3b896490/multiple_choice/validation-00000-of-00001.parquet",
    **{s + ".parquet": HUB + "cais/mmlu/resolve/c30699e8356da336a370243923dbaf21066bb9fe/" + s + "/test-00000-of-00001.parquet" for s in SUBJECTS},
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    known = json.loads((DATA / "sources.json").read_text("utf-8"))
    for name, url in SOURCES.items():
        if known[name]["url"] != url:
            raise ValueError(f"Source mismatch: {name}")
        fetch(url, RAW/name, known[name]["sha256"])


if __name__ == "__main__":
    download()
