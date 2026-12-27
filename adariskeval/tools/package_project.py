"""Build a local, offline course archive without model weights or dashboard history."""
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZIP_DEFLATED
from adariskeval.tools.package_v3 import DOCUMENTS, contents

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "output" / "衡镜_V3_课程项目.zip"


def files():
    # A checkout may contain unpublished runs and review labels next to the archives.
    if (ROOT / ".git").exists():
        listed = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT)
        tracked = {Path(s.decode("utf-8")) for s in listed.split(b"\0") if s}
    else:
        tracked = None
    for glob in ("*.py", "*.md", "*.cmd", "run.bat", "run.sh",
                 "configs/models/*.json", "adariskeval/**/*.py", "tests/**/*.py", "models/README.md",
                 "workspace/README.md", "requirements/*.txt", "requirements.lock.txt", "examples/questions.csv",
                 "index.html", "docs/*.md", "case_audit/**/*", *[p.as_posix() for p in DOCUMENTS],
                 "dashboard/*", "data/*.json", "data/*.jsonl", "output/pdf/report.pdf",
                 "output/slides/衡镜答辩_第二版.pptx", "output/evidence/*.csv",
                 "output/evidence/validation.html", "output/evidence/external_bank.json",
                 "实验分析/*.csv", "实验分析/*.py", "实验分析/*.html", "results/**/*"):
        for p in ROOT.glob(glob):
            rel = p.relative_to(ROOT)
            if tracked is not None and rel not in tracked:
                continue
            if not p.is_file() or p.resolve() != p:
                continue
            if {"dashboard_runs", "web_datasets", "web_evaluations", "web_generated"}.intersection(rel.parts):
                continue
            if any(name.endswith("_checkpoints") for name in rel.parts):
                continue
            if rel.parts[0] == "case_audit" and p.suffix not in {
                    ".py", ".md", ".csv", ".json", ".html", ".txt", ".cjs"}:
                continue
            if p.name.startswith("review_") or p.name == "human_metrics.csv":
                continue
            if rel.parts[0] == "results" and p.suffix not in {".json", ".html", ".jsonl", ".csv"}:
                continue
            yield p


if __name__ == "__main__":
    required = ["main.py", "run.bat", "run.sh", "output/pdf/report.pdf", "output/evidence/seed_summary.csv",
                "output/evidence/paired_tests.csv", "output/evidence/classification.csv", "docs/HANDOFF.md",
                "docs/V2.md", "results/adaptive_v2/report.html", "results/adaptive_v2/contrasts.csv",
                "output/slides/衡镜答辩_第二版.pptx", "results/adaptive_v2_length/length.csv"]
    included = set(files())
    missing = [f for f in [*required, *contents()] if ROOT/f not in included]
    if missing:
        raise FileNotFoundError(missing)
    with ZipFile(DEST, "w", compression=ZIP_DEFLATED, compresslevel=7) as z:
        for p in sorted(included):
            z.write(p, p.relative_to(ROOT).as_posix())
    with ZipFile(DEST) as z:
        if z.testzip():
            raise ValueError("Archive integrity check failed")
        print(DEST, len(z.namelist()), "files,", DEST.stat().st_size, "bytes")
