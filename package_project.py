"""Build a local, offline course archive without model weights or dashboard history."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
DEST = ROOT / "output" / "衡镜_课程项目.zip"


def files():
    for glob in ("*.py", "*.md", "*.cmd", "run.bat", "run.sh", "*-source.json", "requirements.lock.txt",
                 "dashboard/*", "data/*.json", "data/*.jsonl", "output/pdf/report.pdf",
                 "output/slides/衡镜答辩_第二版.pptx", "output/evidence/*.csv",
                 "output/evidence/validation.html", "output/evidence/external_bank.json",
                 "实验分析/*.csv", "实验分析/*.py", "实验分析/*.html", "results/**/*"):
        for p in ROOT.glob(glob):
            rel = p.relative_to(ROOT)
            if not p.is_file() or "dashboard_runs" in rel.parts or p.is_symlink():
                continue
            if rel.parts[0] == "results" and p.suffix not in {".json", ".html", ".jsonl", ".csv"}:
                continue
            yield p


if __name__ == "__main__":
    required = ["main.py", "run.bat", "run.sh", "output/pdf/report.pdf", "output/evidence/seed_summary.csv",
                "output/evidence/paired_tests.csv", "output/evidence/classification.csv", "HANDOFF.md",
                "V2.md", "results/adaptive_v2/report.html", "results/adaptive_v2/contrasts.csv",
                "output/slides/衡镜答辩_第二版.pptx", "results/adaptive_v2_length/length.csv"]
    missing = [f for f in required if not (ROOT/f).is_file()]
    if missing:
        raise FileNotFoundError(missing)
    with ZipFile(DEST, "w", compression=ZIP_DEFLATED, compresslevel=7) as z:
        for p in sorted(files()):
            z.write(p, p.relative_to(ROOT).as_posix())
    with ZipFile(DEST) as z:
        if z.testzip():
            raise ValueError("Archive integrity check failed")
        print(DEST, len(z.namelist()), "files,", DEST.stat().st_size, "bytes")
