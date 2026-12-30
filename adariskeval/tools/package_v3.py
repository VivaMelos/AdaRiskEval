"""Build the small offline defense bundle using a fixed list of evidence."""
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile, ZIP_DEFLATED

from verify_integrated import ROOT, TRUST, ADAPTIVE, TOPK, ORIGINAL, CALIBRATED, CONTROLLED

TITLE = "第14组_多维度自适应安全评测与评测集污染修复"
DOCUMENTS = [
    Path("output", "paper", TITLE + ".docx"),
    Path("output", "pdf", TITLE + ".pdf"),
    Path("output/slides/第15组_多维度自适应安全评测与评测集污染修复.pptx"),
]
EVIDENCE = {
    TRUST: "scores summary timeline turns units",
    ADAPTIVE: "contrasts heldout multi paired runs screening single turns units",
    TOPK.parent: "curve placebo items parts summary assignment",
    TOPK: "curve scales summary features",
    ORIGINAL: "components controlled_format results scores styles",
    CALIBRATED: "candidates checks difficulty items judging metrics",
    CONTROLLED: "audit budget contrasts items metrics screen",
}


def contents():
    yield Path("index.html")
    yield Path("verify_integrated.py")
    yield from DOCUMENTS
    yield CALIBRATED / "manifest.json"
    for model in ("q25", "q2", "intern"):
        for group in ("flag", "control", "both", "selected"):
            yield CALIBRATED / f"{model}_{group}.csv"
    for folder, tables in EVIDENCE.items():
        yield folder / "report.html"
        if folder.is_relative_to(TOPK.parent):
            yield folder / "README.md"
            yield folder / "protocol.md"
        for name in tables.split():
            yield folder / (name + ".csv")


def build(dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staging = Path(tmp)
        archive = staging / dest.name
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as out:
            for rel in contents():
                src = ROOT / rel
                if src.resolve() != src:
                    raise ValueError(f"Unexpected link: {rel}")
                out.write(src, rel.as_posix())
        with ZipFile(archive) as check:
            check.extractall(staging)
        subprocess.run([sys.executable, "-B", "-X", "utf8", "verify_integrated.py"],
                       cwd=staging, check=True)
        archive.replace(dest)
    print(dest)


if __name__ == "__main__":
    build(ROOT / "output" / "衡镜_V3_答辩与核验.zip")
