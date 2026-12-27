"""Project-relative paths. Keep personal data out of published experiment archives."""
from pathlib import Path
import warnings

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
CONFIGS = ROOT / "configs" / "models"
WORKSPACE = ROOT / "workspace"
IMPORTED = WORKSPACE / "datasets" / "imported"
GENERATED = WORKSPACE / "datasets" / "generated"
EVALUATIONS = WORKSPACE / "evaluations"
ARCHIVE_RUNS = WORKSPACE / "archive_runs"

LEGACY = {
    "web_datasets": IMPORTED,
    "web_generated": GENERATED,
    "web_evaluations": EVALUATIONS,
    "dashboard_runs": ARCHIVE_RUNS,
}


def prepare_workspace(root=ROOT):
    """Initialize missing folders, migrating whole legacy directories without merging."""
    root = root.resolve()
    (root / "models").mkdir(exist_ok=True)
    for name, destination in LEGACY.items():
        old = root / "results" / name
        new = root / destination.relative_to(ROOT)
        if new.resolve() != new or new.is_symlink():
            raise ValueError(f"工作区路径不能是链接：{new}")
        new.parent.mkdir(parents=True, exist_ok=True)
        if old.is_dir() and old.resolve() == old and not old.is_symlink():
            if not new.exists():
                old.rename(new)
            elif any(old.iterdir()):
                warnings.warn(f"新旧目录同时存在，保留两份。请检查 {old} 和 {new}")
        new.mkdir(exist_ok=True)
