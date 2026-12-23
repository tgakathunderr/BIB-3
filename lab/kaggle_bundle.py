"""Pack the code a Kaggle CPU notebook needs to run part of the continual benchmark.

Writes ``dist/bib3-continual.zip`` holding ``bib3/``, ``arena/`` (with the checked MNIST
files), ``pyproject.toml`` and the tuning choices if they exist. Upload the zip as a
private Kaggle dataset and attach it to ``lab/kaggle/continual_kaggle.ipynb``.

    python -m lab.kaggle_bundle
"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "dist" / "bib3-continual.zip"
PACKAGES = ("bib3", "arena")
SKIP_PARTS = {"__pycache__", ".pytest_cache"}
EXTRA = ("pyproject.toml", "LICENSE", "NOTICE", "reports/continual_tuning.json")


def _files() -> list[Path]:
    files = []
    for pkg in PACKAGES:
        for path in sorted((ROOT / pkg).rglob("*")):
            if path.is_file() and not SKIP_PARTS & set(path.parts) and path.suffix != ".pyc":
                files.append(path)
    files += [ROOT / name for name in EXTRA if (ROOT / name).exists()]
    return files


def _commit() -> str:
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True)
    return head.stdout.strip()


def main() -> None:
    OUT.parent.mkdir(exist_ok=True)
    files = _files()
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in files:
            zf.write(path, path.relative_to(ROOT).as_posix())
        zf.writestr("COMMIT", _commit() + "\n")
    print(f"{OUT} ({len(files)} files, {OUT.stat().st_size / 1e6:.1f} MB, commit {_commit()})")


if __name__ == "__main__":
    main()
