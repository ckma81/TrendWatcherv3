"""
Create the TrendWatcher scaffold in the current working directory.

Usage:
  py -3.12 scripts\bootstrap.py   # or py -3.13 ...
"""
from pathlib import Path
import shutil, os, sys

SRC = Path(__file__).resolve().parents[1]

def copy_tree(src: Path, dst: Path):
    for root, dirs, files in os.walk(src):
        root_p = Path(root)
        rel = root_p.relative_to(src)
        # skip venv or __pycache__
        if any(p in {"__pycache__", ".venv"} for p in rel.parts):
            continue
        (dst/rel).mkdir(parents=True, exist_ok=True)
        for f in files:
            if f.endswith((".pyc", ".pyo")):
                continue
            src_f = root_p/f
            dst_f = dst/rel/f
            if src_f == SRC / "scripts" / "bootstrap.py":
                continue
            shutil.copy2(src_f, dst_f)

if __name__ == "__main__":
    dst = Path.cwd()
    copy_tree(SRC, dst)
    print(f"✅ Project files copied to {dst}")
