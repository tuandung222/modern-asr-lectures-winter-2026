"""Build Colab notebooks (.ipynb) from jupytext-style "percent" sources in notebooks/py/.

    python scripts/build_notebooks.py            # write notebooks/*.ipynb
    python scripts/build_notebooks.py --check    # fail if any .ipynb is stale (used in CI)

Source format (plain Python, runnable locally with `python notebooks/py/NN_x.py`):

    # colab: gpu                      <- optional header line: request a GPU runtime on Colab
    # %% [markdown]
    # # Title
    # Some *markdown*.
    # %%
    # %time f()                      <- magic lines are commented in .py, live in .ipynb
    import torch

Only the standard library is used, so this runs anywhere.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "notebooks" / "py"
OUT = ROOT / "notebooks"
CELL = re.compile(r"^# %%(?P<md> \[markdown\])?\s*$")
MAGIC = re.compile(r"^# ([!%].*)$")


def parse(text: str) -> tuple[list[dict], bool]:
    gpu = False
    cells: list[dict] = []
    kind, buf = None, []

    def flush() -> None:
        if kind is None:
            return
        lines = buf[:]
        while lines and not lines[-1].strip():
            lines.pop()
        while lines and not lines[0].strip():
            lines.pop(0)
        if kind == "markdown":
            lines = [ln[2:] if ln.startswith("# ") else ln.lstrip("#") for ln in lines]
        else:
            lines = [MAGIC.sub(r"\1", ln) for ln in lines]
        if lines:
            src = [ln + "\n" for ln in lines]
            src[-1] = src[-1].rstrip("\n")
            cell = {"cell_type": kind, "metadata": {}, "source": src}
            if kind == "code":
                cell.update(execution_count=None, outputs=[])
            cells.append(cell)

    for line in text.splitlines():
        m = CELL.match(line)
        if m:
            flush()
            kind, buf = ("markdown" if m.group("md") else "code"), []
        elif kind is None:
            if line.strip().lower() == "# colab: gpu":
                gpu = True
        else:
            buf.append(line)
    flush()
    return cells, gpu


def build(path: Path) -> str:
    cells, gpu = parse(path.read_text(encoding="utf-8"))
    meta: dict = {
        "colab": {"provenance": [], "toc_visible": True},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python"},
    }
    if gpu:
        meta["accelerator"] = "GPU"
        meta["colab"]["gpuType"] = "T4"
    nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}
    for i, c in enumerate(nb["cells"]):
        c["id"] = f"cell-{i:03d}"
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def _sources(nb_json: str) -> list[tuple[str, str]]:
    """Cell types + sources only: executed outputs (committed on purpose) don't count as changes."""
    return [(c["cell_type"], "".join(c["source"])) for c in json.loads(nb_json)["cells"]]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    stale = []
    for src in sorted(SRC.glob("*.py")):
        out = OUT / (src.stem + ".ipynb")
        content = build(src)
        same = out.exists() and _sources(out.read_text(encoding="utf-8")) == _sources(content)
        if args.check:
            if not same:
                stale.append(out.name)
        elif same:
            print(f"unchanged {out.relative_to(ROOT)} (kept executed outputs)")
        else:
            out.write_text(content, encoding="utf-8")
            print(f"wrote {out.relative_to(ROOT)}")
    if stale:
        print("stale notebooks (run scripts/build_notebooks.py):", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
