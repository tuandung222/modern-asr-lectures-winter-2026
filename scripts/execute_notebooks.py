"""Execute course notebooks in place (outputs are committed so readers see results without running).

    python scripts/execute_notebooks.py notebooks/02_ctc.ipynb notebooks/11_evaluation.ipynb
    python scripts/execute_notebooks.py --all --timeout 1800

Runs each notebook with the *current* Python interpreter as kernel (so run it from the env you want
to test), with `src/` on PYTHONPATH so the setup cell skips `pip install`. Writes the executed
notebook back, plus a JSON line per notebook to stdout: name, status, seconds, error.
Needs: nbclient, nbformat, ipykernel.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ROOT = Path(__file__).resolve().parents[1]
_KERNEL = "masr-current-python"


def _register_kernel() -> None:
    """Private kernelspec pointing at sys.executable, found via JUPYTER_PATH (nothing installed)."""
    import tempfile

    kdir = Path(tempfile.mkdtemp(prefix="masr_kernels_")) / "kernels" / _KERNEL
    kdir.mkdir(parents=True)
    spec = {
        "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
        "display_name": "Python 3",
        "language": "python",
    }
    (kdir / "kernel.json").write_text(json.dumps(spec))
    os.environ["JUPYTER_PATH"] = os.pathsep.join(
        p for p in (str(kdir.parents[1]), os.environ.get("JUPYTER_PATH", "")) if p
    )


def run(path: Path, timeout: int, workdir: Path) -> dict:
    nb = nbformat.read(path, as_version=4)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(ROOT / "src"), os.environ.get("PYTHONPATH", "")) if p
    )
    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name=_KERNEL,  # exactly this interpreter, not a globally installed "python3" kernelspec
        resources={"metadata": {"path": str(workdir)}},
    )
    t0 = time.perf_counter()
    status, error = "ok", None
    try:
        client.execute()
    except CellExecutionError as e:
        status, error = "error", str(e).splitlines()[-1][:500] if str(e) else repr(e)
    except Exception as e:  # timeouts, dead kernels
        status, error = "error", f"{type(e).__name__}: {e}"[:500]
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "name": "python3"}  # Colab-friendly
    nbformat.write(nb, path)
    return {
        "notebook": path.name,
        "status": status,
        "seconds": round(time.perf_counter() - t0, 1),
        "error": error,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800, help="per-cell timeout (s)")
    ap.add_argument(
        "--workdir", type=Path, default=None, help="cwd for the kernel (default: a temp dir)"
    )
    args = ap.parse_args()
    paths = sorted((ROOT / "notebooks").glob("*.ipynb")) if args.all else args.notebooks
    if not paths:
        ap.error("give notebooks or --all")
    import tempfile

    workdir = args.workdir or Path(tempfile.mkdtemp(prefix="masr_nb_"))
    _register_kernel()
    failed = 0
    for p in paths:
        res = run(p.resolve(), args.timeout, workdir)
        failed += res["status"] != "ok"
        print(json.dumps(res, ensure_ascii=False), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
