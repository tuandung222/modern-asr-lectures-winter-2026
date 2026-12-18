"""Remove machine-specific absolute paths from executed notebook outputs before committing them.

    python scripts/scrub_notebook_outputs.py            # rewrite notebooks/*.ipynb in place
    python scripts/scrub_notebook_outputs.py --check    # exit 1 if any output still leaks a path (CI)

Executed outputs are committed so readers see results, but warnings, tracebacks and printed temp
dirs carry paths of the machine that ran them (home dirs, shared volumes, env locations). Each such
path is replaced by a placeholder that keeps only its last component:
    /some/env/lib/python3.12/site-packages/transformers/x.py  ->  <site-packages>/transformers/x.py
    /home/alice/tmp/run.jsonl                                  ->  <path>/run.jsonl
Images are left alone. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# One linear-time pattern for an absolute path token (a single character-class run: no nested
# quantifiers, so long outputs can't trigger catastrophic backtracking). URLs are skipped because
# their slashes follow ":" or another "/" or a word character.
PATH = re.compile(r"(?<![\w.<>/])/[^\s'\"()<>\[\]{},;:|`]+")
ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")  # terminal colours (rich tracebacks, progress bars)
PRIVATE_ROOTS = (
    "mnt",
    "home",
    "Users",
    "root",
    "private",
    "var",
    "dev",
    "tmp",
    "opt",
    "scratch",
    "data",
    "workspace",
    "content",
    "kaggle",
    "usr",
    "nfs",
    "srv",
    "media",
)
# a leak = an absolute path under a machine-specific root that survived scrubbing
LEAK = re.compile(r"(?<![\w<>./])/(?:mnt|home|Users|root|private|var/folders|dev/shm|scratch)/")


def _replace(m: re.Match[str]) -> str:
    path = m.group(0)
    for marker in ("/site-packages/", "/dist-packages/"):
        if marker in path:
            return "<site-packages>/" + path.split(marker, 1)[1]
    parts = path.strip("/").split("/")
    if parts[0] not in PRIVATE_ROOTS or (parts[0] == "content" and len(parts) < 3):
        return (
            path  # e.g. /content/masr_lab09 on Colab, /v1/audio/transcriptions in an API URL path
        )
    last = parts[-1]
    # keep a file name (it tells the reader what was written); drop directory names, which often
    # embed user names (e.g. <user>_cache)
    return f"<path>/{last}" if len(parts) > 1 and "." in last.strip(".") else "<path>"


def _scrub_text(text: str) -> str:
    return PATH.sub(_replace, ANSI.sub("", text))


# stderr lines that only describe the machine that executed the notebook (driver/CUDA mismatch,
# optional C++ extensions, anonymous Hub access); a Colab reader would never see them
NOISE = re.compile(
    r"driver on your system is too old|_cuda_getDeviceCount\(\) > 0|"
    r"Skipping import of cpp extensions|unauthenticated requests to the HF Hub|"
    r"Failed to persist telemetry device ID"
)


def _drop_noise(cell: dict) -> None:
    kept = []
    for out in cell.get("outputs", []):
        if out.get("output_type") == "stream":  # `!cmd` output arrives on stdout
            text = out["text"] if isinstance(out["text"], str) else "".join(out["text"])
            lines = [ln for ln in text.splitlines(keepends=True) if not NOISE.search(ln)]
            if not "".join(lines).strip():
                continue
            out["text"] = lines
        kept.append(out)
    cell["outputs"] = kept


def _texts(output: dict):
    """Yield (container, key) pairs holding text in a notebook output."""
    if "text" in output:
        yield output, "text"
    if "traceback" in output:
        yield output, "traceback"
    if "evalue" in output:
        yield output, "evalue"
    for mime in ("text/plain", "text/html", "text/markdown", "application/json"):
        if mime in output.get("data", {}):
            yield output["data"], mime


def _apply(value, fn):
    if isinstance(value, list):
        return [fn(v) if isinstance(v, str) else v for v in value]
    return fn(value) if isinstance(value, str) else value


def process(path: Path, check: bool) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    leaks: list[str] = []
    for cell in nb.get("cells", []):
        if not check and cell.get("cell_type") == "code":
            _drop_noise(cell)
        for out in cell.get("outputs", []):
            for container, key in _texts(out):
                if check:
                    vals = container[key] if isinstance(container[key], list) else [container[key]]
                    leaks += [
                        m.group(0)
                        for v in vals
                        if isinstance(v, str)
                        for m in LEAK.finditer(ANSI.sub("", v))
                    ]
                else:
                    container[key] = _apply(container[key], _scrub_text)
    if not check:
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return leaks


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("notebooks", nargs="*", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    paths = args.notebooks or sorted((ROOT / "notebooks").glob("*.ipynb"))
    bad = 0
    for p in paths:
        leaks = process(p, args.check)
        if leaks:
            bad += 1
            print(
                f"{p.name}: {len(leaks)} absolute path(s) in outputs, e.g. {sorted(set(leaks))[:3]}"
            )
    if args.check and bad:
        print("run: python scripts/scrub_notebook_outputs.py")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
