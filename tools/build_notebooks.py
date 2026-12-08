"""Build the course notebooks from their jupytext sources.

Sources live in ``src/<name>.py`` (jupytext "percent" format). Each one is
written to its own lab folder, ``<name>/<name>.ipynb``.

Usage:
    uv run python tools/build_notebooks.py            # convert everything
    uv run python tools/build_notebooks.py 01 02      # only names starting with 01, 02
    uv run python tools/build_notebooks.py --run 01   # convert, then execute with SMOKE=1
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import jupytext

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

KERNELSPEC = {"display_name": "Python 3", "language": "python", "name": "python3"}


def build(source: Path) -> Path:
    notebook = jupytext.read(source)
    notebook.metadata["kernelspec"] = KERNELSPEC
    notebook.metadata.pop("jupytext", None)
    for index, cell in enumerate(notebook.cells):
        cell["id"] = f"cell-{index:03d}"          # stable ids: a rebuild of an unchanged source changes nothing
    target = ROOT / source.stem / f"{source.stem}.ipynb"
    target.parent.mkdir(parents=True, exist_ok=True)
    jupytext.write(notebook, target, fmt="ipynb")
    return target


def execute(notebook: Path) -> int:
    """Run a notebook top to bottom in smoke mode; outputs are discarded."""
    env = {**os.environ, "SMOKE": "1"}
    command = [
        sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook",
        "--execute", "--ExecutePreprocessor.timeout=1200",
        "--output-dir", str(ROOT / ".smoke"), str(notebook),
    ]
    return subprocess.run(command, env=env, check=False).returncode


def main(argv: list[str]) -> int:
    run = "--run" in argv
    prefixes = [arg for arg in argv if not arg.startswith("--")]
    sources = sorted(SRC.glob("*.py"))
    if prefixes:
        sources = [s for s in sources if s.name.startswith(tuple(prefixes))]
    if not sources:
        print("no matching sources")
        return 1

    failed = []
    for source in sources:
        target = build(source)
        print(f"built {target.relative_to(ROOT)}")
        if run and execute(target) != 0:
            failed.append(target.name)
    if failed:
        print("FAILED:", ", ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
