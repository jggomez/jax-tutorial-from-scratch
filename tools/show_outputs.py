"""Print the text outputs of an executed smoke notebook: uv run python tools/show_outputs.py 02"""
import sys
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent
for path in sorted((ROOT / ".smoke").glob(f"{sys.argv[1]}*.ipynb")):
    for cell in nbformat.read(path, 4).cells:
        if cell.cell_type != "code":
            continue
        for output in cell.outputs:
            text = output.get("text") or output.get("evalue") or ""
            if text.strip():
                print(text.strip()[:700])
                print("---")
