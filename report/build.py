"""Build the report and slides PDFs with Typst.

Run:  uv run python report/build.py
"""

from pathlib import Path

import typst

ROOT = Path(__file__).resolve().parents[1]

for name in ("report", "slides"):
    source = ROOT / "report" / f"{name}.typ"
    if source.exists():
        typst.compile(str(source), output=str(ROOT / "report" / f"{name}.pdf"), root=str(ROOT))
        print(f"built report/{name}.pdf")
