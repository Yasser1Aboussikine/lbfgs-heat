"""Build the report and slides PDFs with Typst.

Run:  uv run python report/build.py
"""

from pathlib import Path

# Typst is the typesetting program (like LaTeX). Here it is used through its Python package.
import typst

# parents[1] = two levels above this file = the root folder of the project.
ROOT = Path(__file__).resolve().parents[1]

# report.typ -> report.pdf, then slides.typ -> slides.pdf.
for name in ("report", "slides"):
    source = ROOT / "report" / f"{name}.typ"
    if source.exists():
        # root= lets the documents use the images in figures/.
        typst.compile(str(source), output=str(ROOT / "report" / f"{name}.pdf"), root=str(ROOT))
        print(f"built report/{name}.pdf")
