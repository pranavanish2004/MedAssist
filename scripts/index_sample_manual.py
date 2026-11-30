"""Index the bundled demo manual from the command line (no browser needed).

Usage:
    python scripts/index_sample_manual.py
    python scripts/index_sample_manual.py path/to/manual.pdf
"""

from __future__ import annotations

import sys
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from config import get_settings  # noqa: E402
from pipeline import MedAssistEngine  # noqa: E402

DEFAULT_PDF = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "samples"
    / "MX-500_Infusion_Pump_Service_Manual.pdf"
)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    pdf_path = Path(args[0]) if args else DEFAULT_PDF

    if not pdf_path.exists():
        if pdf_path != DEFAULT_PDF:
            print(f"PDF not found: {pdf_path}")
            return 2
        from scripts.generate_sample_manual import build_manual

        build_manual(DEFAULT_PDF)
        print(f"Generated the demo manual at {DEFAULT_PDF}")

    engine = MedAssistEngine(get_settings())
    result = engine.ingest_pdf(pdf_path.read_bytes(), pdf_path.name)
    print(f"[{result.status}] {result.message}")
    print(f"Documents: {len(engine.list_documents())} · chunks in index: {engine.store.count()}")
    return 0 if result.status in {"ingested", "duplicate"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
