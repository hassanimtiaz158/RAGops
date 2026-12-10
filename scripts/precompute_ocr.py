"""One-off local helper: extract (and OCR) the corpus into JSON for review.

Used to write and verify the evaluation reference answers without running the
whole Docker stack.  The ingestion service performs the same extraction; the
OCR cache written here is keyed by (backend, dpi, document hash) and is reused
when the stack runs with the same OCR configuration.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "services" / "common"), str(ROOT / "services" / "ingestion")]

os.environ.setdefault("OCR_BACKEND", "rapidocr")
os.environ.setdefault("DATA_DIR", str(ROOT / "data" / "raw"))
os.environ.setdefault("PROCESSED_DIR", str(ROOT / "data" / "processed"))
os.environ.setdefault("OCR_DPI", "200")

from ragops_common.config import get_settings  # noqa: E402

from parsers import ParseError, extract_document  # noqa: E402

settings = get_settings()
out_dir = settings.processed_path / "documents"
out_dir.mkdir(parents=True, exist_ok=True)

for pdf in sorted(settings.raw_dir.glob("*.pdf")):
    target = out_dir / f"{pdf.stem}.json"
    if target.exists():
        print("cached", pdf.name)
        continue
    started = time.perf_counter()
    try:
        parsed = extract_document(pdf, settings)
    except ParseError as exc:
        print("FAILED", pdf.name, exc)
        continue
    payload = {
        "doc_id": parsed.doc_id,
        "title": parsed.title,
        "sha256": parsed.sha256,
        "text_pages": parsed.text_pages,
        "ocr_pages": parsed.ocr_pages,
        "ocr_confidence": parsed.ocr_confidence,
        "ocr_seconds": parsed.ocr_seconds,
        "warnings": parsed.warnings,
        "pages": [{"page": p.page, "text": p.text} for p in parsed.pages],
    }
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"{pdf.name}: pages={len(parsed.pages)} text={parsed.text_pages} ocr={parsed.ocr_pages} "
        f"chars={parsed.chars} ocr_conf={parsed.ocr_confidence} elapsed={time.perf_counter() - started:.1f}s"
    )
print("done")
