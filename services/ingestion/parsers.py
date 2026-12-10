"""PDF parsing with a text-layer fast path and OCR fallback.

The UBL corpus contains both born-digital PDFs and scanned pages (Motor,
Home, Personal Accident).  Text-layer extraction is attempted first; pages
without a usable text layer are rasterised and OCR'd.  OCR output is cached
per document hash, so re-indexing with different chunk settings never pays
the OCR cost twice.

Two OCR backends are supported via ``OCR_BACKEND``:

* ``tesseract`` (default) - fast on CPU, installed in the ingestion image,
  one process call per page.
* ``rapidocr`` - pure-pip ONNX backend, no system dependency; kept as a
  fallback for environments without tesseract, at the cost of much higher
  CPU time on this hardware (measured in the report).
"""

from __future__ import annotations

import hashlib
import io
import os
import re
import shutil
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from ragops_common.chunking import PageText, normalize_text
from ragops_common.config import Settings
from ragops_common.logging import get_logger

log = get_logger("ingestion.parse")

_rapid_engine = None
_rapid_lock = threading.Lock()
_rapid_init_lock = threading.Lock()

TITLE_BY_FILE = {
    "Motor-Insurance-Policy-Wording": "Motor Insurance Policy Wording",
    "Home-Insurance-Policy-Wording": "Home Insurance Policy Wording",
    "Personal-Accident-Insurance-Policy-Wording": "Personal Accident Insurance Policy Wording",
    "Domestic-Air-Travel-Policy-Wording": "Domestic Air Travel Policy Wording",
    "Policy-Wording-ScheduleEx.-Countries": "Schedule of Countries (Travel Policy)",
}


class ParseError(RuntimeError):
    pass


@dataclass
class ParsedDocument:
    path: Path
    doc_id: str
    title: str
    sha256: str
    pages: list[PageText]
    size_bytes: int
    text_pages: int = 0
    ocr_pages: int = 0
    ocr_confidence: float = 0.0
    ocr_seconds: float = 0.0
    ocr_backend: str = ""
    warnings: list[str] = field(default_factory=list)

    @property
    def chars(self) -> int:
        return sum(len(p.text) for p in self.pages)


def document_title(path: Path) -> str:
    stem = path.stem
    if stem in TITLE_BY_FILE:
        return TITLE_BY_FILE[stem]
    return re.sub(r"[-_]+", " ", stem).strip()


def document_id(path: Path) -> str:
    return re.sub(r"[^a-z0-9]+", "-", path.stem.lower()).strip("-")


def _render(page: "pymupdf.Page", dpi: int):
    import numpy as np

    pix = page.get_pixmap(dpi=dpi)
    image = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        image = image[:, :, :3]
    elif pix.n == 1:
        image = np.repeat(image, 3, axis=2)
    return image


def _tesseract_path(settings: Settings) -> str:
    if settings.tesseract_cmd:
        return settings.tesseract_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    for candidate in (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        "/usr/bin/tesseract",
    ):
        if Path(candidate).exists():
            return candidate
    raise ParseError("Tesseract binary not found; set TESSERACT_CMD or install tesseract-ocr")


def _ocr_tesseract(image, settings: Settings) -> tuple[str, float]:
    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = _tesseract_path(settings)
    pil = Image.fromarray(image)
    data = pytesseract.image_to_data(
        pil,
        lang=settings.ocr_languages,
        config="--oem 3 --psm 3",
        output_type=pytesseract.Output.DICT,
    )
    lines: dict[tuple[int, int, int], list[str]] = {}
    confidences: list[float] = []
    for i, word in enumerate(data["text"]):
        word = (word or "").strip()
        if not word:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        if conf < 0:
            continue
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        lines.setdefault(key, []).append(word)
        confidences.append(conf)
    text = "\n".join(" ".join(words) for _, words in sorted(lines.items()))
    confidence = (sum(confidences) / len(confidences) / 100.0) if confidences else 0.0
    return text, round(confidence, 4)


def _get_rapid_engine():
    global _rapid_engine
    if _rapid_engine is not None:
        return _rapid_engine
    with _rapid_init_lock:
        if _rapid_engine is None:
            from rapidocr_onnxruntime import RapidOCR

            started = time.perf_counter()
            _rapid_engine = RapidOCR()
            log.info("ocr_engine_loaded", extra={"engine": "rapidocr",
                                                 "load_ms": round((time.perf_counter() - started) * 1000, 1)})
    return _rapid_engine


def _ocr_rapidocr(image, settings: Settings) -> tuple[str, float]:
    engine = _get_rapid_engine()
    with _rapid_lock:  # ONNX session is not thread-safe for this workload
        result, _ = engine(image)
    if not result:
        return "", 0.0
    lines = sorted(result, key=lambda r: (min(p[1] for p in r[0]), min(p[0] for p in r[0])))
    text = "\n".join(r[1] for r in lines if r[1])
    confidence = sum(float(r[2]) for r in lines) / len(lines)
    return text, round(confidence, 4)


def _ocr_page(page: "pymupdf.Page", settings: Settings, cache_file: Path | None) -> tuple[str, float]:
    if cache_file and cache_file.exists():
        return cache_file.read_text(encoding="utf-8"), 0.0

    image = _render(page, settings.ocr_dpi)
    if settings.ocr_backend == "rapidocr":
        text, confidence = _ocr_rapidocr(image, settings)
    else:
        text, confidence = _ocr_tesseract(image, settings)

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(text, encoding="utf-8")
    return text, confidence


def extract_document(path: Path, settings: Settings) -> ParsedDocument:
    path = Path(path)
    if not path.exists():
        raise ParseError(f"File not found: {path.name}")
    if path.suffix.lower() != ".pdf":
        raise ParseError(f"Unsupported file type: {path.suffix or 'none'} (PDF required)")

    data = path.read_bytes()
    if not data.startswith(b"%PDF"):
        raise ParseError("File is not a valid PDF (missing %PDF header)")
    size_mb = len(data) / (1024 * 1024)
    if size_mb > settings.max_pdf_mb:
        raise ParseError(f"PDF too large: {size_mb:.1f} MB > {settings.max_pdf_mb} MB")

    digest = hashlib.sha256(data).hexdigest()
    doc_id = document_id(path)
    title = document_title(path)
    ocr_cache_dir = settings.processed_path / "ocr" / f"{settings.ocr_backend}-{settings.ocr_dpi}" / digest

    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except Exception as exc:  # noqa: BLE001
        raise ParseError(f"Cannot open PDF: {type(exc).__name__}") from exc

    pages: list[PageText] = []
    text_pages = ocr_pages = 0
    confidences: list[float] = []
    ocr_seconds = 0.0
    warnings: list[str] = []

    try:
        for index in range(doc.page_count):
            page = doc[index]
            raw = page.get_text("text") or ""
            if len(raw.strip()) >= settings.ocr_min_chars or not settings.ocr_enabled:
                pages.append(PageText(page=index + 1, text=normalize_text(raw)))
                text_pages += 1
                continue

            started = time.perf_counter()
            try:
                ocr_text, confidence = _ocr_page(page, settings, ocr_cache_dir / f"{index + 1:03d}.txt")
                ocr_pages += 1
                ocr_seconds += time.perf_counter() - started
                if ocr_text.strip():
                    confidences.append(confidence)
                pages.append(PageText(page=index + 1, text=normalize_text(ocr_text)))
            except Exception as exc:  # noqa: BLE001 - one bad page must not kill the document
                warnings.append(f"page {index + 1}: OCR failed ({type(exc).__name__})")
                log.warning("ocr_page_failed", extra={"document": path.name, "page": index + 1,
                                                      "error": str(exc)[:200]})
                pages.append(PageText(page=index + 1, text=""))
    finally:
        doc.close()

    if not any(p.text.strip() for p in pages):
        raise ParseError("No extractable text (text layer empty and OCR produced nothing)")

    return ParsedDocument(
        path=path,
        doc_id=doc_id,
        title=title,
        sha256=digest,
        pages=pages,
        size_bytes=len(data),
        text_pages=text_pages,
        ocr_pages=ocr_pages,
        ocr_confidence=round(sum(confidences) / len(confidences), 4) if confidences else 0.0,
        ocr_seconds=round(ocr_seconds, 2),
        ocr_backend=settings.ocr_backend,
        warnings=warnings,
    )
