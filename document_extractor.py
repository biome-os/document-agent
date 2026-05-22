"""
document_extractor.py — Fully local document text extraction and field parsing.

Supports:
  - PDF text layer extraction via pdfminer.six (text-based PDFs)
  - Image OCR via EasyOCR (deep-learning, no system binary required)
  - Scanned PDF → OCR via pdf2image (requires poppler system package)
  - Simple regex-based local field extraction for common document types

All operations are fully offline — no data is sent externally.
EasyOCR downloads its model weights on first use (~100 MB, cached locally).
pdf2image is optional; without it, scanned PDFs cannot be OCR'd.

System dependency (for pdf2image only):
  - Poppler: brew install poppler  (macOS)
             apt-get install poppler-utils  (Linux)
"""
from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path

logger = logging.getLogger(__name__)

# ── Optional dependency detection ─────────────────────────────────────────────

try:
    from pdfminer.high_level import extract_text as _pdfminer_extract
    from pdfminer.high_level import extract_pages as _pdfminer_pages
    _PDFMINER_OK = True
except ImportError:
    _PDFMINER_OK = False
    logger.warning("pdfminer.six not installed — PDF text extraction unavailable")

try:
    import easyocr as _easyocr
    import numpy as _np
    _OCR_OK = True
except ImportError:
    _OCR_OK = False
    logger.warning("easyocr not installed — OCR unavailable (pip install easyocr)")

try:
    from pdf2image import convert_from_path as _pdf2img
    _PDF2IMG_OK = True
except ImportError:
    _PDF2IMG_OK = False
    logger.warning("pdf2image not installed — scanned-PDF OCR unavailable")

# ── File type constants ────────────────────────────────────────────────────────

_IMG_EXTS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp", ".gif"}
_PDF_EXT  = {".pdf"}
_CSV_EXTS = {".csv"}
_ALL_EXTS = _PDF_EXT | _IMG_EXTS | _CSV_EXTS

# ── Field extraction patterns ──────────────────────────────────────────────────
# Each entry maps a canonical field name (or prefix) to a list of regex patterns.
# group(1) is used when the pattern has a capture group; otherwise group(0).

_PATTERNS: dict[str, list[str]] = {
    "date": [
        r"(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})",
        r"(\d{4}[/\-\.]\d{1,2}[/\-\.]\d{1,2})",
        r"((?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+\d{4})",
        r"(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{4})",
    ],
    "email": [
        r"([A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,})",
    ],
    "phone": [
        r"(\+?1?[\s.\-]?\(?\d{3}\)?[\s.\-]?\d{3}[\s.\-]?\d{4})",
    ],
    "amount": [
        r"(\$[\d,]+(?:\.\d{2})?)",
        r"((?:USD|EUR|GBP|CAD|AUD)\s*[\d,]+(?:\.\d{2})?)",
    ],
    "total": [
        r"(?:Total|Grand\s+Total|Amount\s+Due|Balance\s+Due|Total\s+Due)[\s:]*\$?([\d,]+(?:\.\d{2})?)",
    ],
    "subtotal": [
        r"(?:Subtotal|Sub[\-\s]total)[\s:]*\$?([\d,]+(?:\.\d{2})?)",
    ],
    "tax": [
        r"(?:Tax|VAT|GST|HST)[\s:]*\$?([\d,]+(?:\.\d{2})?)",
    ],
    "invoice_number": [
        r"(?:Invoice|Inv|INV)[\s#]*(?:No\.?|Number)?[\s:]+([A-Z0-9\-/]+)",
    ],
    "po_number": [
        r"(?:P\.?O\.?|Purchase\s+Order)[\s#]*(?:No\.?|Number)?[\s:]+([A-Z0-9\-/]+)",
    ],
    "url": [
        r"(https?://[^\s\)\"']+)",
    ],
    "zip_code": [
        r"\b(\d{5}(?:-\d{4})?)\b",
    ],
    "name": [
        r"(?:Name|From|To|Customer|Client|Vendor|Supplier)[\s:]+([A-Z][A-Za-z\s,\.]{2,50}?)(?:\n|,\s*\w+:)",
    ],
    "address": [
        r"(?:Address|Bill\s+To|Ship\s+To)[\s:]+([^\n]{5,120})",
    ],
}


class DocumentExtractor:
    """Fully local document processor — reads files, extracts text, parses fields."""

    def __init__(self) -> None:
        self._ocr_langs: list[str] = ["en"]
        self._max_size_mb = 50.0
        self._allowed_roots: list[Path] = []
        # Lazy-loaded EasyOCR reader — expensive to init (loads DL model)
        self._ocr_reader = None
        self._ocr_reader_langs: list[str] = []
        self._ocr_lock = threading.Lock()

    def update_settings(self, settings: dict) -> None:
        # EasyOCR uses 2–5 char codes: 'en', 'fr', 'ch_sim', 'ja', etc.
        # Accept '+' or ',' as separator: "en+fr" → ['en', 'fr']
        raw_lang = str(settings.get("doc_ocr_language", "en")).strip() or "en"
        langs = [l.strip() for l in re.split(r"[+,\s]+", raw_lang) if l.strip()]
        if langs != self._ocr_langs:
            self._ocr_langs = langs
            self._ocr_reader = None  # force re-init on next OCR call

        try:
            self._max_size_mb = float(settings.get("doc_max_file_size_mb", 50))
        except (ValueError, TypeError):
            self._max_size_mb = 50.0

        raw_paths = settings.get("doc_allowed_paths", "") or ""
        roots: list[Path] = []
        for p in re.split(r"[;\n,]+", str(raw_paths)):
            p = p.strip()
            if p:
                expanded = os.path.expandvars(p)
                roots.append(Path(expanded).expanduser().resolve())
        self._allowed_roots = roots

        logger.info(
            "DocumentExtractor updated: ocr_langs=%s max_size=%.0fMB allowed=%s",
            self._ocr_langs,
            self._max_size_mb,
            [str(r) for r in self._allowed_roots] or "(unrestricted)",
        )

    @property
    def capabilities(self) -> dict:
        return {
            "pdf_text":   _PDFMINER_OK,
            "image_ocr":  _OCR_OK,
            "pdf_ocr":    _PDF2IMG_OK and _OCR_OK,
            "supported_formats": sorted(_ALL_EXTS),
        }

    # ── Path validation ───────────────────────────────────────────────────────

    def _resolve(self, path_str: str) -> Path:
        expanded = os.path.expandvars(path_str.strip())
        resolved = Path(expanded).expanduser().resolve()

        if resolved.suffix.lower() not in _ALL_EXTS:
            raise ValueError(
                f"Unsupported file type {resolved.suffix!r}. "
                f"Supported: {sorted(_ALL_EXTS)}"
            )
        if not resolved.exists():
            raise FileNotFoundError(f"File not found: {resolved}")

        size_mb = resolved.stat().st_size / (1024 * 1024)
        if size_mb > self._max_size_mb:
            raise ValueError(
                f"File too large: {size_mb:.1f} MB (limit {self._max_size_mb:.0f} MB)"
            )

        if self._allowed_roots:
            for root in self._allowed_roots:
                try:
                    resolved.relative_to(root)
                    return resolved
                except ValueError:
                    continue
            roots_str = ", ".join(str(r) for r in self._allowed_roots)
            raise PermissionError(
                f"Path {resolved} is not within any allowed root: {roots_str}"
            )
        return resolved

    # ── Public API ────────────────────────────────────────────────────────────

    def convert_to_text(self, path_str: str) -> dict:
        """Extract plain text from a PDF, image, or CSV. Returns {text, page_count, method, file_type}."""
        path = self._resolve(path_str)
        ext = path.suffix.lower()

        if ext in _CSV_EXTS:
            text, pages, method = self._read_csv(path)
        elif ext in _IMG_EXTS:
            text, pages, method = self._ocr_image(path)
        else:
            text, pages, method = self._extract_pdf(path)

        return {
            "text": text,
            "page_count": pages,
            "method": method,
            "file_type": ext.lstrip("."),
            "char_count": len(text),
        }

    def extract_fields_local(self, text: str, fields: list[str]) -> dict:
        """
        Extract specific fields from *text* using regex.

        For known fields (date, email, total, etc.) uses curated patterns.
        For unknown fields: searches for '{field_name}:' or '{field_name} ' followed by a value.
        """
        result: dict = {}
        for field in fields:
            key = field.lower().replace(" ", "_")
            value = self._match_known(text, key) or self._match_generic(text, field)
            result[field] = value
        return result

    # ── Text extraction internals ─────────────────────────────────────────────

    def _read_csv(self, path: Path) -> tuple[str, int, str]:
        """Read a CSV file and return its content as plain text."""
        import csv as _csv
        rows: list[list[str]] = []
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as f:
            reader = _csv.reader(f)
            for row in reader:
                rows.append(row)
        text = "\n".join(",".join(cell for cell in row) for row in rows)
        return text, 1, "csv"

    def _extract_pdf(self, path: Path) -> tuple[str, int, str]:
        if _PDFMINER_OK:
            try:
                text = _pdfminer_extract(str(path))
                pages = sum(1 for _ in _pdfminer_pages(str(path)))
                # If pdfminer returned meaningful text, use it
                if text.strip():
                    return text, pages, "pdfminer"
            except Exception as exc:
                logger.warning("pdfminer failed on %s: %s", path.name, exc)

        # Fallback: render pages to images and OCR them
        if _PDF2IMG_OK and _OCR_OK:
            return self._ocr_pdf(path)

        # Nothing worked
        if not _PDFMINER_OK and not (_PDF2IMG_OK and _OCR_OK):
            raise RuntimeError(
                "No PDF extraction library available. "
                "Install pdfminer.six (text PDFs) or pdf2image+easyocr (scanned PDFs)."
            )
        if _PDFMINER_OK:
            logger.warning(
                "PDF %s appears to be scanned/image-only but pdf2image is not installed. "
                "Install pdf2image and poppler for OCR fallback.",
                path.name,
            )
            return "", 0, "pdfminer-empty"

        raise RuntimeError("Cannot extract text from PDF — install pdfminer.six or pdf2image+easyocr.")

    def _get_reader(self):
        """Return the EasyOCR reader, initialising it on first call (thread-safe)."""
        with self._ocr_lock:
            if self._ocr_reader is None or self._ocr_reader_langs != self._ocr_langs:
                logger.info(
                    "Initialising EasyOCR reader for %s "
                    "(first use may download model weights ~100 MB)…",
                    self._ocr_langs,
                )
                self._ocr_reader = _easyocr.Reader(self._ocr_langs, gpu=False)
                self._ocr_reader_langs = self._ocr_langs[:]
                logger.info("EasyOCR reader ready")
        return self._ocr_reader

    def _ocr_pdf(self, path: Path) -> tuple[str, int, str]:
        images = _pdf2img(str(path))
        reader = self._get_reader()
        page_texts = [
            "\n".join(item[1] for item in reader.readtext(_np.array(img)))
            for img in images
        ]
        return "\n\n".join(page_texts), len(images), "ocr-pdf"

    def _ocr_image(self, path: Path) -> tuple[str, int, str]:
        if not _OCR_OK:
            raise RuntimeError(
                "easyocr not installed. Run: pip install easyocr"
            )
        reader = self._get_reader()
        result = reader.readtext(str(path))
        text = "\n".join(item[1] for item in result)
        return text, 1, "ocr-image"

    # ── Field matching internals ──────────────────────────────────────────────

    def _match_known(self, text: str, field_key: str) -> str | None:
        """Try curated regex patterns for known field types."""
        for known, patterns in _PATTERNS.items():
            if known in field_key or field_key in known:
                for pat in patterns:
                    m = re.search(pat, text, re.IGNORECASE)
                    if m:
                        value = (m.group(1) if m.lastindex else m.group(0)).strip()
                        if value:
                            return value
        return None

    def _match_generic(self, text: str, field: str) -> str | None:
        """Generic: look for '{field}:' or '{field} ' followed by a value on the same line."""
        escaped = re.escape(field.replace("_", " "))
        pattern = re.compile(
            r"(?i)" + escaped + r"[\s:]+([^\n]{1,100})",
        )
        m = pattern.search(text)
        if m:
            return m.group(1).strip().rstrip(".,;")
        return None
