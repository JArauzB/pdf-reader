"""
PDF Extractor - Multi-library PDF text extraction with automatic fallback.

Tries multiple extraction strategies and returns the best result based on
text quality scoring.

Usage:
    python main.py --url "https://example.com/document.pdf"
    python main.py --url "https://example.com/document.pdf" --verbose
    python main.py --url "https://example.com/document.pdf" --output result.txt
"""

import argparse
import io
import logging
import os
import re
import sys
import tempfile
from pathlib import Path

import requests

# Fix Windows console encoding so Unicode text prints correctly
if hasattr(sys.stdout, 'buffer'):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'buffer'):
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

# Suppress noisy Tika startup logging
logging.getLogger('tika').setLevel(logging.ERROR)
logging.getLogger('tika.tika').setLevel(logging.ERROR)


# ─────────────────────────────────────────────
#  Text Quality Scorer
# ─────────────────────────────────────────────

def score_text(text: str) -> float:
    """
    Score text quality on a 0-100 scale.

    Criteria:
    - Length: more text is generally better
    - Alphanumeric density: ratio of useful characters
    - Word quality: proportion of "real" words (>=3 chars of letters)
    """
    if not text or not text.strip():
        return 0.0

    stripped = text.strip()
    total_chars = len(stripped)

    if total_chars < 10:
        return 0.0

    # Alphanumeric ratio
    alnum_chars = sum(1 for c in stripped if c.isalnum())
    alnum_ratio = alnum_chars / total_chars

    # Word quality: words with 3+ letter characters
    words = stripped.split()
    if not words:
        return 0.0
    good_words = [w for w in words if len(re.sub(r'[^a-zA-Z]', '', w)) >= 3]
    word_quality = len(good_words) / len(words)

    # Length score (saturates at 5000 chars)
    length_score = min(total_chars / 5000, 1.0)

    # Weighted composite
    score = (length_score * 40) + (alnum_ratio * 30) + (word_quality * 30)
    return round(score, 2)


# ─────────────────────────────────────────────
#  PDF Downloader
# ─────────────────────────────────────────────

def download_pdf(url: str, dest_path: str) -> bool:
    """Download a PDF from a URL to dest_path. Returns True on success."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (compatible; PDFExtractor/1.0)"}
        with requests.get(url, headers=headers, stream=True, timeout=60) as r:
            r.raise_for_status()
            with open(dest_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)
        return True
    except Exception as e:
        print(f"[ERROR] Failed to download PDF: {e}", file=sys.stderr)
        return False


# ─────────────────────────────────────────────
#  Extraction Strategies
# ─────────────────────────────────────────────

def extract_with_pdfplumber(pdf_path: str) -> tuple[str | None, str]:
    """Extract text using pdfplumber."""
    name = "pdfplumber"
    try:
        import pdfplumber
        text_parts = []
        with pdfplumber.open(pdf_path) as pdf:
            for page in pdf.pages:
                t = page.extract_text()
                if t:
                    text_parts.append(t)
        return "\n".join(text_parts), name
    except ImportError:
        return None, name
    except Exception as e:
        print(f"[WARN] {name} failed: {e}", file=sys.stderr)
        return None, name


def extract_with_pymupdf(pdf_path: str) -> tuple[str | None, str]:
    """Extract text using PyMuPDF (fitz)."""
    name = "pymupdf"
    try:
        import fitz  # PyMuPDF
        doc = fitz.open(pdf_path)
        text_parts = [page.get_text() for page in doc]
        doc.close()
        return "\n".join(text_parts), name
    except ImportError:
        return None, name
    except Exception as e:
        print(f"[WARN] {name} failed: {e}", file=sys.stderr)
        return None, name


def extract_with_tika(pdf_path: str) -> tuple[str | None, str]:
    """Extract text using Apache Tika (requires Java)."""
    name = "tika"
    try:
        from tika import parser as tika_parser
        parsed = tika_parser.from_file(pdf_path)
        content = parsed.get("content", "")
        return content, name
    except ImportError:
        return None, name
    except Exception as e:
        print(f"[WARN] {name} failed: {e}", file=sys.stderr)
        return None, name


def extract_with_pytesseract(pdf_path: str) -> tuple[str | None, str]:
    """
    Extract text using Tesseract OCR via pytesseract.
    Converts PDF pages to images first using pdf2image.
    """
    name = "pytesseract"
    try:
        import pytesseract
        from pdf2image import convert_from_path

        images = convert_from_path(pdf_path, dpi=200)
        text_parts = []
        for img in images:
            t = pytesseract.image_to_string(img)
            text_parts.append(t)
        return "\n".join(text_parts), name
    except ImportError as e:
        print(f"[WARN] {name} skipped – missing dependency: {e}", file=sys.stderr)
        return None, name
    except Exception as e:
        print(f"[WARN] {name} failed: {e}", file=sys.stderr)
        return None, name


def extract_with_easyocr(pdf_path: str) -> tuple[str | None, str]:
    """
    Extract text using EasyOCR (deep-learning OCR).
    Converts PDF pages to images first using pdf2image.
    Note: Downloads models on first run (~1GB).
    """
    name = "easyocr"
    try:
        import easyocr
        from pdf2image import convert_from_path

        # Initialize reader (downloads models if needed)
        reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        images = convert_from_path(pdf_path, dpi=150)

        text_parts = []
        for img in images:
            # EasyOCR works with numpy arrays or file paths
            import numpy as np
            img_array = np.array(img)
            results = reader.readtext(img_array, detail=0)
            text_parts.append(" ".join(results))

        return "\n".join(text_parts), name
    except ImportError as e:
        print(f"[WARN] {name} skipped – missing dependency: {e}", file=sys.stderr)
        return None, name
    except Exception as e:
        print(f"[WARN] {name} failed: {e}", file=sys.stderr)
        return None, name


# ─────────────────────────────────────────────
#  Extraction Pipeline
# ─────────────────────────────────────────────

ALL_EXTRACTORS = [
    extract_with_pdfplumber,
    extract_with_pymupdf,
    extract_with_tika,
    extract_with_pytesseract,
    extract_with_easyocr,
]

# Score threshold below which we consider text-based extraction failed
# and fall through to OCR methods
TEXT_METHOD_THRESHOLD = 20.0

TEXT_EXTRACTORS = [extract_with_pdfplumber, extract_with_pymupdf, extract_with_tika]
OCR_EXTRACTORS = [extract_with_pytesseract, extract_with_easyocr]


def run_extraction_pipeline(
    pdf_path: str,
    verbose: bool = False,
    min_score: float = 10.0,
) -> dict:
    """
    Run all extraction strategies and return the best result.

    Strategy:
    1. Try fast text-based extractors.
    2. If best text-based score < TEXT_METHOD_THRESHOLD, also run OCR extractors.
    3. Return the highest-scoring result overall.

    Returns a dict with keys: 'text', 'method', 'score', 'all_results'
    """
    results = []

    # --- Phase 1: Text-based extractors ---
    print("\n[INFO] Running text-based extractors...")
    for extractor in TEXT_EXTRACTORS:
        text, name = extractor(pdf_path)
        sc = score_text(text) if text else 0.0
        results.append({"method": name, "text": text, "score": sc})
        print(f"  [{name:>12}]  score={sc:6.2f}  chars={len(text) if text else 0}")

    best_text_score = max(r["score"] for r in results)

    # --- Phase 2: OCR extractors (if needed) ---
    if best_text_score < TEXT_METHOD_THRESHOLD:
        print(
            f"\n[INFO] Best text-based score ({best_text_score:.2f}) is below "
            f"threshold ({TEXT_METHOD_THRESHOLD}). Falling back to OCR extractors..."
        )
        for extractor in OCR_EXTRACTORS:
            text, name = extractor(pdf_path)
            sc = score_text(text) if text else 0.0
            results.append({"method": name, "text": text, "score": sc})
            print(f"  [{name:>12}]  score={sc:6.2f}  chars={len(text) if text else 0}")
    else:
        print(
            f"\n[INFO] Text-based extraction successful (score={best_text_score:.2f}). "
            "Skipping OCR."
        )

    # --- Pick the best ---
    valid_results = [r for r in results if r["score"] >= min_score and r["text"]]
    if not valid_results:
        return {
            "text": None,
            "method": None,
            "score": 0.0,
            "all_results": results,
        }

    best = max(valid_results, key=lambda r: r["score"])

    if verbose:
        print("\n--- All Results ---")
        for r in results:
            status = "<< BEST" if r["method"] == best["method"] else ""
            print(
                f"  [{r['method']:>12}]  score={r['score']:6.2f}  "
                f"chars={len(r['text']) if r['text'] else 0:>8}  {status}"
            )

    return {
        "text": best["text"],
        "method": best["method"],
        "score": best["score"],
        "all_results": results,
    }


# ─────────────────────────────────────────────
#  CLI Entry Point
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Extract text from a PDF URL using multiple libraries with fallback."
    )
    parser.add_argument("--url", required=True, help="URL of the PDF to extract text from.")
    parser.add_argument(
        "--output", default=None, help="Save extracted text to this file path."
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show all extraction results and scores."
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=10.0,
        help="Minimum quality score (0-100) to accept a result. Default: 10.",
    )
    args = parser.parse_args()

    print(f"[INFO] Downloading PDF from: {args.url}")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        if not download_pdf(args.url, tmp_path):
            print("[ERROR] Could not download PDF. Exiting.", file=sys.stderr)
            sys.exit(1)

        print(f"[INFO] PDF saved to temporary file: {tmp_path}")

        result = run_extraction_pipeline(
            pdf_path=tmp_path,
            verbose=args.verbose,
            min_score=args.min_score,
        )

        if result["text"]:
            print(f"\n[SUCCESS] Best method: {result['method']}  (score={result['score']:.2f})")
            if args.output:
                out_path = Path(args.output)
                out_path.write_text(result["text"], encoding="utf-8")
                print(f"[INFO] Output saved to: {out_path.resolve()}")
            else:
                print("\n" + "=" * 60)
                print(result["text"])
                print("=" * 60)
        else:
            print(
                "\n[FAILURE] None of the extraction methods produced usable text.\n"
                "Check that system dependencies (Tesseract, Java) are installed,\n"
                "and that the PDF URL is accessible.",
                file=sys.stderr,
            )
            sys.exit(2)

    finally:
        # Clean up temp file
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


if __name__ == "__main__":
    main()
