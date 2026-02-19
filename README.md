# PDF Extractor

A robust PDF text extraction tool that uses multiple libraries with automatic fallback. Give it a URL pointing to a PDF, and it will try every available extraction method, then return the best result.

## System Requirements

Before installing Python dependencies, ensure the following system tools are available:

| Dependency | Required For | Install |
|---|---|---|
| [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki) | `pytesseract` | Download and install. Add to PATH. |
| [Java (JRE 8+)](https://www.java.com/en/download/) | `tika` | Download and install. Add to PATH. |

> **Note**: `easyocr` will download deep learning models (~1GB) on first run.

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --url "https://example.com/document.pdf"
```

### Options

| Flag | Description | Default |
|---|---|---|
| `--url` | URL of the PDF to extract text from | Required |
| `--output` | Save best result to a text file | None (prints to console) |
| `--verbose` | Show all extraction results and scores | False |
| `--min-score` | Minimum quality score to accept a result (0-100) | 10 |

## How It Works

The extractor runs 5 different extraction strategies and scores each result:

1. **pdfplumber** – text-based, great for structured PDFs
2. **pymupdf (fitz)** – fast text-based extraction
3. **tika** – Apache Tika, broad format support (needs Java)
4. **pytesseract** – Tesseract OCR, great for scanned docs
5. **easyocr** – Deep learning OCR, best for complex/noisy images

Each result is scored on:
- Text length
- Alphanumeric character density
- Estimated word count and word quality

The highest-scoring result is returned.
