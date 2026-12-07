"""Bounded PDF extraction in a disposable process; no OCR or network access."""
import json
import re
import sys

PARSER_VERSION = "layout-v3-pdfplumber-0.11.11-ocr-eng"
MAX_PAGES = 40
MAX_CHARACTERS = 240000


def extract_fallback(path):
    from pypdf import PdfReader

    reader = PdfReader(path, strict=False)
    if reader.is_encrypted:
        return {"status": "encrypted", "pages": []}
    pages, remaining = [], MAX_CHARACTERS
    total_pages = len(reader.pages)
    for index in range(min(total_pages, MAX_PAGES)):
        text = reader.pages[index].extract_text() or ""
        text = re.sub(r"[ \t]+", " ", text.replace("\r", "")).strip()
        text = text[:remaining]
        if text:
            pages.append({"page": index + 1, "text": text})
        remaining -= len(text)
        if remaining <= 0:
            break
    return {"status": "parsed" if pages else "needs_ocr", "pages": pages, "text_pages": len(pages),
            "total_pages": total_pages, "partial": total_pages > MAX_PAGES or remaining <= 0,
            "parser_version": PARSER_VERSION}


def extract(path):
    import os
    try:
        from app.document_layout import recover
        output = recover(path, max_pages=MAX_PAGES, max_characters=MAX_CHARACTERS,
                         enable_ocr=os.getenv('RESEARCH_FULLTEXT_OCR','true').lower()=='true')
        output['parser_version'] = PARSER_VERSION
        return output
    except Exception:
        output = extract_fallback(path)
        output['warnings'] = ['layout_parser_failed; plain text fallback']
        output['parser_version'] = PARSER_VERSION + '-fallback'
        return output


if __name__ == "__main__":
    try:
        # Protect Linux workers against malformed/decompression-heavy PDFs.
        if sys.platform != "win32":
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (1536 * 1024**2, 1536 * 1024**2))
            resource.setrlimit(resource.RLIMIT_CPU, (100, 100))
        print(json.dumps(extract(sys.argv[1]), ensure_ascii=False))
    except Exception:
        print(json.dumps({"status": "parse_failed", "pages": []}))
