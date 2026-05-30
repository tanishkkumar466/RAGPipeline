from pathlib import Path


def load_pdf_pages(pdf_path):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SystemExit(
            "Missing PDF dependency. Run `python -m pip install -r requirements.txt`."
        ) from exc

    path = Path(pdf_path)
    reader = PdfReader(str(path))
    pages = []

    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        text = " ".join(text.split())
        if text:
            pages.append({"page": index, "text": text})

    if not pages:
        raise SystemExit(f"No extractable text found in `{path}`.")

    return pages
