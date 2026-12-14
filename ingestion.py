"""PDF ingestion module for the University Academic & Hostel Policy Advisor."""

import os
from pypdf import PdfReader


def extract_pages(pdf_path: str) -> list[dict]:
    """Extract text from every page of the PDF, preserving 1-based page numbers.

    Args:
        pdf_path: Path to the source PDF file.

    Returns:
        A list of dicts with keys: 'page' (int), 'text' (str), 'source' (str).

    Raises:
        FileNotFoundError: If the PDF file does not exist.
        ValueError: If the PDF has no pages.
    """
    if not os.path.isfile(pdf_path):
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    reader = PdfReader(pdf_path)
    total_pages = len(reader.pages)
    if total_pages == 0:
        raise ValueError(f"PDF file contains 0 pages: {pdf_path}")

    filename = os.path.basename(pdf_path)
    pages = []
    empty_pages = []

    for idx, page in enumerate(reader.pages, start=1):
        text = (page.extract_text() or "").strip()
        if not text:
            empty_pages.append(idx)
        pages.append({
            "page": idx,
            "text": text,
            "source": filename,
        })

    if empty_pages:
        print(f"Warning: Pages with missing or unreadable text: {empty_pages}")

    return pages
