"""Text chunking module with overlap for preserving policy context."""


def _split_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a single text string into overlapping chunks."""
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Try to break at a paragraph, newline, or space boundary
            for sep in ("\n\n", "\n", " "):
                pos = text.rfind(sep, start, end)
                if pos > start + chunk_size // 2:
                    end = pos + len(sep)
                    break

        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_pages(
    pages: list[dict],
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[dict]:
    """Divide extracted PDF pages into overlapping chunks with metadata.

    Args:
        pages: List of page dicts from ingestion.extract_pages().
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlapping characters between consecutive chunks.

    Returns:
        List of chunk dicts with 'chunk_id', 'page', 'text', and 'source'.
    """
    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be smaller than chunk_size")

    all_chunks = []
    for page_data in pages:
        page_num = page_data["page"]
        source = page_data["source"]
        text = page_data["text"]
        if not text:
            continue

        splits = _split_text(text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        for idx, chunk_text in enumerate(splits):
            all_chunks.append({
                "chunk_id": f"{source}_p{page_num}_c{idx}",
                "page": page_num,
                "text": chunk_text,
                "source": source,
            })

    return all_chunks
