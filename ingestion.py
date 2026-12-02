import io
import re
from typing import List, Dict, Any

import fitz
from docx import Document


def extract_pages(filename: str, file_bytes: bytes) -> List[Dict[str, Any]]:
    """Extract text while preserving PDF page numbers where available."""
    suffix = filename.lower().rsplit(".", 1)[-1]
    pages = []

    if suffix == "pdf":
        with fitz.open(stream=file_bytes, filetype="pdf") as pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    pages.append({"page": page_number, "text": text})
    elif suffix == "docx":
        document = Document(io.BytesIO(file_bytes))
        text_parts = [p.text.strip() for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    text_parts.append(" | ".join(cells))
        full_text = "\n".join(text_parts).strip()
        if full_text:
            pages.append({"page": None, "text": full_text})
    elif suffix == "txt":
        text = file_bytes.decode("utf-8", errors="replace").strip()
        if text:
            pages.append({"page": None, "text": text})
    else:
        raise ValueError("Unsupported file type. Upload PDF, DOCX or TXT.")

    return pages


def chunk_pages(
    pages: List[Dict[str, Any]],
    chunk_size: int = 1100,
    overlap: int = 160,
) -> List[Dict[str, Any]]:
    """Split extracted page text into overlapping character-based chunks."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0.")

    chunks = []
    chunk_number = 0
    for page_item in pages:
        text = re.sub(r"\s+", " ", page_item.get("text", "")).strip()
        page_number = page_item.get("page")
        if not text:
            continue

        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + int(chunk_size * 0.7), end)
                if boundary > start:
                    end = boundary

            piece = text[start:end].strip()
            if piece:
                chunks.append({
                    "chunk": chunk_number,
                    "page": page_number,
                    "text": piece,
                })
                chunk_number += 1

            if end >= len(text):
                break
            start = max(end - overlap, start + 1)

    return chunks
