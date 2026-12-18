"""PDF and text file extraction utilities with multi-page cleanup."""

from collections import Counter
from io import BytesIO
import os
import re
from pypdf import PdfReader

ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_TEXT_CHARS = 250_000


def _strip_repeated_pdf_headers_footers(page_texts: list[str]) -> list[str]:
    """Remove identical header/footer lines repeated across multiple PDF pages."""
    if len(page_texts) < 3:
        return page_texts

    edge_line_counts = Counter()
    for p_text in page_texts:
        lines = [ln.strip() for ln in p_text.splitlines() if ln.strip()]
        if not lines:
            continue
        candidates = set(lines[:2] + lines[-2:])
        for ln in candidates:
            if len(ln) <= 90:
                edge_line_counts[ln] += 1

    threshold = max(3, int(len(page_texts) * 0.4))
    repeated = {ln for ln, cnt in edge_line_counts.items() if cnt >= threshold}
    if not repeated:
        return page_texts

    cleaned_pages = []
    for p_text in page_texts:
        kept = [ln for ln in p_text.splitlines() if ln.strip() not in repeated]
        cleaned_pages.append("\n".join(kept))
    return cleaned_pages


def _clean_extracted_text(raw_text: str) -> str:
    """Normalize line breaks, de-hyphenate PDF wraps, preserve paragraphs and bullets."""
    if not raw_text:
        return ""

    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Fix hyphenated words split across PDF lines
    text = re.sub(r"([A-Za-z])-\n([A-Za-z])", r"\1\2", text)

    cleaned_lines = []
    for line in text.split("\n"):
        stripped = line.strip()
        # Strip isolated page numbers like "12", "Page 12", "12 / 30", "- 12 -"
        if re.fullmatch(r"[-–—\s]*(page\s*)?\d{1,4}(\s*(of|/)\s*\d{1,4})?[-–—\s]*", stripped, re.I):
            continue
        # Convert bullet glyphs into clean paragraph/list lines
        if re.match(r"^[•●▪▫◦‣\-–—\*]\s+", stripped):
            item_text = re.sub(r"^[•●▪▫◦‣\-–—\*]\s+", "", stripped)
            if item_text and item_text[-1] not in ".!?:":
                item_text += "."
            cleaned_lines.append("")
            cleaned_lines.append(item_text)
            continue
        # Keep standalone headings separated from the following body sentence
        if (
            stripped
            and len(stripped) <= 85
            and stripped[-1] not in ".!?,;:"
            and (
                re.match(r"^(\d+(?:\.\d+)*\.?\s+|chapter\s+\d+|section\s+\d+|unit\s+\d+)", stripped, re.I)
                or (len(stripped.split()) <= 8 and stripped[0].isupper())
            )
        ):
            cleaned_lines.append("")
            cleaned_lines.append(stripped + ".")
            cleaned_lines.append("")
            continue
        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)

    paragraphs = []
    for block in text.split("\n\n"):
        merged = re.sub(r"\s*\n\s*", " ", block).strip()
        if merged:
            paragraphs.append(merged)
    return "\n\n".join(paragraphs)


def _truncate_at_boundary(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    slice_text = text[:limit]
    last_break = max(slice_text.rfind("\n\n"), slice_text.rfind(". "))
    if last_break > limit * 0.7:
        return slice_text[: last_break + 1].strip(), True
    return slice_text.strip(), True


def extract_text_from_upload(file_storage) -> dict:
    """Extract and clean text from an uploaded PDF, TXT, or MD file."""
    if not file_storage or not file_storage.filename:
        raise ValueError("No file was uploaded.")

    filename = os.path.basename(file_storage.filename)
    _, ext = os.path.splitext(filename.lower())

    if ext not in ALLOWED_EXTENSIONS:
        raise ValueError("Unsupported file format. Please upload a .pdf, .txt, or .md file.")

    raw_bytes = file_storage.read()
    if not raw_bytes:
        raise ValueError("The uploaded file is empty (0 bytes).")

    page_count = 1
    if ext in {".txt", ".md"}:
        try:
            raw_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            raw_text = raw_bytes.decode("latin-1", errors="ignore")
    else:
        try:
            reader = PdfReader(BytesIO(raw_bytes))
        except Exception as exc:
            raise ValueError(f"Could not open this PDF file (it may be corrupted or invalid): {exc}") from exc

        if reader.is_encrypted:
            raise ValueError("This PDF is password-protected. Please upload an unlocked PDF.")

        page_count = len(reader.pages)
        if page_count == 0:
            raise ValueError("This PDF contains zero pages.")

        page_texts = []
        for page in reader.pages:
            extracted = page.extract_text() or ""
            if extracted.strip():
                page_texts.append(extracted)
        page_texts = _strip_repeated_pdf_headers_footers(page_texts)
        raw_text = "\n\n".join(page_texts)

    cleaned = _clean_extracted_text(raw_text)
    if not cleaned:
        raise ValueError(
            "No readable text was found in this file. If it is a scanned image PDF, please copy and paste the text directly."
        )

    cleaned, was_truncated = _truncate_at_boundary(cleaned, MAX_TEXT_CHARS)
    words = re.findall(r"\b\w+\b", cleaned)
    return {
        "text": cleaned,
        "filename": filename,
        "page_count": page_count,
        "char_count": len(cleaned),
        "word_count": len(words),
        "was_truncated": was_truncated,
    }


def resolve_study_text(raw_notes: str, uploaded_file) -> dict:
    """Resolve text either from an uploaded file or textarea input with validation."""
    notes = (raw_notes or "").strip()
    if uploaded_file and uploaded_file.filename:
        return extract_text_from_upload(uploaded_file)

    if not notes:
        raise ValueError("Please enter study notes or upload a PDF/TXT file.")

    if len(notes) > MAX_TEXT_CHARS:
        raise ValueError(
            f"Notes are too long ({len(notes):,} characters). Maximum supported length is {MAX_TEXT_CHARS:,} characters."
        )

    cleaned = _clean_extracted_text(notes)
    words = re.findall(r"\b\w+\b", cleaned)
    return {
        "text": cleaned,
        "filename": "Pasted Notes",
        "page_count": 1,
        "char_count": len(cleaned),
        "word_count": len(words),
        "was_truncated": False,
    }
