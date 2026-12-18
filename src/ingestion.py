"""Read user uploads as data only. Pages and headings are hard boundaries."""

import hashlib, io, re
from pathlib import Path
from pypdf import PdfReader

LIMIT = 8 * 1024**2


def read_upload(name: str, data: bytes, version="", date=""):
    suffix = Path(name).suffix.lower()
    if suffix not in {".txt", ".md", ".pdf"} or not 0 < len(data) <= LIMIT:
        raise ValueError("Expected a nonempty PDF, TXT or MD up to 8 MiB")
    title = Path(name).stem
    if suffix == ".pdf":
        pdf = PdfReader(io.BytesIO(data))
        if len(pdf.pages) > 200:
            raise ValueError("200 page maximum")
        if pdf.metadata:
            title = pdf.metadata.title or title
            date = date or str(pdf.metadata.get("/CreationDate", ""))
        pages = enumerate(pdf.pages, 1)
    else:
        text = data.decode("utf-8-sig")
        if "\x00" in text:
            raise ValueError("Binary content")
        pages = [(None, text)]
    docs, issues, seen = [], [], set()
    identity = hashlib.sha256(data + str((version, date)).encode()).hexdigest()[:16]
    for number, page in pages:
        try:
            text = page.extract_text() if number else page
        except Exception as exc:
            issues.append(f"Page {number}: extraction failed ({type(exc).__name__})")
            continue
        if not text.strip():
            issues.append(f"Empty page {number}")
            continue
        heading = ""
        for i, part in enumerate(re.split(r"(?m)^(#{1,6} +[^\n]+)$", text)):
            if i % 2:
                heading = part.lstrip("# ").strip()
                continue
            if not part.strip():
                continue
            if (heading, part.strip()) in seen:
                issues.append(f"Duplicate section on page {number}, {heading}")
                continue
            seen.add((heading, part.strip()))
            docs.append(
                dict(
                    doc=f"{identity}/{number}/{i}",
                    source=Path(name).name,
                    title=title,
                    version=version,
                    date=date,
                    page=number,
                    section=heading,
                    text=part.strip(),
                )
            )
    if not docs:
        raise ValueError("No readable sections. " + " ".join(issues))
    return docs, issues


def chunk(docs, tokenizer, size=256, overlap=32):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < size")
    chunks = []
    for d in docs:
        spans = tokenizer.encode(d["text"], add_special_tokens=False).offsets
        for start in range(0, len(spans), size - overlap):
            stop = min(start + size, len(spans))
            text = d["text"][spans[start][0] : spans[stop - 1][1]]
            chunks.append(dict(d, text=text, id=f"{d['doc']}:{start}-{stop}"))
            if stop == len(spans):
                break
    if not chunks:
        raise ValueError("Empty corpus")
    return chunks
