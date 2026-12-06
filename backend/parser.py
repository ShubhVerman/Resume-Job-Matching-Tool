import io

import pdfplumber
from docx import Document
from fastapi import HTTPException


def extract_pdf_text(data: bytes) -> str:
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        pages = [page.extract_text() or "" for page in pdf.pages]
    return "\n".join(pages)


def extract_docx_text(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)


def extract_text(data: bytes, file_type: str) -> str:
    try:
        if file_type == "pdf":
            text = extract_pdf_text(data)
        else:
            text = extract_docx_text(data)
    except Exception:
        raise HTTPException(
            status_code=422,
            detail=f"Could not read this {file_type.upper()} file. It may be damaged.",
        )

    if len(text.strip()) < 50:
        raise HTTPException(
            status_code=422,
            detail="Almost no text found. Is this a scanned image? "
                   "Please upload a text-based PDF or DOCX.",
        )

    return text