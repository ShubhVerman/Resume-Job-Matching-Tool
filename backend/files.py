from fastapi import HTTPException

MAX_FILE_SIZE_MB = 5
MAX_FILE_SIZE = MAX_FILE_SIZE_MB * 1024 * 1024


def detect_file_type(data: bytes) -> str | None:
    if data.startswith(b"%PDF-"):
        return "pdf"
    if data.startswith(b"PK"):
        return "docx"
    return None


def validate_file(data: bytes) -> str:
    if len(data) == 0:
        raise HTTPException(status_code=400, detail="The uploaded file is empty.")

    if len(data) > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=413,
            detail=f"File is larger than {MAX_FILE_SIZE_MB} MB.",
        )

    file_type = detect_file_type(data)
    if file_type is None:
        raise HTTPException(
            status_code=415,
            detail="Only real PDF or DOCX files are supported.",
        )

    return file_type