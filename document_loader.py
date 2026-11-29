import io
from pypdf import PdfReader

MAX_FILE_SIZE_MB = 10

def validate_pdf(file_name: str, file_bytes: bytes) -> tuple[bool, str]:
    if not file_name.lower().endswith(".pdf"):
        return False, f"Invalid file format for '{file_name}'. Only PDF files are allowed."
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_FILE_SIZE_MB:
        return False, f"'{file_name}' exceeds the {MAX_FILE_SIZE_MB} MB size limit ({size_mb:.2f} MB)."
    return True, "Valid PDF."

def load_pdf_pages(file_name: str, file_bytes: bytes) -> list[dict]:
    """
    Extracts text page-by-page using pypdf, skipping empty pages safely
    and preserving source document name and 1-indexed page number.
    """
    is_valid, msg = validate_pdf(file_name, file_bytes)
    if not is_valid:
        raise ValueError(msg)

    reader = PdfReader(io.BytesIO(file_bytes))
    extracted_pages = []
    for page_idx, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())
        if cleaned:
            extracted_pages.append({
                "source": file_name,
                "page": page_idx,
                "text": cleaned
            })
    return extracted_pages
