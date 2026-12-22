
from pypdf import PdfReader
from io import BytesIO


def extract_text_from_pdf(pdf_file):
    # Open the uploaded PDF
    reader = PdfReader(BytesIO(pdf_file))
    pages = []
    # Read each page
    for page_number, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "page_number": page_number + 1,
                "text": text
            })
    return pages
