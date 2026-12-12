
from pypdf import PdfReader
import io


def extract_text(pdf_bytes):

    reader = PdfReader(
        io.BytesIO(pdf_bytes)
    )

    full_text = ""

    for page in reader.pages:

        page_text = page.extract_text()

        if page_text:
            full_text += page_text + "\n"

    return full_text
