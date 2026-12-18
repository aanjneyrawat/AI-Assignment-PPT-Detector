import pytesseract
from PIL import Image
from io import BytesIO
import fitz
from io import BytesIO
from pathlib import Path

import fitz
from pptx import Presentation
from docx import Document
from docx.table import Table
from docx.text.paragraph import Paragraph



def extract_pdf(file_bytes):
    """
    Extract text from PDF pages.
    Automatically uses OCR when a page has little
    or no selectable text.
    """

    # Configure Tesseract
    pytesseract.pytesseract.tesseract_cmd = (
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )

    pdf = fitz.open(stream=file_bytes, filetype="pdf")
    sections = []

    try:
        for page_number, page in enumerate(pdf, start=1):

            # First attempt: normal text extraction
            text = page.get_text("text").strip()

            extraction_method = "Text extraction"

            # Second attempt: OCR if text is missing or too short
            if len(text) < 40:

                try:
                    pix = page.get_pixmap(
                        dpi=300,
                        alpha=False
                    )

                    image = Image.open(
                        BytesIO(pix.tobytes("png"))
                    )

                    ocr_text = pytesseract.image_to_string(
                        image,
                        lang="eng"
                    ).strip()

                    if len(ocr_text) > len(text):
                        text = ocr_text
                        extraction_method = "OCR"

                except Exception as ocr_error:
                    print(
                        f"OCR failed on page {page_number}: "
                        f"{ocr_error}"
                    )

            sections.append({
                "section": f"Page {page_number}",
                "type": "PDF",
                "number": page_number,
                "text": text,
                "extraction_method": extraction_method
            })

    finally:
        pdf.close()

    return sections

def extract_pptx(file_bytes):
    """Extract text from PowerPoint slides."""

    presentation = Presentation(BytesIO(file_bytes))
    sections = []

    for slide_number, slide in enumerate(
        presentation.slides, start=1
    ):
        slide_text = []

        for shape in slide.shapes:

            if shape.has_text_frame:
                text = shape.text.strip()

                if text:
                    slide_text.append(text)

            if shape.has_table:
                for row in shape.table.rows:
                    cells = [
                        cell.text.strip()
                        for cell in row.cells
                    ]

                    slide_text.append(" | ".join(cells))

        sections.append({
            "section": f"Slide {slide_number}",
            "type": "PPTX",
            "number": slide_number,
            "text": "\n".join(slide_text)
        })

    return sections


def extract_docx(file_bytes):
    """Extract paragraphs and tables from Word documents."""

    document = Document(BytesIO(file_bytes))
    sections = []
    content = []

    for item in document.iter_inner_content():

        if isinstance(item, Paragraph):
            text = item.text.strip()

            if text:
                content.append(text)

        elif isinstance(item, Table):
            for row in item.rows:
                cells = [
                    cell.text.strip()
                    for cell in row.cells
                ]

                content.append(" | ".join(cells))

    sections.append({
        "section": "Document Content",
        "type": "DOCX",
        "number": 1,
        "text": "\n".join(content)
    })

    return sections


def extract_txt(file_bytes):
    """Extract text from TXT files."""

    try:
        text = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = file_bytes.decode("cp1252", errors="replace")

    return [{
        "section": "Text Content",
        "type": "TXT",
        "number": 1,
        "text": text.strip()
    }]


def extract_document(uploaded_file):
    """Main function to process uploaded documents."""

    filename = uploaded_file.name
    extension = Path(filename).suffix.lower()

    file_bytes = uploaded_file.getvalue()

    extractors = {
        ".pdf": extract_pdf,
        ".pptx": extract_pptx,
        ".docx": extract_docx,
        ".txt": extract_txt
    }

    if extension not in extractors:
        raise ValueError("Unsupported document format.")

    sections = extractors[extension](file_bytes)

    full_text = "\n\n".join(
        section["text"] for section in sections
    )

    return {
        "filename": filename,
        "file_type": extension.upper(),
        "total_sections": len(sections),
        "total_words": len(full_text.split()),
        "total_characters": len(full_text),
        "full_text": full_text,
        "sections": sections
    }
