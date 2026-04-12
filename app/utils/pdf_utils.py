"""
PDF Processing Utility.

Converts PDF pages to high-resolution images for visual indexing.
"""

import os
import fitz  # PyMuPDF
from PIL import Image


def pdf_to_images(pdf_path: str, dpi: int = 300)-> list[Image.Image]:
    """
    Convert each page of a PDF to a PIL Image.

    Args:
        pdf_path: Path to the PDF file.
        dpi: Resolution for rendering (higher = better quality).

    Returns:
        List of PIL Images, one per page.
    """
    doc = fitz.open(pdf_path)
    images = []

    zoom = dpi / 72  # 72 is the default DPI
    matrix = fitz.Matrix(zoom, zoom)

    for page_num in range(len(doc)):
        page = doc[page_num]
        pix = page.get_pixmap(matrix=matrix)
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        images.append(img)

    doc.close()
    return images


def save_pdf_pages(pdf_path: str, output_dir: str, dpi: int = 200) -> list[str]:
    """
    Convert PDF pages to images and save them.

    Args:
        pdf_path: Path to the PDF file.
        output_dir: Directory to save page images.
        dpi: Resolution for rendering.

    Returns:
        List of saved image file paths.
    """
    os.makedirs(output_dir, exist_ok=True)
    images = pdf_to_images(pdf_path, dpi)
    saved_paths = []

    base_name = os.path.splitext(os.path.basename(pdf_path))[0]

    for i, img in enumerate(images):
        fname = f"{base_name}_page_{i + 1}.png"
        fpath = os.path.join(output_dir, fname)
        img.save(fpath, "PNG")
        saved_paths.append(fpath)

    return saved_paths
