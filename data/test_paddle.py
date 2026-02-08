import fitz
import os
from paddleocr import PaddleOCR
from PIL import Image
import numpy as np

def test_paddleocr_burmese(pdf_path, output_img="data/test_page.png"):
    # 1. Render first page to image
    print(f"Rendering page 1 of {pdf_path}...")
    doc = fitz.open(pdf_path)
    page = doc.load_page(0)
    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    img.save(output_img)
    print(f"Saved test image to {output_img}")
    
    # 2. Run PaddleOCR
    print("Initializing PaddleOCR with lang='mi'...")
    # mi is often used for Myanmar in PaddleOCR
    ocr = PaddleOCR(use_textline_orientation=True, lang='mi')
    
    print("Running OCR...")
    result = ocr.ocr(output_img)
    
    print("\n--- OCR Results ---")
    if not result or not result[0]:
        print("No text detected.")
    else:
        for line in result[0]:
            print(f"Detected: {line[1][0]} (Confidence: {line[1][1]:.2f})")
    print("-------------------")
    
    doc.close()

if __name__ == "__main__":
    pdf = "data/pdfs/Grade 8 Myanmar 1.pdf"
    if os.path.exists(pdf):
        test_paddleocr_burmese(pdf)
    else:
        print(f"File not found: {pdf}")
