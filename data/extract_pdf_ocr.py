import os
import argparse
import fitz  # PyMuPDF
import easyocr
import numpy as np
from PIL import Image
from tqdm import tqdm
import torch

def extract_text_ocr(pdf_dir="data/pdfs", output_file="data/real_corpus.txt", lang='my'):
    """
    Extracts text from PDF pages using OCR (EasyOCR).
    Useful for scanned PDFs where pypdf returns empty text.
    """
    if not os.path.exists(pdf_dir):
        print(f"Directory {pdf_dir} not found.")
        return

    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}.")
        return

    print(f"Initializing EasyOCR for language: {lang}...")
    # gpu=True will use MPS on Mac if available via PyTorch
    reader = easyocr.Reader([lang], gpu=torch.backends.mps.is_available() or torch.cuda.is_available())
    
    print(f"Found {len(pdf_files)} PDF files. Starting OCR extraction...")
    
    total_extracted_lines = 0
    
    with open(output_file, "a", encoding="utf-8") as f:
        for pdf_file in pdf_files:
            file_path = os.path.join(pdf_dir, pdf_file)
            print(f"\nProcessing: {pdf_file}")
            
            try:
                doc = fitz.open(file_path)
                for page_num in tqdm(range(len(doc)), desc=f"OCR Pages in {pdf_file}"):
                    page = doc.load_page(page_num)
                    
                    # Render page to image (higher DPI for better OCR)
                    pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
                    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
                    
                    # Run OCR
                    # result is a list of tuples: (bbox, text, confidence)
                    results = reader.readtext(np.array(img))
                    
                    page_lines = []
                    for (_, text, prob) in results:
                        if prob > 0.2: # Simple confidence threshold
                            clean_text = text.strip()
                            if len(clean_text) > 5:
                                # Append a Burmese period if not present and likely needed
                                if not clean_text.endswith("။"):
                                    clean_text += "။"
                                page_lines.append(clean_text)
                    
                    if page_lines:
                        f.write("\n".join(page_lines) + "\n")
                        total_extracted_lines += len(page_lines)
                
                doc.close()
            except Exception as e:
                print(f"Error processing {pdf_file}: {e}")

    print(f"\nOCR Extraction complete.")
    print(f"Appended {total_extracted_lines} lines to {output_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OCR-based Burmese PDF text extraction")
    parser.add_argument("--pdf_dir", type=str, default="data/pdfs", help="Directory containing PDFs")
    parser.add_argument("--output_file", type=str, default="data/real_corpus.txt", help="Append to this file")
    parser.add_argument("--lang", type=str, default="my", help="Language code (my = Burmese)")
    args = parser.parse_args()
    
    extract_text_ocr(args.pdf_dir, args.output_file, args.lang)
