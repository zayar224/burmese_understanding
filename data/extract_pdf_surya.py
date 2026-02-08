import os
import argparse
from surya.ocr import run_ocr
from surya.model.detection import segformer
from surya.model.recognition.model import load_model as load_rec_model
from surya.model.recognition.processor import load_processor
from surya.input.load import load_from_folder, load_pdf
from tqdm import tqdm
import torch

def extract_text_surya(pdf_dir="data/pdfs", output_file="data/real_corpus.txt", langs=["my"]):
    """
    Extracts text from PDFs using Surya OCR.
    Surya provides high-quality OCR for Burmese and other languages.
    """
    if not os.path.exists(pdf_dir):
        print(f"Directory {pdf_dir} not found.")
        return

    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}.")
        return

    print("Loading Surya OCR models (this may take a moment)...")
    # Determine device
    if torch.backends.mps.is_available():
        device = torch.device("mps")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")
    
    print(f"Using device: {device}")
    
    det_model = segformer.load_model()
    det_processor = segformer.load_processor()
    rec_model = load_rec_model()
    rec_processor = load_processor()

    print(f"Found {len(pdf_files)} PDF files. Starting extraction...")
    
    total_lines = 0
    
    with open(output_file, "a", encoding="utf-8") as f:
        for pdf_file in pdf_files:
            file_path = os.path.join(pdf_dir, pdf_file)
            print(f"\nProcessing {pdf_file}...")
            
            try:
                # Load images from PDF (one per page)
                images, names = load_pdf(file_path)
                
                # Run OCR page by page to save memory
                for i, (image, name) in enumerate(zip(images, names)):
                    print(f"  OCR on page {i+1}/{len(images)}...")
                    
                    # Surya OCR returns a list of OCRResult objects
                    # langs=['my'] for Burmese
                    predictions = run_ocr([image], [langs], det_model, det_processor, rec_model, rec_processor)
                    
                    # predictions is a list containing one OCRResult for our single image
                    ocr_result = predictions[0]
                    
                    page_text = []
                    for text_line in ocr_result.text_lines:
                        text = text_line.text.strip()
                        if len(text) > 10: # Filter short noise
                            # Add Burmese punctuation if it looks like a sentence end
                            if not text.endswith("။") and not text.endswith("?"):
                                text += "။"
                            page_text.append(text)
                    
                    if page_text:
                        f.write("\n".join(page_text) + "\n")
                        total_lines += len(page_text)
                        
            except Exception as e:
                print(f"Error processing {pdf_file}: {e}")

    print(f"\nExtraction complete.")
    print(f"Appended {total_lines} lines to {output_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Surya OCR for Burmese PDFs")
    parser.add_argument("--pdf_dir", type=str, default="data/pdfs", help="Directory with PDFs")
    parser.add_argument("--output_file", type=str, default="data/real_corpus.txt", help="Output file")
    parser.add_argument("--langs", type=str, default="my", help="Comma-separated language codes")
    args = parser.parse_args()
    
    langs = args.langs.split(",")
    extract_text_surya(args.pdf_dir, args.output_file, langs)
