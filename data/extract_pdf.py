import os
import argparse
from pypdf import PdfReader
from tqdm import tqdm

def extract_text_from_pdfs(pdf_dir="data/pdfs", output_file="data/real_corpus.txt"):
    """
    Extracts text from all PDF files in a directory and appends it to the corpus file.
    """
    if not os.path.exists(pdf_dir):
        os.makedirs(pdf_dir)
        print(f"Created directory: {pdf_dir}")
        print("Please place your Burmese PDF files in this directory and run the script again.")
        return

    pdf_files = [f for f in os.listdir(pdf_dir) if f.lower().endswith('.pdf')]
    
    if not pdf_files:
        print(f"No PDF files found in {pdf_dir}.")
        return

    print(f"Found {len(pdf_files)} PDF files. Extracting text...")
    
    total_pages = 0
    extracted_lines = 0
    
    with open(output_file, "a", encoding="utf-8") as f:
        for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
            file_path = os.path.join(pdf_dir, pdf_file)
            try:
                reader = PdfReader(file_path)
                for page_num, page in enumerate(reader.pages):
                    text = page.extract_text()
                    
                    # DEBUG: Print first page content
                    if page_num == 0:
                        print(f"--- DEBUG: Content from {pdf_file} Page 0 ---")
                        print(f"Text Length: {len(text) if text else 0}")
                        if text:
                            print(text[:500])
                        else:
                            print("[NO TEXT EXTRACTED - LIKELY SCANNED IMAGE]")
                        print("---------------------------------------------")

                    if text:
                        # Basic cleaning for Burmese text
                        lines = text.split('\n')
                        for line in lines:
                            clean_line = line.strip()
                            if len(clean_line) > 20: # Filter out short noise/headers
                                # Check if line contains Burmese characters (basic range check)
                                if any("\u1000" <= c <= "\u109F" for c in clean_line):
                                    f.write(clean_line + "\n")
                                    extracted_lines += 1
                    total_pages += 1
            except Exception as e:
                print(f"Error reading {pdf_file}: {e}")

    print(f"Extraction complete.")
    print(f"Processed {len(pdf_files)} files, {total_pages} pages.")
    print(f"Appended {extracted_lines} lines to {output_file}.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract Burmese text from PDFs")
    parser.add_argument("--pdf_dir", type=str, default="data/pdfs", help="Directory containing PDF files")
    parser.add_argument("--output_file", type=str, default="data/real_corpus.txt", help="Output corpus file")
    args = parser.parse_args()
    
    extract_text_from_pdfs(args.pdf_dir, args.output_file)
