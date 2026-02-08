import os
import subprocess
import shutil
import time

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PDF_DIR = os.path.join(BASE_DIR, "data", "pdfs")
PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed_pdfs")
CORPUS_FILE = os.path.join(BASE_DIR, "data", "real_corpus.txt")
VENV_PYTHON = os.path.join(BASE_DIR, "venv", "bin", "python3")
EXTRACT_SCRIPT = os.path.join(BASE_DIR, "data", "extract_pdf_surya.py")
TRAIN_SCRIPT = os.path.join(BASE_DIR, "train.py")

def run_pipeline():
    print("--- Starting Burmese NLP Automation Pipeline ---")
    
    # 1. Check for new PDFs
    new_pdfs = [f for f in os.listdir(PDF_DIR) if f.lower().endswith(".pdf")]
    
    if not new_pdfs:
        print("No new PDFs found in data/pdfs/. Skipping.")
        return

    print(f"Found {len(new_pdfs)} new PDF(s).")
    
    # 2. Run OCR Extraction
    # We run the extraction script for the entire folder
    print("Running Surya OCR Extraction...")
    try:
        # We pass the pdf_dir specifically to process what's currently in there
        cmd = [VENV_PYTHON, EXTRACT_SCRIPT, "--pdf_dir", PDF_DIR, "--output_file", CORPUS_FILE]
        subprocess.run(cmd, check=True)
        print("Extraction successful.")
    except subprocess.CalledProcessError as e:
        print(f"Error during OCR extraction: {e}")
        return

    # 3. Move processed PDFs to processed directory to avoid re-processing
    for pdf in new_pdfs:
        src = os.path.join(PDF_DIR, pdf)
        dst = os.path.join(PROCESSED_DIR, pdf)
        shutil.move(src, dst)
        print(f"Moved {pdf} to processed folder.")

    # 4. Trigger Retraining
    print("Triggering Model Retraining...")
    try:
        # Default training with fewer epochs for automation to keep it fast
        # You can adjust hyperparameters as needed
        train_cmd = [VENV_PYTHON, TRAIN_SCRIPT, "--epochs", "3", "--batch_size", "4", "--data_path", CORPUS_FILE]
        subprocess.run(train_cmd, check=True)
        print("Training successful. Model updated.")
    except subprocess.CalledProcessError as e:
        print(f"Error during training: {e}")

    print("--- Pipeline Execution Finished ---")

if __name__ == "__main__":
    run_pipeline()
