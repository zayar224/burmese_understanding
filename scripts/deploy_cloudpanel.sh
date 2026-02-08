#!/bin/bash

# CloudPanel Deployment Script for Burmese NLP Project
# This script sets up the environment and prepares the automation.

echo "--- Burmese NLP CloudPanel Deployment ---"

# 1. Setup Directories
mkdir -p data/pdfs data/processed_pdfs checkpoints logs

# 2. Setup Virtual Environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3.9 -m venv venv
fi

source venv/bin/activate

# 3. Install Dependencies
echo "Installing requirements..."
pip install --upgrade pip
pip install -r requirements.txt

# 4. Initialize Surya OCR (downloads models)
echo "Initializing OCR models..."
python3 -c "from surya.ocr import run_ocr; print('Surya OCR Initialized')"

# 5. Setup Automation Cron Job
# Example: Run every 6 hours
# (This part needs to be added to CloudPanel -> Cron Jobs manually or via CLI if available)
PROJECT_PATH=$(pwd)
CRON_JOB="0 */6 * * * cd $PROJECT_PATH && ./venv/bin/python3 automation/pipeline.py >> logs/pipeline.log 2>&1"

echo ""
echo "Deployment Complete!"
echo "To automate training, add the following Cron Job in CloudPanel:"
echo "$CRON_JOB"
echo ""
echo "Place Burmese PDFs in data/pdfs/ to start extraction."
