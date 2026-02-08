#!/bin/bash
set -e  # Exit immediately if a command exits with a non-zero status.

# Get the directory of this script
DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$DIR"

# 1. Activate Virtual Environment
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
else
    echo "Error: 'venv' directory not found. Please run installation setup first."
    exit 1
fi

# 2. Set PYTHONPATH
# This ensures python can find the 'model', 'data', etc. modules from the root dir.
export PYTHONPATH=$PYTHONPATH:.

# 3. Execution Pipeline
echo "Step 1: Training Tokenizer..."
python3 data/tokenizer.py

echo "Step 2: Training Model..."
python3 train.py

echo "Step 3: Evaluating Model..."
python3 eval/evaluate.py

echo "Project run completed successfully."
