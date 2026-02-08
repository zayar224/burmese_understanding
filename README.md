# Burmese Semantic NLP Model 🇲🇲

An experimental NLP model that understands **Burmese semantics directly**, mapping language input into a shared "meaning space" rather than translating to English as an intermediate step.

> **Core Philosophy**: "Languages are different surfaces over the same space of meaning."

## 🚀 Key Features

- **Semantic-First Architecture**: Uses a contrastive learning objective to align paraphrases and code-mixed sentences in a shared embedding space.
- **Direct Reasoning**: Designed to perform logical tasks on semantic vectors, not just token prediction.
- **Code-Mixing Support**: Handles natural Burmese-English mixed sentences ("Code-Switching") by anchoring them to pure Burmese meanings.
- **Custom Tokenizer**: Trained specifically on Burmese text using SentencePiece (Unigram/BPE) to handle complex script segmentation.

## 🏗️ Architecture

The model follows a modified Transformer Encoder-Decoder structure:

1.  **Input**: Burmese / Code-Mixed Text.
2.  **Encoder**: Maps tokens to a high-dimensional vector sequence.
3.  **Semantic Head**: Projects the sentence representation into a normalized **"Meaning Space"**.
    -   *Training Objective*: Contrastive Loss (SimCLR/InfoNCE) ensures that "မင်္ဂလာပါ" and "မင်္ဂလာပါ ခင်ဗျာ" are close, while "သွားတော့မယ်" is far.
4.  **Reasoning Module** (Optional): A transformer block that operates purely on semantic vectors to deduce new information.
5.  **Decoder**: Generates Burmese text from the (reasoned) semantic vector.

## 📂 Project Structure

```
burmese_understanding/
├── data/
│   ├── tokenizer.py       # SentencePiece tokenizer training script
│   ├── preprocess.py      # Unicode normalization & cleaning
│   ├── dataset.py         # PyTorch Dataset definitions (MLM, Contrastive)
│   └── augment.py         # Synthetic data generation (Paraphrasing, Code-mixing)
├── model/
│   └── architecture.py    # PyTorch model definition
├── training/
│   ├── losses.py          # Custom Loss functions
│   └── trainer.py         # Training loop logic
├── eval/
│   └── evaluate.py        # Semantic similarity evaluation script
├── train.py               # Main training entry point
├── run.sh                 # Helper script to run the full pipeline
└── requirements.txt       # Python dependencies
```

## 🛠️ Getting Started

### Prerequisites

- Python 3.8+
- Virtual Environment (recommended)

### Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/yourusername/burmese-semantic-nlp.git
    cd burmese-semantic-nlp
    ```

2.  **Run the setup script**:
    The included `run.sh` script handles virtual environment creation, dependency installation, and running the full pipeline (Tokenizer -> Train -> Eval) for verification.
    
    ```bash
    chmod +x run.sh
    ./run.sh
    ```

### Manual Usage

If you prefer to run steps manually:

1.  **Install Dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

2.  **Train Tokenizer**:
    ```bash
    python3 data/tokenizer.py
    ```

3.  **Train Model**:
    ```bash
    python3 train.py
    ```

4.  **Evaluate**:
    ```bash
    export PYTHONPATH=$PYTHONPATH:.
    python3 eval/evaluate.py
    ```

## 📊 Evaluation Results

The evaluation script calculates Cosine Similarity between sentence pairs. Typical results from a trained model:

| Text A | Text B | Similarity | Interpretation |
| :--- | :--- | :--- | :--- |
| မင်္ဂလာပါ | မင်္ဂလာပါ ခင်ဗျာ | **High** | Paraphrase |
| မပြောလည်း သိတယ် | မပြောပြပေမယ့် နားလည်ပါတယ် | **High** | Implied Meaning |
| သွားတော့မယ် | လာခဲ့မယ် | **Low** | Opposite Meaning |

## 📜 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
