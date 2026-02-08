import os
from datasets import load_dataset
from tqdm import tqdm

def download_oscar_data(output_file="data/real_corpus.txt", num_examples=20000):
    """
    Downloads Burmese text from the OSCAR dataset (via Hugging Face)
    and saves it to a text file.
    """
    print(f"Downloading {num_examples} examples from OSCAR (Burmese)...")
    
    # Use streaming=True to avoid downloading the entire terabyte-scale dataset
    try:
        # Try xlsum (Burmese split) - it's open and high quality
        dataset = load_dataset("csebuetnlp/xlsum", "burmese", split="train", streaming=True)
        print("Using csebuetnlp/xlsum (Burmese)")
    except Exception as e:
        print(f"Error loading xlsum: {e}")
        return

    if not os.path.exists("data"):
        os.makedirs("data")

    with open(output_file, "w", encoding="utf-8") as f:
        count = 0
        for example in tqdm(dataset, total=num_examples):
            text = example.get("text", "")
            if text:
                # Basic cleanup: remove empty lines, strip whitespace
                text = text.strip()
                if text:
                    f.write(text + "\n")
                    count += 1
            
            if count >= num_examples:
                break
    
    print(f"Successfully saved {count} lines to {output_file}")

if __name__ == "__main__":
    download_oscar_data()
