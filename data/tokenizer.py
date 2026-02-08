import sentencepiece as spm
import os
from typing import List, Optional

class BurmeseTokenizer:
    def __init__(self, model_prefix: str = "burmese_spm", vocab_size: int = 32000):
        self.model_prefix = model_prefix
        self.vocab_size = vocab_size
        self.sp = None
        if os.path.exists(f"{model_prefix}.model"):
            self.load()

    def train(self, input_files: List[str], user_defined_symbols: Optional[List[str]] = None):
        """
        Trains the SentencePiece model on the provided input files.
        """
        # Combine input files into a comma-separated string
        input_file_str = ",".join(input_files)
        
        # specific options for Burmese
        # we treat the input as one sentence per line ideally used in 'sentence' or 'unigram' mode
        # normalization_rule_name='nmt_nfkc_cf' is generally good for unicode text
        
        train_command = (
            f"--input={input_file_str} "
            f"--model_prefix={self.model_prefix} "
            f"--vocab_size={self.vocab_size} "
            f"--character_coverage=0.9995 "  # High coverage for Burmese script
            f"--model_type=unigram "
            f"--normalization_rule_name=nmt_nfkc_cf "
            f"--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3 "
            f"--pad_piece=[PAD] --unk_piece=[UNK] --bos_piece=[BOS] --eos_piece=[EOS] "
        )

        if user_defined_symbols:
            train_command += f"--user_defined_symbols={','.join(user_defined_symbols)} "

        # Add special control tokens for potential semantic/intent tasks if needed later
        # e.g., [INTENT], [REASON], etc. 
        
        print(f"Training tokenizer with command: {train_command}")
        spm.SentencePieceTrainer.train(train_command)
        print("Tokenizer training complete.")
        
        self.load()

    def load(self):
        """Loads the trained model."""
        self.sp = spm.SentencePieceProcessor()
        if not self.sp.load(f"{self.model_prefix}.model"):
             raise FileNotFoundError(f"Could not load model file: {self.model_prefix}.model")

    @property
    def mask_token_id(self):
        return self.sp.piece_to_id("[MASK]")

    @property
    def pad_token_id(self):
        return self.sp.pad_id()

    @property
    def bos_token_id(self):
        return self.sp.bos_id()

    @property
    def eos_token_id(self):
        return self.sp.eos_id()

    @property
    def unk_token_id(self):
        return self.sp.unk_id()

    @property
    def vocab_size_actual(self):
        return self.sp.get_piece_size()

    def encode(self, text: str) -> List[int]:
        if not self.sp:
            self.load()
        return self.sp.encode_as_ids(text)

    def decode(self, ids: List[int]) -> str:
        if not self.sp:
            self.load()
        return self.sp.decode_ids(ids)

if __name__ == "__main__":
    # Example usage
    # Create a dummy data file for demonstration if it doesn't exist
    dummy_data = "data/dummy_corpus.txt"
    if not os.path.exists("data"):
        os.makedirs("data")
        
    # Always recreate dummy data for valid testing
    print("Creating/Updating dummy corpus for testing...")
    with open(dummy_data, "w", encoding="utf-8") as f:
        base_sentences = [
            "မင်္ဂလာပါ။",
            "နေကောင်းလား။",
            "ကျွန်တော်က AI ပါ။",
            "ဒီနေ့ ရာသီဥတု ကောင်းပါတယ်။",
            "Burmese language understanding model.",
            "မြန်မာစာ သည် လှပသည်။",
            "ကွန်ပျူတာ အသုံးပြုပုံ။",
            "နည်းပညာ ခေတ်မီလာပြီ။",
            "ဉာဏ်ရည်တု နည်းပညာ။",
            "ဒေတာ အချက်အလက်များ။",
            "သဘာဝတရား ကြီးမြတ်မှု။",
            "စာဖတ်ခြင်း အကျိုးကျေးဇူး။",
            "ကျန်းမာရေး ဂရုစိုက်ပါ။"
        ]
        # Generate enough data for SentencePiece
        for _ in range(500):
            for s in base_sentences:
                f.write(s + "\n")

    # Use a smaller vocab size suitable for this dummy dataset
    tokenizer = BurmeseTokenizer(model_prefix="data/burmese_spm", vocab_size=100) 

    tokenizer.train([dummy_data], user_defined_symbols=["[MASK]", "[SEP]", "[CLS]"])
    
    # Test
    text = "မင်္ဂလာပါ AI"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    
    print(f"Original: {text}")
    print(f"Encoded: {ids}")
    print(f"Decoded: {decoded}")
