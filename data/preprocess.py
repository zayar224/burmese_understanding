import unicodedata
import re

def normalize_burmese(text: str) -> str:
    """
    Normalizes Burmese text to standard Unicode (NFC/NFKC).
    Removes zero-width spaces and other invisible characters that might confuse the tokenizer.
    """
    # NFKC normalization is generally recommended for consistent representation
    text = unicodedata.normalize('NFKC', text)
    
    # Remove zero-width formatting characters if they are not needed for rendering logic in the model
    # ZWSP (U+200B), ZWNJ (U+200C), ZWJ (U+200D) - keep or remove depends on strategy.
    # For semantic modeling, removing them often helps reduce vocab redundancy.
    text = text.replace('\u200b', '') # Zero width space
    text = text.replace('\u200c', '') # Zero width non-joiner
    text = text.replace('\u200d', '') # Zero width joiner
    
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def clean_sentence(text: str) -> str:
    """
    Apply all cleaning steps.
    """
    text = normalize_burmese(text)
    return text

if __name__ == "__main__":
    # Test
    sample = "မင်္ဂလာပါ\u200bခင်ဗျာ" # with ZWSP
    cleaned = clean_sentence(sample)
    print(f"Original: {sample!r}")
    print(f"Cleaned:  {cleaned!r}")
