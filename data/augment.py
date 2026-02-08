import random
from typing import List, Tuple

# Simple mocked dictionary for Code-Switching (Burmese -> English)
# in a real scenario, this would be a large loaded dictionary or a translation model
EN_BU_DICT = {
    "ကောင်း": "good",
    "စား": "eat",
    "သွား": "go",
    "လာ": "come",
    "AI": "artificial intelligence",
    "အလုပ်": "job",
    "ကား": "car",
    "ဖုန်း": "phone",
    "မိတ်ဆွေ": "friend",
    "ကျေးဇူး": "thanks"
}

# Particles that can be swapped or dropped for weak paraphrasing (Rule-based)
PARTICLE_SWAPS = {
    "ပါ": ["bja", "khin-bja", ""], # Politeness
    "တယ်": ["de", ""],            # Verb ending
    "ပြီ": ["pbi"],               # Past tense marker
}

def generate_code_mix(text: str, mix_prob: float = 0.3) -> str:
    """
    Randomly replaces Burmese words with English equivalents to simulate code-mixing.
    This helps the model anchor meaning across languages.
    """
    words = text.split()
    mixed_words = []
    
    for word in words:
        # Naive matching, real world would need better segmentation/normalization
        clean_word = word.replace("။", "").replace("၊", "")
        
        if clean_word in EN_BU_DICT and random.random() < mix_prob:
            mixed_words.append(EN_BU_DICT[clean_word])
        else:
            mixed_words.append(word)
            
    return " ".join(mixed_words)

def generate_paraphrase(text: str) -> str:
    """
    Generates a rule-based paraphrase.
    Strategies:
    1. Drop/Change politeness markers (very common in Burmese).
    2. Drop subjects (pro-drop language).
    """
    # 1. Subject Dropping (Naive heuristic: if sentence starts with 'ကျွန်တော်', 'ကျွန်မ', drop it)
    if text.startswith("ကျွန်တော် "):
        text = text.replace("ကျွန်တော် ", "", 1)
    elif text.startswith("ကျွန်မ "):
        text = text.replace("ကျွန်မ ", "", 1)
        
    # 2. Politeness Marker Swapping
    # This is a simplification. Real Burmese morphology is complex.
    for particle, replacements in PARTICLE_SWAPS.items():
        if particle in text and random.random() < 0.5:
            replacement = random.choice(replacements)
            text = text.replace(particle, replacement)
            
    return text

def augment_data(texts: List[str]) -> List[Tuple[str, str]]:
    """
    Generates pairs of (original, augmented) for Contrastive Learning.
    Augmentation can be code-mixing OR paraphrasing.
    """
    pairs = []
    for text in texts:
        # Strategy 1: Code Mix
        if random.random() < 0.5:
            aug = generate_code_mix(text)
            pairs.append((text, aug))
        
        # Strategy 2: Paraphrase
        else:
            aug = generate_paraphrase(text)
            if aug != text:
                pairs.append((text, aug))
                
    return pairs

if __name__ == "__main__":
    samples = [
        "ကျွန်တော် ကောင်း ကား စား တယ်",
        "မင်္ဂလာပါ ခင်ဗျာ",
        "ဒီနေ့ ရာသီဥတု ကောင်း တယ်"
    ]
    
    print("Original | Augmented")
    print("-" * 40)
    for p in augment_data(samples):
        print(f"{p[0]} | {p[1]}")
