import torch
import torch.nn.functional as F
from model.architecture import BurmeseSemanticModel
from data.tokenizer import BurmeseTokenizer
from transformers import BartConfig
import os

def load_model(model_path="checkpoints/burmese_semantic_model.pt"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Re-init config (should match train.py)
    tokenizer = BurmeseTokenizer(model_prefix="data/burmese_spm")
    config = BartConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=256,
        encoder_layers=4,
        decoder_layers=4,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3
    )
    model = BurmeseSemanticModel(config, semantic_dim=128).to(device)
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
        print("Loaded model checkpoint.")
    else:
        print("Checkpoint not found, using initialized weights (random).")
    
    model.eval()
    return model, tokenizer, device

def get_embedding(model, tokenizer, device, text):
    ids = tokenizer.encode(text)
    input_ids = torch.tensor([ids], dtype=torch.long).to(device)
    with torch.no_grad():
        out = model(input_ids, return_semantic=True)
    return out["semantic_vector"] # [1, dim]

def evaluate_similarity():
    model, tokenizer, device = load_model()
    
    test_cases = [
        # (Text A, Text B, Expected Semantic Relationship)
        ("မင်္ဂလာပါ", "မင်္ဂလာပါ ခင်ဗျာ", "High Similarity (Paraphrase)"),
        ("ကျေးဇူးတင်ပါတယ်", "ကျေးဇူးပါ", "High Similarity (Paraphrase)"),
        ("နေကောင်းလား", "နေကောင်းရဲ့လား", "High Similarity (Paraphrase)"),
        
        # Implied Meaning Test
        ("မပြောလည်း သိတယ်", "မပြောပြပေမယ့် နားလည်ပါတယ်", "High Similarity (Implied Meaning)"),
        
        # Distinct Meanings
        ("သွားတော့မယ်", "လာခဲ့မယ်", "Low Similarity (Opposite/Different)"),
        ("သူ ဗိုက်ဆာနေတယ်", "သူ ရေဆာနေတယ်", "Moderate/Low Similarity (Different State)"),
        
        # Cross-Lingual (Weak Supervision Check)
        ("မင်္ဂလာပါ", "Hello", "Should be aligned if trained"),
    ]
    
    print(f"{'Text A':<30} | {'Text B':<30} | {'Cosine Sim':<10} | {'Expected'}")
    print("-" * 100)
    
    results = []
    
    for text_a, text_b, expected in test_cases:
        emb_a = get_embedding(model, tokenizer, device, text_a)
        emb_b = get_embedding(model, tokenizer, device, text_b)
        
        similarity = F.cosine_similarity(emb_a, emb_b).item()
        results.append(similarity)
        
        print(f"{text_a:<30} | {text_b:<30} | {similarity:.4f}     | {expected}")

    return results

if __name__ == "__main__":
    evaluate_similarity()
