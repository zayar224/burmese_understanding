import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from transformers import BartConfig

from model.architecture import BurmeseSemanticModel
from data.tokenizer import BurmeseTokenizer
from data.dataset import BurmeseMLMDataset, SemanticContrastiveDataset
from data.augment import augment_data
from training.losses import SemanticContrastiveLoss, MLMLoss
import os

def train():
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Initialize Tokenizer (Assume trained)
    tokenizer = BurmeseTokenizer(model_prefix="data/burmese_spm")
    if not os.path.exists("data/burmese_spm.model"):
        print("Tokenizer model not found. Please run data/tokenizer.py first.")
        # Create dummy for demonstration if needed, but ideally we expect it exists
        return

    # 2. Model Initialization
    config = BartConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=256, # Small for demo
        encoder_layers=4,
        decoder_layers=4,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        pad_token_id=0,
        bos_token_id=2,
        eos_token_id=3
    )
    model = BurmeseSemanticModel(config, semantic_dim=128).to(device)
    
    # 3. Data Preparation (Dummy Data)
    raw_texts = [
        "မင်္ဂလာပါ။", 
        "နေကောင်းလား။", 
        "ဒီနေ့ ရာသီဥတု ကောင်းပါတယ်။",
        "ကျွန်တော်က AI ပါ။",
        "ဗိုက်ဆာပြီ။",
        "ထမင်းစားမယ်။"
    ] * 10 # Repeat for batching
    
    # MLM Dataset
    mlm_dataset = BurmeseMLMDataset(raw_texts, tokenizer)
    mlm_loader = DataLoader(mlm_dataset, batch_size=4, shuffle=True)
    
    # Contrastive Dataset (Augmented Pairs)
    augmented_pairs = augment_data(raw_texts)
    # Add some dummy English-Burmese pairs for Weak Supervision
    augmented_pairs.append(("မင်္ဂလာပါ။", "Hello."))
    augmented_pairs.append(("နေကောင်းလား။", "How are you?"))
    
    contrastive_dataset = SemanticContrastiveDataset(augmented_pairs, tokenizer)
    contrastive_loader = DataLoader(contrastive_dataset, batch_size=4, shuffle=True)
    
    # 4. Optimizer & Loss
    optimizer = optim.AdamW(model.parameters(), lr=1e-4)
    mlm_criterion = MLMLoss()
    contrastive_criterion = SemanticContrastiveLoss()
    
    # 5. Training Loop
    num_epochs = 2
    
    print("Starting training...")
    for epoch in range(num_epochs):
        model.train()
        total_mlm_loss = 0
        total_cont_loss = 0
        
        # We assume datasets are roughly same size or we iterate based on the larger one
        # For simplicity, we zip or iterate separately. Let's iterate separately for clarity.
        
        # Step A: MLM Training (Learn Structure)
        for batch in mlm_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs["loss"]
            
            loss.backward()
            optimizer.step()
            total_mlm_loss += loss.item()
            
        # Step B: Contrastive Training (Learn Meaning)
        for batch in contrastive_loader:
            input_ids_1 = batch["input_ids_1"].to(device)
            input_ids_2 = batch["input_ids_2"].to(device)
            
            optimizer.zero_grad()
            
            # Forward pass for both views to get semantic vectors
            out1 = model(input_ids=input_ids_1, return_semantic=True)
            out2 = model(input_ids=input_ids_2, return_semantic=True)
            
            z1 = out1["semantic_vector"]
            z2 = out2["semantic_vector"]
            
            loss = contrastive_criterion(z1, z2)
            
            loss.backward()
            optimizer.step()
            total_cont_loss += loss.item()
            
        print(f"Epoch {epoch+1}/{num_epochs} | MLM Loss: {total_mlm_loss:.4f} | Contrastive Loss: {total_cont_loss:.4f}")
        
    print("Training complete.")
    
    # Save Model
    if not os.path.exists("checkpoints"):
        os.makedirs("checkpoints")
    torch.save(model.state_dict(), "checkpoints/burmese_semantic_model.pt")
    print("Model saved to checkpoints/burmese_semantic_model.pt")

if __name__ == "__main__":
    train()
