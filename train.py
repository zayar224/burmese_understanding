import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from transformers import BartConfig
import argparse
import os
from tqdm import tqdm

from model.architecture import BurmeseSemanticModel
from data.tokenizer import BurmeseTokenizer
from data.dataset import BurmeseMLMDataset, SemanticContrastiveDataset
from data.augment import augment_data
from training.losses import SemanticContrastiveLoss, MLMLoss

def parse_args():
    parser = argparse.ArgumentParser(description="Train Burmese Semantic Model")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--data_path", type=str, default="data/real_corpus.txt", help="Path to training data")
    parser.add_argument("--checkpoint_dir", type=str, default="checkpoints", help="Directory to save checkpoints")
    parser.add_argument("--model_prefix", type=str, default="data/burmese_spm", help="Tokenizer model prefix")
    return parser.parse_args()

def load_data(data_path):
    if os.path.exists(data_path) and os.path.getsize(data_path) > 0:
        print(f"Loading real data from {data_path}...")
        with open(data_path, "r", encoding="utf-8") as f:
            lines = [line.strip() for line in f if line.strip()]
        return lines
    else:
        print("Real data not found or empty. Using dummy data for demonstration.")
        return [
            "မင်္ဂလာပါ။", 
            "နေကောင်းလား။", 
            "ဒီနေ့ ရာသီဥတု ကောင်းပါတယ်။",
            "ကျွန်တော်က AI ပါ။",
            "ဗိုက်ဆာပြီ။",
            "ထမင်းစားမယ်။",
            "မြန်မာစာ သည် လှပသည်။",
            "နည်းပညာ ခေတ်မီလာပြီ။"
        ] * 20

def train(args):
    # 1. Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    if not os.path.exists(args.checkpoint_dir):
        os.makedirs(args.checkpoint_dir)

    # Initialize Tokenizer
    tokenizer = BurmeseTokenizer(model_prefix=args.model_prefix)
    if not os.path.exists(f"{args.model_prefix}.model"):
        print(f"Tokenizer model not found at {args.model_prefix}.model to train. Please run data/tokenizer.py first.")
        return

    # 2. Model Initialization
    config = BartConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=256, 
        encoder_layers=4,
        decoder_layers=4,
        encoder_attention_heads=4,
        decoder_attention_heads=4,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id
    )
    model = BurmeseSemanticModel(config, semantic_dim=128).to(device)
    
    # 3. Data Preparation
    raw_texts = load_data(args.data_path)
    print(f"Total training sentences: {len(raw_texts)}")
    
    # Split Train/Val (90/10)
    train_size = int(0.9 * len(raw_texts))
    val_size = len(raw_texts) - train_size
    train_texts, val_texts = raw_texts[:train_size], raw_texts[train_size:]
    
    # MLM Dataset
    train_mlm_dataset = BurmeseMLMDataset(train_texts, tokenizer)
    train_mlm_loader = DataLoader(train_mlm_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=None) # Default collate usually works if dataset returns tensors

    # Contrastive Dataset (Augmented Pairs)
    # Note: Augmenting might be slow for large data. For demo, we stick to on-the-fly or pre-computed.
    # Here we augment a subset to keep it fast for now.
    print("Generating contrastive pairs...")
    train_pairs = augment_data(train_texts[:2000] if len(train_texts) > 2000 else train_texts) 
    contrastive_dataset = SemanticContrastiveDataset(train_pairs, tokenizer)
    contrastive_loader = DataLoader(contrastive_dataset, batch_size=args.batch_size, shuffle=True)
    
    # 4. Optimizer & Loss
    optimizer = optim.AdamW(model.parameters(), lr=args.lr)
    mlm_criterion = MLMLoss()
    contrastive_criterion = SemanticContrastiveLoss()
    
    # 5. Training Loop
    print("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        total_mlm_loss = 0
        total_cont_loss = 0
        
        # Step A: MLM Training
        mlm_pbar = tqdm(train_mlm_loader, desc=f"Epoch {epoch+1} [MLM]")
        for batch in mlm_pbar:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            
            optimizer.zero_grad()
            outputs = model(input_ids=input_ids, labels=labels)
            loss = outputs["loss"]
            
            loss.backward()
            optimizer.step()
            total_mlm_loss += loss.item()
            mlm_pbar.set_postfix(loss=loss.item())

        # Step B: Contrastive Training
        if len(contrastive_loader) > 0:
            cont_pbar = tqdm(contrastive_loader, desc=f"Epoch {epoch+1} [Cont]")
            for batch in cont_pbar:
                input_ids_1 = batch["input_ids_1"].to(device)
                input_ids_2 = batch["input_ids_2"].to(device)
                
                optimizer.zero_grad()
                
                out1 = model(input_ids=input_ids_1, return_semantic=True)
                out2 = model(input_ids=input_ids_2, return_semantic=True)
                
                loss = contrastive_criterion(out1["semantic_vector"], out2["semantic_vector"])
                
                loss.backward()
                optimizer.step()
                total_cont_loss += loss.item()
                cont_pbar.set_postfix(loss=loss.item())
            
        avg_mlm = total_mlm_loss / len(train_mlm_loader)
        avg_cont = total_cont_loss / len(contrastive_loader) if len(contrastive_loader) > 0 else 0.0
        
        print(f"Epoch {epoch+1}/{args.epochs} | Avg MLM Loss: {avg_mlm:.4f} | Avg Cont Loss: {avg_cont:.4f}")
        
        # Save Checkpoint
        checkpoint_path = os.path.join(args.checkpoint_dir, f"model_epoch_{epoch+1}.pt")
        torch.save(model.state_dict(), checkpoint_path)
        # Also save as latest
        torch.save(model.state_dict(), os.path.join(args.checkpoint_dir, "burmese_semantic_model.pt"))
        
    print("Training complete.")

if __name__ == "__main__":
    args = parse_args()
    train(args)
