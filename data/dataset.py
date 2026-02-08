import torch
from torch.utils.data import Dataset
from typing import List, Tuple, Dict
import random

class BurmeseMLMDataset(Dataset):
    """
    Dataset for Masked Language Modeling (MLM).
    """
    def __init__(self, texts: List[str], tokenizer, max_length: int = 128, mask_prob: float = 0.15):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.mask_prob = mask_prob

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = self.texts[idx]
        input_ids = self.tokenizer.encode(text)
        
        # Truncate
        input_ids = input_ids[:self.max_length] 
        
        # Pad
        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            input_ids = input_ids + [self.tokenizer.pad_token_id] * pad_len
            
        # Create labels (-100 for unmasked)
        labels = input_ids[:]
        
        # Masking logic (simple random masking)
        masked_ids = []
        for i, token_id in enumerate(input_ids):
            if token_id == self.tokenizer.pad_token_id:
                masked_ids.append(token_id)
                labels[i] = -100 # Ignore loss for pad
                continue
                
            prob = random.random()
            if prob < self.mask_prob:
                prob /= self.mask_prob
                # 80% replace with [MASK]
                if prob < 0.8:
                    masked_ids.append(self.tokenizer.mask_token_id)
                # 10% replace with random token
                elif prob < 0.9:
                    # Random token (naive approach: just pick a random int in vocab range)
                    # Ideally use tokenizer.vocab_size_actual but let's stick to safe range or 
                    # specific random ID.
                    masked_ids.append(random.randint(0, self.tokenizer.vocab_size_actual - 1))
                # 10% keep original
                else:
                    masked_ids.append(token_id)
            else:
                masked_ids.append(token_id)
                labels[i] = -100 # Ignore loss for unmasked tokens

        return {
            "input_ids": torch.tensor(masked_ids, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long)
        }

class SemanticContrastiveDataset(Dataset):
    """
    Dataset for Semantic Contrastive Learning.
    Returns pairs of (anchor, positive) sentences.
    """
    def __init__(self, pairs: List[Tuple[str, str]], tokenizer, max_length: int = 128):
        self.pairs = pairs # List of (sentence1, sentence2) with same meaning
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        sent1, sent2 = self.pairs[idx]
        
        ids1 = self.tokenizer.encode(sent1)[:self.max_length]
        ids2 = self.tokenizer.encode(sent2)[:self.max_length]
        
        # Pad
        pad_len1 = self.max_length - len(ids1)
        if pad_len1 > 0:
            ids1 = ids1 + [self.tokenizer.pad_token_id] * pad_len1
            
        pad_len2 = self.max_length - len(ids2)
        if pad_len2 > 0:
            ids2 = ids2 + [self.tokenizer.pad_token_id] * pad_len2
        
        return {
            "input_ids_1": torch.tensor(ids1, dtype=torch.long),
            "input_ids_2": torch.tensor(ids2, dtype=torch.long)
        }
