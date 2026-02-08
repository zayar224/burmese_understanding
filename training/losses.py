import torch
import torch.nn as nn
import torch.nn.functional as F

class SemanticContrastiveLoss(nn.Module):
    """
    Implements NT-Xent (Normalized Temperature-scaled Cross Entropy) Loss
    for semantic contrastive learning.
    
    Expects two views of the same meaning (e.g., original & paraphrase, or original & code-mixed).
    """
    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, z_i: torch.Tensor, z_j: torch.Tensor) -> torch.Tensor:
        """
        z_i, z_j: [batch_size, dim] - Normalized semantic vectors.
        """
        batch_size = z_i.shape[0]
        
        # Concatenate all features
        features = torch.cat([z_i, z_j], dim=0) # [2*N, dim]
        
        # Cosine similarity matrix
        similarity_matrix = torch.matmul(features, features.T) # [2*N, 2*N]
        
        # Scale by temperature
        logits = similarity_matrix / self.temperature
        
        # Mask out self-contrast cases
        mask = torch.eye(2 * batch_size, device=z_i.device).bool()
        logits.masked_fill_(mask, -9e15)
        
        # Positives: (i, j) and (j, i)
        # The positive for i (index k) is at index k + batch_size (if k < N) or k - batch_size (if k >= N)
        # We can construct the label vector efficiently.
        
        labels = torch.cat([
            torch.arange(batch_size, device=z_i.device) + batch_size,
            torch.arange(batch_size, device=z_i.device)
        ], dim=0)
        
        loss = F.cross_entropy(logits, labels)
        
        return loss

class MLMLoss(nn.Module):
    """
    Standard Masked Language Modeling Loss.
    """
    def __init__(self, ignore_index: int = -100):
        super().__init__()
        self.criterion = nn.CrossEntropyLoss(ignore_index=ignore_index)

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        # logits: [batch, seq_len, vocab_size]
        # labels: [batch, seq_len]
        return self.criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
