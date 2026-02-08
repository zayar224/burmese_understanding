import torch
import torch.nn as nn
from transformers import BartConfig, BartModel, BartForConditionalGeneration
from typing import Optional, Tuple

class SemanticHead(nn.Module):
    """
    Projects the encoder's hidden states into a normalized 'Semantic Space'.
    Used for Contrastive Learning.
    """
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch_size, seq_len, hidden_dim] -> we pool to [batch_size, hidden_dim] first
        # For simplicity, we can take the first token (BART uses EOS/BOS at start/end usually)
        # Or average pool. valid_mask handling omitted for brevity in v1.
        pooled = torch.mean(x, dim=1) 
        projected = self.net(pooled)
        # Normalize to hypersphere for cosine similarity
        return nn.functional.normalize(projected, p=2, dim=1)

class IntentHead(nn.Module):
    """
    Classifies the intent based on the Semantic Vector.
    """
    def __init__(self, input_dim: int, num_intents: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, num_intents)
        )

    def forward(self, semantic_vector: torch.Tensor) -> torch.Tensor:
        return self.net(semantic_vector)

class ReasoningModule(nn.Module):
    """
    A lightweight Transformer block that operates purely in Semantic Space.
    Input: Semantic Vector (Start State)
    Output: Semantic Vector (End State / Answer)
    """
    def __init__(self, semantic_dim: int, num_layers: int = 2):
        super().__init__()
        # Simple implementation using TransformerEncoderLayer
        encoder_layer = nn.TransformerEncoderLayer(d_model=semantic_dim, nhead=4, dim_feedforward=semantic_dim*4, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
    def forward(self, semantic_vector: torch.Tensor) -> torch.Tensor:
        # Expects [batch, seq=1, dim]
        if semantic_vector.dim() == 2:
            semantic_vector = semantic_vector.unsqueeze(1)
            
        output = self.transformer(semantic_vector)
        return output.squeeze(1)

class BurmeseSemanticModel(nn.Module):
    """
    The main architecture.
    1. Encoder-Decoder backbone (BART-like) for generation (MLM/Paraphrasing).
    2. Semantic Head for Contrastive Learning.
    3. Intent Head (optional) for classification.
    """
    def __init__(
        self, 
        config: BartConfig, 
        semantic_dim: int = 128
    ):
        super().__init__()
        self.config = config
        
        # Base Transformer
        # We use BartForConditionalGeneration because we want the LM head for generation/MLM
        self.bart = BartForConditionalGeneration(config)
        
        # Semantic Projector
        self.semantic_head = SemanticHead(
            input_dim=config.d_model,
            hidden_dim=config.d_model,
            output_dim=semantic_dim
        )
        
        # Intent Classification (Optional)
        self.intent_head = IntentHead(semantic_dim, num_intents=10) # 10 dummy intents
        
        # Reasoning Module (Optional)
        self.reasoning_module = ReasoningModule(semantic_dim)
        
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        decoder_input_ids: Optional[torch.Tensor] = None,
        decoder_attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_semantic: bool = False,
        return_intent: bool = False,
        perform_reasoning: bool = False
    ):
        """
        Forward pass handling both Generation (LM Loss) and Semantic Representation.
        """
        # 1. Run Base Model
        # This returns CausalLMOutputWithCrossAttentions
        outputs = self.bart(
            input_ids=input_ids,
            attention_mask=attention_mask,
            decoder_input_ids=decoder_input_ids,
            decoder_attention_mask=decoder_attention_mask,
            labels=labels,
            output_hidden_states=True, # We need encoder hidden states
            return_dict=True
        )
        
        # 2. Extract Encoder Hidden States for Semantic Head
        # BART output has 'encoder_last_hidden_state'
        encoder_last_hidden_state = outputs.encoder_last_hidden_state
        
        semantic_vector = None
        intent_logits = None
        reasoned_vector = None
        
        if return_semantic or return_intent or perform_reasoning:
            # Get the semantic vector from the encoder output
            # We use the semantic head to project it
            
            # Simple pooling
            pooled_output = torch.mean(encoder_last_hidden_state, dim=1)
            semantic_vector = self.semantic_head.net(pooled_output) # Raw projection
            semantic_vector = nn.functional.normalize(semantic_vector, p=2, dim=1)
            
            if return_intent:
                intent_logits = self.intent_head(semantic_vector)
                
            if perform_reasoning:
                reasoned_vector = self.reasoning_module(semantic_vector)
            
        return {
            "loss": outputs.loss, # LM Loss (if labels provided)
            "logits": outputs.logits, # Token generation logits
            "semantic_vector": semantic_vector, # For Contrastive Loss
            "intent_logits": intent_logits,
            "reasoned_vector": reasoned_vector
        }

    def get_encoder(self):
        return self.bart.get_encoder()

    def generate(self, *args, **kwargs):
        """
        Expose the generate method for inference.
        """
        return self.bart.generate(*args, **kwargs)

if __name__ == "__main__":
    # Test Architecture
    conf = BartConfig(
        vocab_size=1000, # Dummy
        d_model=64,
        encoder_layers=2,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2
    )
    model = BurmeseSemanticModel(conf)
    
    # Dummy input
    input_ids = torch.randint(0, 1000, (2, 10))
    outputs = model(input_ids, return_semantic=True)
    
    print("Logits shape:", outputs["logits"].shape)
    print("Semantic Vector shape:", outputs["semantic_vector"].shape)
