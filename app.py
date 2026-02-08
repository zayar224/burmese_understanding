import streamlit as st
import torch
from transformers import BartConfig
import os

from model.architecture import BurmeseSemanticModel
from data.tokenizer import BurmeseTokenizer

# Set Page Config
st.set_page_config(page_title="Burmese Semantic Model", page_icon="🇲🇲")

@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Load Tokenizer
    model_prefix = "data/burmese_spm"
    if not os.path.exists(f"{model_prefix}.model"):
        st.error("Tokenizer model not found. Please train tokenizer first.")
        return None, None, None

    tokenizer = BurmeseTokenizer(model_prefix=model_prefix)
    
    # Load Model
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
    
    checkpoint_path = "checkpoints/burmese_semantic_model.pt"
    if os.path.exists(checkpoint_path):
        state_dict = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state_dict)
        print("Model loaded from checkpoint.")
    else:
        st.warning("Checkpoint not found. Using untrained model.")
        
    model.eval()
    return tokenizer, model, device

st.title("🇲🇲 Burmese Semantic Understanding")
st.markdown("Enter two Burmese sentences to check if they have the same **meaning**, regardless of wording.")

tokenizer, model, device = load_model()

if tokenizer and model:
    col1, col2 = st.columns(2)
    
    with col1:
        text1 = st.text_area("Sentence A", "မင်္ဂလာပါ။")
    
    with col2:
        text2 = st.text_area("Sentence B", "မင်္ဂလာပါ ခင်ဗျာ။")
        
    if st.button("Calculate Similarity"):
        if not text1 or not text2:
            st.warning("Please enter both sentences.")
        else:
            with st.spinner("Computing..."):
                # Tokenize
                ids1 = torch.tensor([tokenizer.encode(text1)]).to(device)
                ids2 = torch.tensor([tokenizer.encode(text2)]).to(device)
                
                # Inference
                with torch.no_grad():
                    out1 = model(input_ids=ids1, return_semantic=True)
                    out2 = model(input_ids=ids2, return_semantic=True)
                    
                    z1 = out1["semantic_vector"]
                    z2 = out2["semantic_vector"]
                    
                    # Cosine Similarity
                    similarity = torch.nn.functional.cosine_similarity(z1, z2).item()
            
            # Display Result
            st.metric("Semantic Similarity", f"{similarity:.4f}")
            
            if similarity > 0.9:
                st.success("High Similarity! (Likely Paraphrases)")
            elif similarity > 0.5:
                st.info("Moderate Similarity.")
            else:
                st.error("Low Similarity. (Different Meanings)")
                
    st.divider()
    st.caption("Model architecture: Custom BLOOM-style Encoder-Decoder trained with Contrastive Loss.")
