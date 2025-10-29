# model_loader.py
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

def load_model():
    # Use the fine-tuned model if it exists, otherwise fall back to the original
    import os
    if os.path.exists("./my_finetuned_model"):
        model_name = "./my_finetuned_model"
        print("Loading fine-tuned model...")
    else:
        model_name = "ShivanshT247/abstractive-summarizer-model"
        print("Loading pre-trained model...")
    
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model
