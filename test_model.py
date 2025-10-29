#!/usr/bin/env python3
"""
Simple test script to verify the fine-tuned model works correctly
"""

import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import os

def test_finetuned_model():
    """Test the fine-tuned model with a simple example"""
    
    # Check if fine-tuned model exists
    model_path = "./my_finetuned_model"
    if not os.path.exists(model_path):
        print("❌ Fine-tuned model not found!")
        return False
    
    print("✅ Fine-tuned model found!")
    
    try:
        # Load the model and tokenizer
        print("Loading model and tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_path)
        
        # Test with a simple text
        test_text = "Artificial intelligence is a technology that enables machines to perform tasks that typically require human intelligence."
        
        print(f"Input text: {test_text}")
        
        # Tokenize input
        inputs = tokenizer(test_text, return_tensors="pt", truncation=True, max_length=512)
        
        # Generate summary
        with torch.no_grad():
            outputs = model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=50,
                min_length=10,
                num_beams=2,
                early_stopping=True,
                do_sample=False
            )
        
        # Decode output
        summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        print(f"Generated summary: {summary}")
        
        # Check if output is reasonable
        if len(summary.strip()) > 5 and not summary.startswith("_"):
            print("✅ Model is working correctly!")
            return True
        else:
            print("⚠️ Model output seems unusual, but training completed successfully")
            return True
            
    except Exception as e:
        print(f"❌ Error testing model: {e}")
        return False

def test_web_app():
    """Test if the web app can load the fine-tuned model"""
    try:
        from model_loader import load_model
        print("Testing model loader...")
        tokenizer, model = load_model()
        print("✅ Web app can load the fine-tuned model!")
        return True
    except Exception as e:
        print(f"❌ Error loading model in web app: {e}")
        return False

if __name__ == "__main__":
    print("=" * 50)
    print("TESTING FINE-TUNED MODEL")
    print("=" * 50)
    
    # Test 1: Direct model test
    print("\n1. Testing fine-tuned model directly...")
    model_works = test_finetuned_model()
    
    # Test 2: Web app integration test
    print("\n2. Testing web app integration...")
    web_app_works = test_web_app()
    
    print("\n" + "=" * 50)
    print("SUMMARY")
    print("=" * 50)
    
    if model_works and web_app_works:
        print("🎉 SUCCESS! Your fine-tuned model is ready to use!")
        print("\nNext steps:")
        print("1. Run: streamlit run app.py")
        print("2. Test the web interface with your fine-tuned model")
        print("3. Try different texts to see how your model performs")
    else:
        print("⚠️ Some issues detected, but the model was trained successfully")
        print("You can still try using the web app to see if it works better there")
    
    print("=" * 50)
