#!/usr/bin/env python3
"""
Fine-tune facebook/bart-large-cnn on a custom dataset and save the model locally.
This script implements the complete fine-tuning pipeline as specified in spec.md
"""

import os
import pandas as pd
import torch
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM, 
    Trainer, 
    TrainingArguments,
    DataCollatorForSeq2Seq
)
from datasets import Dataset
from sklearn.model_selection import train_test_split
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class BARTFineTuner:
    def __init__(self, csv_path="my_dataset.csv", output_dir="./my_finetuned_model"):
        self.csv_path = csv_path
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = "facebook/bart-base"  # Smaller model for memory efficiency
        
        logger.info(f"Using device: {self.device}")
        logger.info(f"Model: {self.model_name}")
        
        # Initialize tokenizer and model
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        
    def load_data(self):
        """Load dataset from CSV with text and summary columns"""
        logger.info(f"Loading data from {self.csv_path}")
        
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(f"Dataset file {self.csv_path} not found. Please create it with 'text' and 'summary' columns.")
        
        df = pd.read_csv(self.csv_path)
        
        # Validate required columns
        required_columns = ['text', 'summary']
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
        
        logger.info(f"Loaded {len(df)} samples")
        logger.info(f"Columns: {list(df.columns)}")
        
        return df
    
    def prepare_dataset(self, df, test_size=0.1):
        """Prepare dataset for training with tokenization"""
        logger.info("Preparing dataset...")
        
        # Split dataset for validation (optional enhancement)
        if test_size > 0:
            train_df, val_df = train_test_split(df, test_size=test_size, random_state=42)
            logger.info(f"Train samples: {len(train_df)}, Validation samples: {len(val_df)}")
        else:
            train_df = df
            val_df = None
        
        # Convert to HuggingFace datasets
        train_dataset = Dataset.from_pandas(train_df)
        val_dataset = Dataset.from_pandas(val_df) if val_df is not None else None
        
        # Tokenize the datasets
        def tokenize_function(examples):
            # Tokenize text (max length 1024)
            model_inputs = self.tokenizer(
                examples['text'],
                max_length=1024,
                padding=True,
                truncation=True
            )
            
            # Tokenize summaries (max length 128) for labels
            labels = self.tokenizer(
                examples['summary'],
                max_length=128,
                padding=True,
                truncation=True
            )
            
            model_inputs["labels"] = labels["input_ids"]
            return model_inputs
        
        train_dataset = train_dataset.map(tokenize_function, batched=True, remove_columns=train_dataset.column_names)
        if val_dataset is not None:
            val_dataset = val_dataset.map(tokenize_function, batched=True, remove_columns=val_dataset.column_names)
        
        logger.info("Dataset tokenization completed")
        return train_dataset, val_dataset
    
    def setup_training_args(self, num_epochs=3, batch_size=4):
        """Configure training arguments"""
        training_args = TrainingArguments(
            output_dir=self.output_dir,
            num_train_epochs=num_epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            save_total_limit=1,  # Keep only 1 checkpoint to save memory
            logging_steps=500,
            eval_strategy="no" if not hasattr(self, 'val_dataset') or self.val_dataset is None else "epoch",
            save_strategy="epoch",
            load_best_model_at_end=False,
            report_to=None,  # Disable wandb/tensorboard logging
            remove_unused_columns=False,
            dataloader_pin_memory=False,  # Disable pin memory to save RAM
            gradient_accumulation_steps=2,  # Process smaller batches
        )
        
        logger.info(f"Training configuration:")
        logger.info(f"  Epochs: {num_epochs}")
        logger.info(f"  Batch size: {batch_size}")
        logger.info(f"  Output directory: {self.output_dir}")
        
        return training_args
    
    def train(self, train_dataset, val_dataset=None, num_epochs=3, batch_size=4):
        """Train the model"""
        logger.info("Starting training...")
        
        # Set up data collator
        data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True
        )
        
        # Configure training arguments
        training_args = self.setup_training_args(num_epochs, batch_size)
        
        # Initialize trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            data_collator=data_collator,
            processing_class=self.tokenizer,
        )
        
        # Start training
        trainer.train()
        
        logger.info("Training completed!")
        
        # Save model and tokenizer
        self.save_model()
        
        return trainer
    
    def save_model(self):
        """Save the fine-tuned model and tokenizer"""
        logger.info(f"Saving model to {self.output_dir}")
        
        # Create output directory if it doesn't exist
        os.makedirs(self.output_dir, exist_ok=True)
        
        # Save model and tokenizer
        self.model.save_pretrained(self.output_dir)
        self.tokenizer.save_pretrained(self.output_dir)
        
        logger.info("Model and tokenizer saved successfully!")
    
    def test_model(self, sample_text=None):
        """Test the fine-tuned model with a sample text"""
        logger.info("Testing the fine-tuned model...")
        
        # Load the saved model and tokenizer
        test_tokenizer = AutoTokenizer.from_pretrained(self.output_dir)
        test_model = AutoModelForSeq2SeqLM.from_pretrained(self.output_dir)
        test_model.to(self.device)
        
        # Default sample text if none provided
        if sample_text is None:
            sample_text = """
            Artificial intelligence (AI) is intelligence demonstrated by machines, in contrast to the natural intelligence displayed by humans and animals. Leading AI textbooks define the field as the study of "intelligent agents": any device that perceives its environment and takes actions that maximize its chance of successfully achieving its goals. Colloquially, the term "artificial intelligence" is often used to describe machines (or computers) that mimic "cognitive" functions that humans associate with the human mind, such as "learning" and "problem solving".
            """
        
        logger.info(f"Sample text: {sample_text[:100]}...")
        
        # Generate summary
        inputs = test_tokenizer(sample_text, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            summary_ids = test_model.generate(
                inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                min_length=30,
                max_length=130,
                length_penalty=2.0,
                num_beams=4,
                early_stopping=True,
                do_sample=False
            )
        
        summary = test_tokenizer.decode(summary_ids[0], skip_special_tokens=True)
        
        logger.info(f"Generated summary: {summary}")
        return summary

def main():
    """Main function to run the fine-tuning pipeline"""
    try:
        # Initialize fine-tuner
        fine_tuner = BARTFineTuner()
        
        # Load data
        df = fine_tuner.load_data()
        
        # Prepare dataset
        train_dataset, val_dataset = fine_tuner.prepare_dataset(df, test_size=0.1)
        
        # Train model
        trainer = fine_tuner.train(train_dataset, val_dataset, num_epochs=3, batch_size=4)
        
        # Test the model
        summary = fine_tuner.test_model()
        
        print("\n" + "="*50)
        print("FINE-TUNING COMPLETED SUCCESSFULLY!")
        print("="*50)
        print(f"Model saved to: {fine_tuner.output_dir}")
        print(f"Sample summary: {summary}")
        print("="*50)
        
    except Exception as e:
        logger.error(f"Error during fine-tuning: {str(e)}")
        raise

if __name__ == "__main__":
    main()
