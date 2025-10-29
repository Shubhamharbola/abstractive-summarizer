Goal:
Fine-tune facebook/bart-large-cnn on a custom dataset (CSV with text and summary columns) and save the model locally, ready to integrate with abstract-text-summarizer.

Instructions for Cursor

Environment Setup

Use Python 3.10+.

Install necessary packages:

pip install transformers datasets pandas torch


Data Loading

Load dataset from CSV (my_dataset.csv) with columns:

text: article/content

summary: target summary

Use pandas and datasets.Dataset.

Tokenization

Use AutoTokenizer from facebook/bart-large-cnn.

Tokenize:

text: max length 1024

summary: max length 128

Add labels field for Trainer.

Model

Load AutoModelForSeq2SeqLM from facebook/bart-large-cnn.

Training

Use transformers.Trainer and TrainingArguments.

Config:

output_dir="./my_finetuned_model"

num_train_epochs=3 (adjustable)

per_device_train_batch_size=4 (adjustable)

save_total_limit=2

logging_steps=500

evaluation_strategy="no" (optional validation can be added)

save_strategy="epoch"

Train on the full dataset.

Save Model

Save model and tokenizer to ./my_finetuned_model.

Test Script

Include a test snippet that:

Loads the saved model and tokenizer.

Takes a sample article string.

Generates a summary using model.generate.

Prints the output summary.

Optional Enhancements

Add GPU support (device = cuda if available).

Add dataset splitting for validation (train_test_split).

Allow configurable max lengths and batch size.

Include progress logging.

Deliverables

fine_tune_bart.py: complete script ready to run.

Model saved in ./my_finetuned_model.

Test snippet included in the same script.