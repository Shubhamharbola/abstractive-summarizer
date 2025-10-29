# BART Fine-Tuning for Abstract Text Summarization

This project implements fine-tuning of the `facebook/bart-large-cnn` model on custom datasets for abstractive text summarization.

## Files

- `fine_tune_bart.py` - Complete fine-tuning script
- `my_dataset.csv` - Sample dataset with text and summary columns
- `app.py` - Streamlit web application for text summarization
- `model_loader.py` - Model loading utilities
- `summerizer.py` - Text summarization functions

## Quick Start

### 1. Prepare Your Dataset

Create a CSV file (`my_dataset.csv`) with two columns:
- `text`: The original article/content to be summarized
- `summary`: The target summary

Example:
```csv
text,summary
"Your long article text here...","Short summary here..."
```

### 2. Run Fine-Tuning

```bash
python fine_tune_bart.py
```

The script will:
- Load your dataset from `my_dataset.csv`
- Fine-tune the BART model for 3 epochs
- Save the model to `./my_finetuned_model/`
- Test the model with a sample text

### 3. Use the Fine-Tuned Model

Update `model_loader.py` to use your fine-tuned model:

```python
def load_model():
    model_name = "./my_finetuned_model"  # Use local model
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    return tokenizer, model
```

### 4. Run the Web App

```bash
streamlit run app.py
```

## Configuration Options

You can modify the fine-tuning parameters in `fine_tune_bart.py`:

- `num_epochs`: Number of training epochs (default: 3)
- `batch_size`: Training batch size (default: 4)
- `test_size`: Validation split ratio (default: 0.1)
- `max_length`: Maximum input text length (default: 1024)
- `summary_max_length`: Maximum summary length (default: 128)

## Requirements

All required packages are listed in `requirements.txt`:
- transformers
- datasets
- pandas
- torch
- streamlit
- scikit-learn

## Features

✅ **Complete Fine-Tuning Pipeline**
- Data loading from CSV
- Tokenization with proper length limits
- Model training with configurable parameters
- Model saving and loading

✅ **GPU Support**
- Automatic GPU detection
- CUDA support when available

✅ **Validation Split**
- Optional train/validation split
- Configurable validation ratio

✅ **Testing**
- Built-in test snippet
- Sample text summarization
- Model performance verification

✅ **Error Handling**
- Comprehensive error checking
- Informative logging
- Graceful failure handling

## Sample Output

After fine-tuning, you'll see output like:
```
FINE-TUNING COMPLETED SUCCESSFULLY!
==================================================
Model saved to: ./my_finetuned_model
Sample summary: AI is machine intelligence that mimics human cognitive functions...
==================================================
```

## Next Steps

1. **Customize Dataset**: Replace `my_dataset.csv` with your own data
2. **Adjust Parameters**: Modify training parameters based on your data size
3. **Integrate Model**: Update the web app to use your fine-tuned model
4. **Deploy**: Consider deploying the model for production use

## Troubleshooting

- **Out of Memory**: Reduce `batch_size` or `max_length`
- **Slow Training**: Enable GPU support or reduce dataset size
- **Poor Results**: Increase `num_epochs` or improve dataset quality
