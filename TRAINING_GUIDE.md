# How to Train with Your Own Data

## Step 1: Prepare Your Dataset

Create a CSV file called `my_dataset.csv` with two columns:
- `text`: The original article/content to be summarized
- `summary`: The target summary you want the model to generate

### Example CSV Format:

```csv
text,summary
"Your long article goes here...","Short summary here..."
"Another article...","Another summary..."
```

### Important Tips:
1. **At least 10 examples** for basic fine-tuning (though more is better - 100+ for good results)
2. **Text quality**: Make sure your summaries are good quality - the model learns from them!
3. **Consistent style**: Try to keep your summary style consistent
4. **Appropriate length**: Keep summaries within reasonable limits (30-150 words typically work well)

## Step 2: Replace or Update Your Dataset

### Option A: Replace the existing file
```bash
# Simply replace my_dataset.csv with your own data
# Make sure it's named "my_dataset.csv"
```

### Option B: Use a different file name
If you want to use a different file name (e.g., `my_custom_data.csv`), edit the script:

```python
# In fine_tune_bart.py, change line 26:
fine_tuner = BARTFineTuner(csv_path="my_custom_data.csv")
```

## Step 3: Adjust Training Parameters (Optional)

If you have a lot of data or want to train for longer:

```python
# In fine_tune_bart.py, line ~225, modify:
trainer = fine_tuner.train(
    train_dataset, 
    val_dataset, 
    num_epochs=5,  # Increase for more training (3-5 is typical)
    batch_size=4   # Reduce to 2 if memory issues, increase to 8+ if you have more RAM
)
```

### Recommended Settings by Dataset Size:

| Dataset Size | Epochs | Batch Size | Notes |
|-------------|--------|------------|-------|
| 10-50 examples | 3-5 | 2-4 | Small dataset, quick training |
| 50-200 examples | 3-5 | 4-8 | Medium dataset |
| 200+ examples | 5-10 | 4-8 | Large dataset, more training needed |

## Step 4: Run the Training

```bash
python fine_tune_bart.py
```

This will:
1. Load your CSV file
2. Train the model for the specified epochs
3. Save the model to `./my_finetuned_model`
4. Test the model with a sample

## Step 5: Check the Results

After training completes, test your model:

```bash
python test_model.py
```

## Step 6: Use Your Fine-Tuned Model

The web app will automatically use your fine-tuned model if it exists in `./my_finetuned_model`:

```bash
streamlit run app.py
```

## Tips for Better Results

### Data Quality Tips:
1. ✅ **Diverse examples**: Include a variety of text types and topics
2. ✅ **Good summaries**: Your summaries should be high-quality examples
3. ✅ **Consistent style**: Keep summary style consistent across examples
4. ✅ **Balanced length**: Mix of short and longer texts

### Training Tips:
1. **More data = better**: Try to get at least 50-100 examples
2. **Iterate**: Train, test, add more data, train again
3. **Watch for overfitting**: If validation loss starts increasing, stop training

### Common Issues and Solutions:

| Issue | Solution |
|-------|----------|
| Memory error | Reduce batch_size to 2 |
| Poor summaries | Add more training data or increase epochs |
| Training too slow | Reduce dataset size or use GPU |
| Model doesn't improve | Check data quality or add more examples |

## Example: Creating a Dataset for News Articles

```python
import pandas as pd

# Example data
data = {
    'text': [
        "Your full news article text here...",
        "Another news article...",
        # Add more articles
    ],
    'summary': [
        "Short summary of the article...",
        "Another summary...",
        # Add corresponding summaries
    ]
}

# Save to CSV
df = pd.DataFrame(data)
df.to_csv('my_dataset.csv', index=False)
```

## Advanced: Using Multiple Datasets

If you have data from multiple sources:

```python
import pandas as pd

# Load multiple files
df1 = pd.read_csv('news_data.csv')
df2 = pd.read_csv('research_papers.csv')
df3 = pd.read_csv('blog_posts.csv')

# Combine
combined_df = pd.concat([df1, df2, df3], ignore_index=True)

# Save
combined_df.to_csv('my_dataset.csv', index=False)
```

Good luck with your training! 🚀
