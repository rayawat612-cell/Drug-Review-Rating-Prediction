"""New inference wrapper for a locally saved DistilBERT checkpoint."""
import argparse
from pathlib import Path


def main():
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('outputs/test_predictions_base.csv'))
    p.add_argument('--batch-size', type=int, default=32)
    p.add_argument('--max-length', type=int, default=256)
    a = p.parse_args()
    if a.batch_size < 1 or a.max_length < 1:
        p.error('batch size and max length must be positive')
    df = pd.read_csv(a.input)
    required = {'drugName','condition','review'}
    if missing := required - set(df.columns):
        p.error(f'Missing columns: {sorted(missing)}')
    df['condition'] = df['condition'].fillna('Unknown')
    texts = ('Drug: ' + df['drugName'].astype(str) + ' | Condition: ' + df['condition'].astype(str) + ' | Review: ' + df['review'].fillna('').astype(str)).tolist()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(str(a.model), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(a.model), local_files_only=True).to(device).eval()
    if model.config.num_labels != 10:
        p.error('Expected a ten-class model with labels 0–9 corresponding to ratings 1–10')
    predictions = []
    with torch.inference_mode():
        for i in range(0,len(texts),a.batch_size):
            batch = tok(texts[i:i+a.batch_size], padding=True, truncation=True,max_length=a.max_length,return_tensors='pt').to(device)
            predictions.extend((model(**batch).logits.argmax(dim=-1)+1).cpu().tolist())
    df['predicted_rating'] = predictions
    a.output.parent.mkdir(parents=True,exist_ok=True)
    df.to_csv(a.output,index=False)
    print(f'Saved {len(df)} predictions to {a.output}')


if __name__ == '__main__':
    main()
