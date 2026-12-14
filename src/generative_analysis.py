"""Reconstructed FLAN-T5 analysis based on the June 2026 report.
Not the original submitted code. Run locally with lawfully obtained input data.
"""
import argparse
from pathlib import Path
import re


def prompts(row, strategy):
    review = str(row['review'])
    context = f"Drug: {row['drugName']}\nCondition: {row['condition']}\n" if strategy == 'structured' else ''
    return (
        f"{context}Review: {review}\nSummarize the review in 10 words or fewer. Return only the summary.",
        f"{context}Review: {review}\nClassify the overall sentiment as positive or negative. Return exactly one label."
    )


def clean_summary(text):
    return ' '.join(text.strip().split()[:10])


def clean_sentiment(text):
    matches = set(re.findall(r'\b(?:positive|negative)\b', text.lower()))
    return next(iter(matches)) if len(matches) == 1 else 'unparsed'


def main():
    import pandas as pd
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', required=True, type=Path, help='Local CSV with drugName, condition, review; optional rating and predicted_rating')
    p.add_argument('--output-dir', type=Path, default=Path('outputs'))
    p.add_argument('--limit', type=int, default=20, help='Rows for a smoke run; use --limit 0 for all rows')
    p.add_argument('--batch-size', type=int, default=8)
    args = p.parse_args()
    if args.limit < 0 or args.batch_size < 1:
        p.error('limit must be nonnegative and batch size positive')
    df = pd.read_csv(args.input)
    required = {'drugName', 'condition', 'review'}
    if missing := required - set(df.columns):
        p.error(f'Missing columns: {sorted(missing)}')
    df = df.copy()
    df['condition'] = df['condition'].fillna('Unknown')
    df['review'] = df['review'].fillna('')
    if args.limit:
        df = df.head(args.limit)
    df = df[[c for c in ['drugName','condition','review','rating','predicted_rating'] if c in df.columns]]
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    tokenizer = AutoTokenizer.from_pretrained('google/flan-t5-small')
    model = AutoModelForSeq2SeqLM.from_pretrained('google/flan-t5-small').to(device).eval()

    @torch.inference_mode()
    def generate(texts, max_new_tokens):
        outputs = []
        for i in range(0, len(texts), args.batch_size):
            batch = tokenizer(texts[i:i+args.batch_size], padding=True, truncation=True, max_length=512, return_tensors='pt').to(device)
            ids = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
            outputs.extend(tokenizer.batch_decode(ids, skip_special_tokens=True))
        return outputs

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for strategy, filename in [('direct','alternative_1_direct_prompt.xlsx'), ('structured','alternative_2_structured_prompt.xlsx')]:
        pairs = [prompts(row, strategy) for row in df.to_dict('records')]
        out = df.copy()
        out['generated_summary'] = [clean_summary(x) for x in generate([x[0] for x in pairs], 32)]
        out['identified_sentiment'] = [clean_sentiment(x) for x in generate([x[1] for x in pairs], 8)]
        out.to_excel(args.output_dir / filename, index=False)
        print(f'{filename}: {len(out)} rows; unparsed labels: {(out.identified_sentiment == "unparsed").sum()}')


if __name__ == '__main__':
    main()
