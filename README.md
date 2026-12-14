# Drug Review Rating Prediction and Generative Analysis

Academic deep learning and NLP project by **Raya Wattad**, prepared for Prof. Kobi Gal (June 2026).

## Overview
This project combines ten-class drug-review rating prediction with generative review summarization and binary sentiment classification.

## Project workflow

1. Exploratory data analysis: rating imbalance, review lengths, drug frequencies and medical conditions.
2. Text preprocessing: combine drug name, condition and review; handle missing conditions; map ratings to class labels.
3. Fine-tune DistilBERT for rating prediction, using a stratified training/validation split and weighted cross-entropy.
4. Use FLAN-T5-small to generate concise summaries and sentiment labels, comparing direct and structured prompting strategies.
5. Evaluate classification performance and analyze limitations.

## Dataset and models

The academic report describes 161,297 training reviews and 53,766 test reviews from the Drugs.com review dataset. Raw reviews are not distributed here.

| Component | Approach |
| --- | --- |
| Rating prediction | DistilBERT |
| Summarization and sentiment | FLAN-T5-small |
| Class imbalance | Weighted cross-entropy |
| Evaluation | Accuracy, weighted precision, recall and F1 |

## Reported validation results

| Metric | Score |
| --- | ---: |
| Accuracy | 37.2% |
| Weighted precision | 37.1% |
| Weighted recall | 37.2% |
| Weighted F1 | 36.5% |

These values are reported in the original academic report and have not been independently reproduced. Ten-class classification remains challenging; the model is affected by imbalanced rating frequencies. The report does not provide quantitative evaluation of summary quality or sentiment accuracy.

## Original notebook experiments

The recovered Colab notebook contains two DistilBERT training implementations using 30,000 training and 6,000 validation samples, a 256-token limit, batch size 16, and three configured epochs.

| Experiment | Validation accuracy | Weighted F1 |
| --- | ---: | ---: |
| Baseline | 47.97% | 44.29% |
| Class-weighted | 42.12% | 42.57% |

These are recorded notebook outputs, not independently rerun results. The notebook configuration differs from the final report; the report results above are kept separate. Class weighting did not improve aggregate accuracy or weighted F1 in this notebook experiment. The recovered notebook does not contain the FLAN-T5 implementation.

## Repository status

This is a portfolio case study based on the academic project report, not a runnable source-code release. The original implementation, full report, model weights, raw reviews and generated review-level outputs are not included.

## References

- [Gräßer et al., Aspect-based sentiment analysis of drug reviews (2018)](https://doi.org/10.1145/3194658.3194677)
- [Sanh et al., DistilBERT (2019)](https://arxiv.org/abs/1910.01108)
- [Chung et al., Scaling Instruction-Finetuned Language Models (2022)](https://arxiv.org/abs/2210.11416)

Academic research only; not a medical recommendation system.
