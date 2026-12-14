# Book Sentiment Analysis + Recommendation (Leak-Free)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/<YOUR-USERNAME>/book-sentiment-recsys/blob/main/notebooks/book_sentiment_recsys_colab.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

Three-class sentiment classification (Negative / Neutral / Positive) on ~3M Amazon book reviews, plus a metadata-aware book recommender. Labels come from the **star rating** (1-2 = Negative, 3 = Neutral, 4-5 = Positive). The model never sees the rating or any feature derived from it, and the notebook shows how the original setup leaked its labels.

## Highlights

- **Leakage ablation:** when labels come from VADER polarity and that same polarity is also an input, accuracy jumps from 66.2% to 97.5%. That jump is leakage, not modelling skill.
- **Best text model:** fine-tuned DistilBERT reaches **77.1%** accuracy / **77.1** macro-F1 on a balanced held-out test set.
- **Best overall:** adding review and book features in a stage-2 gradient-boosting model reaches **78.3%** accuracy / **78.3** macro-F1.
- **Honest evaluation:** the model is also scored on 600,000 never-seen reviews with the natural class distribution (78% positive), where macro-F1 is **0.69**.

## Results

### Balanced test split (13,500 reviews, 4,500 per class)

| Model | Accuracy (%) | Macro-F1 (%) |
|-------|-------------:|-------------:|
| LogReg (frozen BERT) | 69.61 | 69.64 |
| CNN-LSTM-GRU | 65.63 ± 0.25 | 65.63 ± 0.45 |
| CNN-BiLSTM-GRU | 65.49 ± 0.37 | 65.56 ± 0.52 |
| LSTM-CNN | 65.28 ± 0.28 | 65.20 ± 0.35 |
| BiLSTM-CNN | 65.68 ± 0.37 | 65.85 ± 0.44 |
| Ensemble of hybrids (val-weighted) | 67.06 ± 0.20 | 67.14 ± 0.33 |
| **DistilBERT fine-tuned** | **77.07** | **77.12** |
| Stage 2: DistilBERT probs only | 76.84 | 76.92 |
| Stage 2: + A (review meta) | 77.88 | 77.94 |
| Stage 2: + B (book meta) | 76.64 | 76.71 |
| Stage 2: + C (train-only book prior) | 77.12 | 77.17 |
| **Stage 2: + A + B + C** | **78.25** | **78.29** |

Full table: [`results/results_table.csv`](results/results_table.csv).

![Confusion matrix](results/confusion_matrix.png)

DistilBERT per-class results on the balanced test split:

| Class | Precision | Recall | F1 |
|-------|----------:|-------:|---:|
| Negative | 0.8006 | 0.7727 | 0.7864 |
| Neutral | 0.6766 | 0.6973 | 0.6868 |
| Positive | 0.8387 | 0.8422 | 0.8404 |

### Leakage ablation

| Label source | Features | Accuracy | Macro-F1 |
|--------------|----------|---------:|---------:|
| VADER polarity (original, leaky) | BERT only | 0.6617 | 0.4870 |
| VADER polarity (original, leaky) | BERT + polarity | **0.9745** | 0.8521 |
| Star rating (fixed) | BERT only | 0.6961 | 0.6964 |
| Star rating (fixed) | BERT + VADER polarity | 0.6987 | 0.6990 |

### Natural distribution (600,000 unseen reviews)

| Metric | Value |
|--------|------:|
| Majority-class accuracy (always "Positive") | 0.8098 |
| Model accuracy | 0.8258 |
| Macro-F1 | 0.69 |

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| Negative | 0.7468 | 0.7759 | 0.7610 | 70,513 |
| Neutral | 0.2813 | 0.7015 | 0.4016 | 43,603 |
| Positive | 0.9812 | 0.8442 | 0.9075 | 485,884 |

The data is 78% positive, so accuracy alone is misleading here. Neutral precision is low because neutral reviews are rare in the natural distribution while the model was trained on balanced classes.

### Book-level recommender (19,922 books)

Spearman correlation with the mean rating of a held-out half of each book's reviews:

| Scoring signal from the other half | Spearman ρ |
|------------------------------------|-----------:|
| Mean rating (baseline) | 0.4759 |
| Text sentiment only (no ratings) | 0.4524 |
| Rating + text sentiment combined | **0.4804** |

### Data summary

![EDA](results/eda.png)

- Raw reviews: 3,000,000. After cleaning: 1,606,415 reviews across 37,887 books.
- Label share on the cleaned data: Negative 13.0%, Neutral 8.7%, Positive 78.3%.
- Training sample: 90,000 reviews (30,000 per class), split 63,000 / 13,500 / 13,500. The remaining 1,516,415 reviews form the natural held-out pool.

## What's inside

- **Models:** logistic regression on frozen BERT embeddings, four CNN/LSTM/GRU hybrids with a weighted ensemble, and a fine-tuned DistilBERT.
- **Stage-2 gradient boosting:** DistilBERT probabilities plus review meta (A), book metadata (B) and a train-only book prior (C), with a feature-group ablation.
- **No leakage by design:** early stopping and ensemble weights use the validation split only; stage 2 is trained on validation and evaluated on test.
- **Recommender:** book-level scoring with metadata, evaluated on natural held-out reviews.

## Repository layout

```
book-sentiment-recsys/
├── notebooks/
│   └── book_sentiment_recsys_colab.ipynb   # full pipeline with saved outputs
├── results/
│   ├── results_table.csv
│   ├── confusion_matrix.png
│   └── eda.png
├── data/                                   # put the two CSVs here (not tracked)
├── outputs/                                # generated embeddings and model (not tracked)
├── requirements.txt
├── LICENSE
└── README.md
```

## Dataset

Not included (about 1 GB). See [`data/README.md`](data/README.md). You need `Books_rating.csv` and `books_data.csv` from the Amazon Books Reviews dataset.

## Quick start (Google Colab, recommended)

1. Click the **Open In Colab** badge above.
2. Set **Runtime > Change runtime type > GPU (T4)**. Use High-RAM if loading 3M reviews runs out of memory.
3. Upload `Books_rating.csv` and `books_data.csv` (or their zips) under `/content`.
4. **Runtime > Run all.**

Colab already ships most dependencies; the notebook installs `vaderSentiment` itself.

## Running locally

Requires a CUDA GPU (the notebook asserts this).

```bash
git clone https://github.com/<YOUR-USERNAME>/book-sentiment-recsys.git
cd book-sentiment-recsys
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab notebooks/book_sentiment_recsys_colab.ipynb
```

The notebook reads data from `/content` and writes to `/content/outputs/`. Locally, either mirror those paths or change `OUT` and the file locations in the config cell.

## Key configuration

| Parameter | Default | Meaning |
|-----------|---------|---------|
| `PER_CLASS` | 30000 | Balanced training sample size per class |
| `MIN_BOOK_REVIEWS` | 10 | Keep books with at least this many reviews |
| `MAX_LEN` | 128 | Max token length |
| `HYBRID_SEEDS` | `[0, 1, 2]` | Seeds for hybrids and LogReg (use `[0]` to save time) |
| `FT_EPOCHS / FT_BATCH / FT_LR` | 2 / 32 / 3e-5 | DistilBERT fine-tuning |
| `SCORE_N` | 600,000 | Natural-distribution held-out reviews to score |

## Notes and limitations

- Helpfulness votes (feature group A) are post-hoc and would not exist for a brand-new review.
- DistilBERT and stage 2 are single-seed results.
- The recommender is evaluated against held-out review ratings, not per-user rankings. Next steps: NDCG@K against popularity and collaborative-filtering baselines, SHAP explainability, and a cross-domain check.

## License

[MIT](LICENSE)
