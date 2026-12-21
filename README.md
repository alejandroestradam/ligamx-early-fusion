# Liga MX Match Outcome Prediction — Two-Tower Early Fusion Architecture

A hybrid classifier for Liga MX (Mexican first division) match outcome prediction (Home / Draw / Away) that fuses historical match statistics with transfer-learned embeddings of pre-match media coverage. Companion code for the paper *"A Two-Tower Early Fusion Architecture Combining Transfer-Learned Embeddings and Tabular Statistics for Club América Football Outcome Prediction in Liga MX."*

## Overview

Automated football outcome prediction has a well-documented performance ceiling: classical statistical models and tree-based methods trained on tabular match data alone plateau in a narrow accuracy band, and deep networks trained from scratch tend to overfit when the available sample is small — a persistent constraint in football, where even a full season yields only a few hundred matches.

This project addresses that constraint with a two-tower early fusion design: a tabular tower and a text tower are each trained or pre-trained independently, truncated after their last hidden layer to produce dense embeddings, and combined by concatenation into a single feature vector consumed by a gradient-boosted classifier. The text tower reuses a Spanish-social-media-pretrained language model as a frozen encoder rather than training language understanding from scratch on a small sports corpus, under the transfer-learning principle that linguistic knowledge should be transferred, not learned, when data is scarce.

The architecture is evaluated on eight seasons of Liga MX (2016–2024, 2,813 matches) for the tabular-only baseline, and on a 350-fixture Club América case study — the club generating the most media discussion in the league, and therefore the richest pre-match textual signal — for the full multimodal comparison.

## Architecture

```
Tabular features (Liga MX statistics)      Pre-match text (Twitter/X)
              │                                       │
      Tabular Tower (MLP)                    Text Tower (RoBERTuito)
      head removed → E_tab ∈ R^64            head removed → E_text ∈ R^768
              │                                       │
              │                              PCA compression (case study only)
              │                              PCA_32(E_text) ∈ R^32
              │                                       │
              └───────────────┬───────────────────────┘
                     Concatenate [E_tab ; E_text]
                          E_fusion
                               │
                     XGBoost / LightGBM
                    → {Home win, Draw, Away win}
```

- **Tabular tower**: an MLP with a shared team-identity embedding layer and standardized continuous features (Elo rating, rolling-window form), trained end to end with a temporary classification head that is discarded after training. The retained output is `E_tab`, a 64-dimensional embedding, not a prediction.
- **Text tower**: [`pysentimiento/robertuito-sentiment-analysis`](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis), a RoBERTa model pre-trained on Spanish social media text, used purely as a frozen encoder — its sentiment head is discarded in favor of the `[CLS]` token's last hidden state (768-dim), mean-pooled across a match's pre-match documents.
- **Fusion**: direct concatenation, `[E_tab ; E_text]`, without any learned projection layer. In the 350-fixture case study, `E_text` is additionally compressed to 32 dimensions via PCA (fit on training-fold data only) before concatenation, to fit the sample size available at that scale.
- **Classifier**: XGBoost / LightGBM on the fused vector, with early stopping on a chronologically held-out validation split.

## Results

**Tabular-only baseline** (full 2,813-match dataset, chronological 80/20 split):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Log loss |
|---|---|---|---|---|---|
| Majority-class baseline | 46.0% | 0.153 | 0.333 | 0.210 | 1.064 |
| XGBoost, full feature set | **51.3%** | **0.451** | **0.429** | **0.377** | 1.041 |
| Tabular tower MLP (own head) | 49.3% ± 0.7 | 0.331 ± 0.048 | 0.398 ± 0.012 | 0.336 ± 0.014 | **1.037** ± 0.005 |

**Feature ablation** (mean ± std over 20 seeds):

| Feature set | Accuracy | Recall (draw) | Log loss |
|---|---|---|---|
| Team identity only | 46.1% ± 0.3 | 0.055 ± 0.008 | 1.058 ± 0.001 |
| + Elo rating | 48.2% ± 0.4 | 0.086 ± 0.018 | 1.036 ± 0.001 |
| + recent form | 48.9% ± 0.6 | 0.048 ± 0.015 | 1.048 ± 0.002 |
| + venue-specific form | 49.5% ± 0.7 | 0.028 ± 0.009 | 1.043 ± 0.002 |

**Fused multimodal model vs. same-subset tabular-only baseline** (Club América, 350 fixtures, mean ± std over 100 runs):

| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Log loss |
|---|---|---|---|---|---|
| `E_tab` only (64-dim) | 52.9% ± 3.7 | 0.472 ± 0.099 | 0.488 ± 0.037 | 0.442 ± 0.049 | 1.016 ± 0.029 |
| `E_fusion = [E_tab ; PCA₃₂(E_text)]` (96-dim) | **57.1%** ± 2.7 | **0.553** ± 0.103 | **0.503** ± 0.027 | **0.455** ± 0.040 | **1.014** ± 0.020 |

Paired t-test on accuracy across the 100 runs: t = 4.26, p < 0.0001. Confirmed by an independent expanding-window walk-forward cross-validation (8 chronological folds, both the tabular tower and the PCA compression retrained per fold on strictly pre-fold data) at a smaller magnitude (+0.8 points, p < 0.001) — consistent with the single-split estimate above being an upper bound on the true effect. Draw recall is essentially unchanged by fusion (9.9% → 10.0%): the text signal improves decisive-outcome classification but does not yet close the model's draw-prediction gap.

A single training run at this sample size was not statistically distinguishable from no effect (McNemar exact test, bootstrap confidence interval); the results above are the outcome of a power-analysis-derived multi-run evaluation protocol, not a single training run.

## Repository Structure

```
├── feature_engineering.py             # Tabular feature pipeline (Elo, rolling form, leakage-free)
├── modeling.py                        # Shared train/eval logic: chronological split + XGBoost
├── train_baseline.py                  # Tabular-only baseline (Table I)
├── ablation.py / ablation_significance.py   # Feature ablation (Table II), single-run and multi-seed
├── tabular_tower.py                   # PyTorch tabular tower (MLP) -> E_tab
├── tabular_tower_significance.py      # Multi-run MLP evaluation
├── export_tabular_embeddings_multirun.py    # Cache E_tab across N independent training runs
├── text_tower.py                      # RoBERTuito frozen encoder -> E_text
├── export_text_embeddings.py          # Twitter documents -> E_text per match
├── export_text_embeddings_cleaned.py  # + corpus cleaning / engagement-weighted pooling
├── export_text_embeddings_pca.py      # PCA compression of E_text (leakage-safe, fit on train only)
├── train_fusion.py                    # E_tab + E_text -> E_fusion -> XGBoost (single run)
├── train_fusion_from_cache.py         # Same, using cached multi-run E_tab (Table III)
├── train_fusion_walkforward.py        # Expanding-window walk-forward robustness check
├── significance_test.py               # McNemar test, bootstrap CI, power analysis
├── text_extraction/                   # Data collection pipeline (Club América pre-match text)
│   ├── matches.py                     #   350 target matches + 48h pre-match windows
│   ├── news_{base,record,espn,foxsports,marca}.py   # Per-site news adapters
│   ├── twitter_twitterapiio.py        #   twitterapi.io hybrid Latest+Top collector
│   └── twitter_collector.py           #   Bright Data collector (account-based, kept for later use)
├── extract_news.py / extract_twitter.py    # Data collection runners
└── text_coverage_report.py            # Per-source, per-year document coverage report
```

Raw and processed data (`data/`) are not tracked in this repository — see [Data Availability](#data-availability).

## Setup

Requires Python 3.9+.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

[TwitterAPI.io](https://twitterapi.io/) discontinued the original keyword search on 2026-12-19.
The legacy default returns HTTP 410 even with a new key. For an optional paid alternative,
set `BLIPBIRD_API_KEY` separately and explicitly choose `--source blipbird` as shown below.
The request budget caps attempts including retries, not dollars. Each search page can cost
money even when empty. Use timezone-aware match dates for the UTC window check. The old credit budget does not apply. Historical coverage may differ.

The keyword collectors reuse completed match IDs and append to the same document file.
Raw Blipbird responses have a separate `_blipbird.json` suffix. If the budget runs out mid-match,
that match is not marked complete and its pages may be billed again on the next run.
For a separate experiment, start in a clean data directory with the engineered features.
Bright Data's account-based collection is unchanged.

## Reproducing the Results

```bash
# Tabular pipeline
python feature_engineering.py
python train_baseline.py                    # Table I, XGBoost row
python tabular_tower_significance.py         # Table I, MLP row (10-run average)
python ablation_significance.py              # Table II

# Text pipeline (Club América case study)
python extract_twitter.py --source blipbird --pilot 1 --request-budget 19  # paid, one match
python export_text_embeddings.py             # or export_text_embeddings_cleaned.py + export_text_embeddings_pca.py

# Fusion evaluation
python export_tabular_embeddings_multirun.py # cache 100 independent tabular-tower runs
python train_fusion_from_cache.py            # Table III
python train_fusion_walkforward.py           # robustness check
```

## Data Availability

This repository does not redistribute the underlying data. The tabular dataset is a third-party Kaggle export ([Escareo, 2023](https://www.kaggle.com/datasets/gerardojaimeescareo/ligamx-matches-2016-2022)); the collected Twitter/X corpus is not republished in bulk, consistent with the platform's terms of service on redistributing scraped content. All code needed to regenerate both, given appropriate API access, is included.

## Citation

If you use this code, please cite the accompanying paper:

```bibtex
@inproceedings{estrada2026twotower,
  title     = {A Two-Tower Early Fusion Architecture Combining Transfer-Learned Embeddings and Tabular Statistics for Club Am{\'e}rica Football Outcome Prediction in Liga MX},
  author    = {Estrada, Alejandro and Estrada, Jesus},
  booktitle = {Proc. International Conference on Electrical and Computer Engineering Researches (ICECER)},
  year      = {2026}
}
```

## License

No license has been specified for this repository. All rights reserved unless otherwise noted.
