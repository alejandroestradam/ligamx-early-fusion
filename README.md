# Liga MX Match Outcome Prediction — Multimodal Two-Tower Architecture

Implementation of Chapter 3 of a Computer Science Master's thesis: a predictive model for Liga MX soccer match outcomes (Win / Draw / Loss) that aims to overcome the statistical variance and overfitting issues that are common in low-scoring sports.

## Goal

Build a match-outcome classifier by combining two very different sources of information:

1. **Historical tabular statistics** (recent team form).
2. **Media/sentiment context** extracted from pre-match press coverage (case study: Club América).

Instead of training deep networks from scratch, the system relies on **Transfer Learning**: pre-trained models are truncated to extract dense embeddings from each modality, the embeddings are fused, and the resulting vector feeds a tree-based boosting ensemble, which tends to handle the noise/variance typical of this domain better than an end-to-end network.

## Architecture: Multimodal Two-Tower "Early Fusion"

```
Tabular (historical CSV)              Text (press, 24-48h pre-match)
        │                                     │
   Deep MLP / TabNet                  RoBERTuito (Spanish RoBERTa)
   (classification head                (final Softmax layer
    removed)                            removed)
        │                                     │
   E_tab (dense embedding)          E_text ∈ ℝ^768 ([CLS] token)
        │                                     │
  Linear(E_tab → D)                  Linear(E_text → D)      D = 128
        └───────────────┬─────────────────────┘
                    torch.add (element-wise fusion)
                         │
                    E_fusion (detached from the PyTorch graph)
                         │
              XGBoost / LightGBM (final classifier,
              native regularization) → {Win, Draw, Loss}
```

### 1. Tabular Tower (historical stats)

- **Data**: `data/liga_mx/*.csv` (Kaggle dataset with match results, 2016-2024; several accumulated files are concatenated and deduplicated).
- **Preprocessing constraints**:
  - Strict chronological sorting by `date` to prevent data leakage.
  - **Rolling windows**: pre-match form features (e.g. average goals over the last 3 matches), computed using only matches **prior** to the match date in question.
  - *Cold start*: matches with no prior history (start of a tournament) are imputed to `0`.
- **Model**: Deep MLP or PyTorch TabNet (`torch.nn.Sequential`).
- **Transfer learning**: the final classification layer is removed; the tower outputs a continuous dense embedding `E_tab`.

### 2. Textual Tower (media context and sentiment)

- **Data**: pre-match news, press conferences, and media coverage specific to Club América (case study).
- **Preprocessing constraints**: text strictly sourced from a **24-to-48-hour window** before kickoff, to prevent look-ahead bias.
- **Model**: [`pysentimiento/robertuito-sentiment-analysis`](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis) (RoBERTa pre-trained on Spanish social media).
- **Transfer learning**: the HuggingFace tokenizer is used (handles Spanish slang); the final Softmax layer is removed; the tower outputs the last hidden state of the `[CLS]` token, a 768-dimensional dense embedding `E_text ∈ ℝ^768`.

### 3. Multimodal Fusion & Final Classifier

- **Dimensional alignment**: `E_tab` and `E_text` each go through separate linear projection layers (`nn.Linear`) into a shared dimensional space `D` (e.g. `D = 128`).
- **Fusion**: the projected vectors are combined via **element-wise addition** (`torch.add`), producing `E_fusion`.
- **Classification**: `E_fusion` is detached from the PyTorch graph and fed into a Gradient Boosting classifier (XGBoost or LightGBM) with native regularization, which predicts the final match outcome.

## Current project state

```
paper/
├── feature_engineering.py       # Only script implemented so far
└── data/liga_mx/
    ├── 2016-2022_liga_mx.csv
    ├── 2016-2023_liga_mx.csv
    └── 2016-2024_liga_mx.csv    # ~2,877 rows, columns: id, referee, timezone,
                                  # date, venue_*, season, round, home_team, away_team,
                                  # home_win, away_win, home_goals, away_goals,
                                  # half-time/extra-time/penalty goals, etc.
```

[feature_engineering.py](feature_engineering.py) currently:

- Loads and concatenates all CSVs in `data/liga_mx/`, deduplicating by `id`.
- Cleans and sorts chronologically by `date` (critical anti-leakage step).
- Implements `get_recent_goals(team, current_date, n_games=3)`: a rolling-window function that computes a team's average goals over its last N matches **prior** to `current_date`, without leakage and handling cold start (returns `0` when there's no history).
- Tests this function on the first 100 matches, generating the `home_form_goals_last_3` column as a quick sanity check.

In short: only the most basic piece of the **Tabular Tower** is done (a single form feature, on a small sample). Everything else (additional features, the text tower, PyTorch modeling, and fusion/classification) is still pending.

## Suggested next steps (not urgent — to be planned)

1. **Complete the tabular pipeline**: generalize `get_recent_goals` to more features (away-team goals/points/goals conceded over the last N matches) and apply it to the full dataset (not just the first 100 matches).
2. **Text extraction script**: use `gnews`, `BeautifulSoup`, or a similar tool to fetch Spanish-language headlines about Club América in the 24-48h window before each match date in the tabular dataset.
3. **PyTorch modeling**: implement the `nn.Module` classes for the two-tower architecture — load and truncate RoBERTuito, define the projection layers, the additive fusion, and export the resulting NumPy arrays to feed XGBoost/LightGBM.

## Agent's understanding summary

This document summarizes the context agreed upon with a previous agent. The project is at a **very early stage**: the architecture is well specified (multimodal two-tower with early fusion), but only about ~5% is implemented — data loading, chronological sorting, and one rolling-window function tested on a sample. Missing: (a) the rest of the tabular features, (b) the entire text tower (scraping + sentiment model), and (c) the PyTorch modeling of both towers, the fusion, and the connection to the boosting classifier.

The project originally started in Spanish; going forward, all code, comments, and documentation are in English, since the work now targets an international congress submission.
