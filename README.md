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
├── feature_engineering.py   # Tabular feature pipeline (Tower 1 inputs)
├── modeling.py               # Shared train/eval logic (chronological split + XGBoost)
├── train_baseline.py         # Full-feature baseline, run via modeling.py
├── ablation.py                # Feature-group ablation, run via modeling.py
├── tabular_tower.py           # PyTorch Tabular Tower (MLP) -> E_tab embeddings
└── data/
    ├── liga_mx/*.csv          # Raw match results, 2016-2024 (concatenated, deduplicated)
    └── processed/
        ├── liga_mx_features.csv       # Output of feature_engineering.py, 2,813 matches x 57 columns
        ├── tabular_embeddings.csv     # Output of tabular_tower.py: id, date, teams, result, e_tab_0..63
        └── tabular_tower_weights.pt   # Trained TabularTower weights
```

[feature_engineering.py](feature_engineering.py) loads and deduplicates the raw CSVs, sorts chronologically, derives the `result` label (H/D/A) from the score, and computes leakage-free pre-match features per team: team-ID encoding, an Elo rating (home-advantage adjusted, updated match by match), and rolling-window form (goals for/against, points) over the last 3 and 5 matches — both overall and split by venue (home/away subsequence). Cold-start matches (no prior history) get `0`. Output: `data/processed/liga_mx_features.csv`.

On top of that, a **tabular-only baseline** (no deep learning yet, just the engineered features straight into XGBoost) has been trained and evaluated with a strict chronological train/test split, to check the tabular signal is worth building the rest of the architecture on top of:

| | Accuracy | Log loss |
|---|---|---|
| Majority-class baseline ("always H") | 46.0% | 1.064 |
| XGBoost on full engineered feature set | **51.3%** | **1.041** |

A feature ablation ([ablation.py](ablation.py)) further shows where that signal comes from — cumulative feature groups, same split/model config:

| Feature set | Accuracy | Log loss |
|---|---|---|
| Team ID only | 46.7% | 1.058 |
| + Elo | 48.0% | 1.035 |
| + recent form | 48.9% | 1.047 |
| + venue-specific form (full) | 49.2% | 1.043 |

Takeaways: Elo contributes the single largest jump (long-run team strength is the strongest signal available); recent form adds a smaller further gain; venue-splitting adds the least, so it's a defensible but low-impact piece of the feature set. Draws are essentially unpredictable from these features alone (~2% recall) — a known pattern in soccer-outcome modeling, and a plausible place for the text tower to add value later (media coverage of a "toss-up" match may carry signal these stats don't).

**PyTorch Tabular Tower** ([tabular_tower.py](tabular_tower.py)) is now built: team IDs go through an `nn.Embedding` (raw integer IDs would mislead an MLP into treating team identity as an ordered magnitude, unlike a tree model), concatenated with the standardized continuous features, through an MLP trained with a temporary classification head (cross-entropy, early-stopped on a chronological validation split). The head is then discarded and the tower's penultimate layer is exported as a 64-dim `E_tab` per match, for every match in the dataset, to `data/processed/tabular_embeddings.csv` — the artifact the fusion step will consume once `E_text` exists. A `fusion_projection` layer (`Linear(64 → 128)`, matching `D`) is defined in the module but intentionally left untrained, since it has nothing to fuse against yet.

The tower's own classifier head gives a second, independent tabular-only comparison point:

| | Accuracy | Log loss |
|---|---|---|
| Majority-class baseline | 46.0% | 1.064 |
| XGBoost (full engineered features) | **51.3%** | 1.041 |
| PyTorch MLP tower (classifier head) | 49.2% | **1.034** |

Both beat the naive baseline. XGBoost wins on hard accuracy; the MLP is (marginally) better calibrated by log loss. Consistent with the thesis's own premise — boosting handles this domain's noise/variance better on point predictions — but the gap is smaller than expected going in, worth noting explicitly rather than assuming.

Everything below "Tabular Tower" in the architecture — the text tower, projection/fusion, and the final classifier on `E_fusion` — is still pending, and blocked on `E_text` (in progress, owned separately).

## Plan / progress tracker

- [x] Load, clean, and chronologically sort raw match data
- [x] Derive match outcome label from score (not the unreliable `home_win`/`away_win` columns)
- [x] Team-ID encoding (for a future tabular-tower embedding layer)
- [x] Elo rating, leakage-free (pre-match value only)
- [x] Rolling form features: overall + venue-specific, 3- and 5-match windows
- [x] Tabular-only baseline model (XGBoost on engineered features) — beats majority-class baseline
- [x] Feature ablation — quantifies which engineered features actually matter
- [x] PyTorch tabular tower (MLP) producing `E_tab`, exported per match
- [ ] Text extraction pipeline: Spanish-language Club América press coverage, 24-48h pre-match window (in progress, owned separately)
- [ ] PyTorch text tower (RoBERTuito) producing `E_text`
- [ ] Dimensional alignment (`Linear` projections) + fusion (`torch.add`) → `E_fusion`
- [ ] Final classifier (XGBoost/LightGBM) on `E_fusion`
- [ ] Compare multimodal fusion model against the tabular-only baselines above

## Interface for the text tower (for whoever builds it)

The fusion step will join tabular and text embeddings per match. To make that a straight merge, text embeddings should be keyed the same way as `tabular_embeddings.csv`: one row per match, with `id` (matching the raw data's match `id`) and `date` columns, plus a fixed-width embedding (`e_text_0..e_text_N`). Whatever text-extraction approach is used, that output shape is what the tabular side is ready to join against.

## Next up

Tabular Tower is done. Remaining work is blocked on the text tower's `E_text` output; once that lands, the next step here is the projection + fusion (`torch.add`) + final classifier on `E_fusion`, trained end-to-end before detaching for XGBoost/LightGBM.
