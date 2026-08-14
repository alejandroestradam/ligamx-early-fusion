# Liga MX Match Outcome Prediction — Multimodal Two-Tower Architecture

Implementation of Chapter 3 of a Computer Science Master's thesis: a predictive model for Liga MX soccer match outcomes (Win / Draw / Loss) that aims to overcome the statistical variance and overfitting issues that are common in low-scoring sports.

## Goal

Build a match-outcome classifier by combining two very different sources of information:

1. **Historical tabular statistics** (recent team form).
2. **Media/sentiment context** extracted from pre-match press coverage (case study: Club América).

Instead of training deep networks from scratch, the system relies on **Transfer Learning**: pre-trained models are truncated to extract dense embeddings from each modality, the embeddings are fused, and the resulting vector feeds a tree-based boosting ensemble, which tends to handle the noise/variance typical of this domain better than an end-to-end network.

## Architecture: Multimodal Two-Tower "Early Fusion"

```
Tabular (2016-2024_liga_mx.csv)       Text (X API v2, 24-48h pre-match)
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

- **Data**: `data/liga_mx/2016-2024_liga_mx.csv` (Kaggle dataset with Liga MX match results, 2016-2024 — 2,876 fixtures, 24 teams). This is the real accumulated export and the single source of truth; the earlier partial exports (2016-2022, 2016-2023) are subsets of it and are no longer read.
- **Preprocessing constraints**:
  - Strict chronological sorting by `date` (parsed as UTC) to prevent data leakage.
  - **Rolling windows**: pre-match form features (e.g. average goals over the last 3 matches), computed using only matches **prior** to the match date in question.
  - *Cold start*: matches with no prior history (start of a tournament) are imputed to `0`.
- **Model**: Deep MLP or PyTorch TabNet (`torch.nn.Sequential`).
- **Transfer learning**: the final classification layer is removed; the tower outputs a continuous dense embedding `E_tab`.

### 2. Textual Tower (media context and sentiment)

- **Data**: pre-match posts and headlines about Club América (case study), pulled from the **X (Twitter) API v2 search endpoints** — not generic web scraping. The search window for every fixture is derived from that fixture's own kickoff timestamp in `2016-2024_liga_mx.csv`, and each batch of text is keyed by the dataset's match `id`.
- **Preprocessing constraints**: text strictly sourced from a **24-to-48-hour window** before kickoff (`start_time`/`end_time` are enforced server-side by the API), to prevent look-ahead bias.
- **Model**: [`pysentimiento/robertuito-sentiment-analysis`](https://huggingface.co/pysentimiento/robertuito-sentiment-analysis) (RoBERTa pre-trained on Spanish social media).
- **Transfer learning**: the HuggingFace tokenizer is used (handles Spanish slang); the final Softmax layer is removed; the tower outputs the last hidden state of the `[CLS]` token, a 768-dimensional dense embedding `E_text ∈ ℝ^768`.

### 3. Multimodal Fusion & Final Classifier

- **Dimensional alignment**: `E_tab` and `E_text` each go through separate linear projection layers (`nn.Linear`) into a shared dimensional space `D` (e.g. `D = 128`).
- **Fusion**: the projected vectors are combined via **element-wise addition** (`torch.add`), producing `E_fusion`.
- **Classification**: `E_fusion` is detached from the PyTorch graph and fed into a Gradient Boosting classifier (XGBoost or LightGBM) with native regularization, which predicts the final match outcome.

## Current project state

```
.
├── feature_engineering.py            # Tabular tower: feature pipeline (done)
├── text_extraction.py                # Text tower: X API v2 extraction (done)
└── data/
    ├── liga_mx/
    │   └── 2016-2024_liga_mx.csv     # 2,876 rows. Columns: id, referee, timezone,
    │                                 # date, venue_*, season, round, home_team,
    │                                 # away_team, home_win, away_win, home_goals,
    │                                 # away_goals, half-time/extra-time/penalty goals
    ├── processed/
    │   └── liga_mx_features.csv      # written by feature_engineering.py
    └── text/
        ├── club_america_match_text.csv   # written by text_extraction.py
        └── club_america_posts.jsonl      #   (one row per match / one line per post)
```

Dependencies: `pandas`, `numpy`, `requests`.

### `feature_engineering.py` — implemented

Run with:

```bash
python feature_engineering.py
```

Reads `data/liga_mx/2016-2024_liga_mx.csv` directly (no folder glob: the older partial exports are subsets and globbing them back in only reintroduces duplicate `id`s), and writes **2,813 matches** with engineered features to `data/processed/liga_mx_features.csv`. What it does, in order:

1. **Load + dedupe** by `id`.
2. **Clean and sort chronologically** by `date`, parsed with `utc=True` so every kickoff sits on one timeline (the same timeline the text window is computed against). Drops the 63 fixtures with no recorded score (the COVID-suspended 2019 Clausura matches — never played, not a gap to impute).
3. **Team-name normalization** (`Leon`→`León`, `Atletico San Luis`→`Atlético San Luis`): the raw export encodes these two teams both ways, which would otherwise split one team's history into two identities and corrupt every rolling feature.
4. **Label `result`** ∈ {`H`, `D`, `A`}, derived from the score — *not* from the source `home_win`/`away_win` columns, which are `NaN` for nearly every draw.
5. **Team-ID encoding** (`home_team_id`, `away_team_id`) for the tower's embedding layer, so persistent team quality can be learned separately from short-term form.
6. **Elo rating**, updated match by match in chronological order (`K = 20`, home advantage `65`, init `1500`). The value stored on each row is always the **pre-match** rating, making `home_elo_pre_match`, `away_elo_pre_match` and `elo_diff` leakage-free by construction.
7. **Rolling pre-match form**, for windows of **3 and 5** matches, over `goals_for`, `goals_against` and `points` — each in two variants:
   - `form_*`: the team's overall recent form.
   - `venue_form_*`: form restricted to the same venue type (home matches and away matches are treated as two separate chronological subsequences).

   Computed by reshaping to one row per team per match ("long" format) and using a vectorized `groupby` with `shift(1)` (excludes the current match) and `min_periods=1` (the window fills in gradually). Plus `matches_played_prior` and `rest_days`, which let the model distinguish a genuine cold start from a team that is simply in bad form.
8. **Merge back** onto the match-level frame with `home_`/`away_` prefixes; cold-start values are filled with `0`.

### `text_extraction.py` — implemented

Consumes the **X API v2** search endpoints. Requires a bearer token in the environment:

```bash
export X_BEARER_TOKEN="your-token-here"
```

```bash
python text_extraction.py --dry-run          # print the computed windows, no API calls
python text_extraction.py --limit 5          # smoke test against the live API
python text_extraction.py                    # full run (resumable)
```

What it does:

- Loads the same `2016-2024_liga_mx.csv` and filters the **357 Club América fixtures** (home *or* away), sorted chronologically.
- For each fixture, computes the search window **dynamically from that match's own kickoff**: `start_time = kickoff − 48h`, `end_time = kickoff − 24h`, both emitted as RFC 3339 UTC and passed to the API, so the window is enforced server-side.
- Picks the endpoint per window (`--endpoint auto`): `/2/tweets/search/recent` when the window falls inside the last 7 days, `/2/tweets/search/all` (full archive) otherwise.
- Queries Spanish-language, non-retweet, non-reply posts about the club, then normalizes the text for RoBERTuito (URLs → `url`, handles → `@usuario`, whitespace collapsed; emojis, hashtags and accents kept) and drops duplicate headlines via an accent/case/punctuation-insensitive key.
- Writes results **keyed by the dataset's match `id`**, the same key `liga_mx_features.csv` carries, so the two towers join cleanly:
  - `data/text/club_america_match_text.csv` — one row per match: window bounds, opponent, `is_home`, endpoint used, `status`, `n_posts`, and the concatenated `text`.
  - `data/text/club_america_posts.jsonl` — one line per post (id, timestamp, author, metrics, raw + clean text).

Error handling and rate limits:

- **429**: waits out the window using the server's own `x-rate-limit-reset` / `retry-after` header, falling back to exponential backoff.
- **1 req/sec throttle** between calls (`--min-interval`), the binding constraint on full-archive search — stricter than its 300/15-min quota.
- **5xx and network errors**: exponential backoff, up to 5 attempts.
- **401**: fails fast with a clear message (missing/expired token).
- **403 on full-archive search**: this is the realistic failure mode for a 2016-2024 study, since windows older than 7 days need an elevated (Pro / Enterprise / academic) access level. The script reports it once, stops spending requests on an endpoint it knows is closed, and records the remaining matches as `no_archive_access` instead of aborting the run.
- **No results for old dates**: recorded as `status=empty`; with `--widen-on-empty` the window is retried at 96→24h before kickoff (still entirely pre-match) and the widened bound is recorded in `window_hours_before`.
- **Resumable**: output is append-only and matches with a terminal status are skipped on re-run, so an interrupted or rate-limited run picks up where it left off (`--overwrite` starts fresh). Transient errors are left pending and retried next time.

Other flags: `--team`, `--since` / `--until`, `--max-posts`, `--out-dir`, `--data`.

## Suggested next steps (not urgent — to be planned)

1. **Run the text extraction at scale** with a token that has full-archive access, and audit coverage (`status` distribution, posts per match) across 2016-2024.
2. **PyTorch modeling**: implement the `nn.Module` classes for the two-tower architecture — load and truncate RoBERTuito, define the projection layers, the additive fusion, and export the resulting NumPy arrays to feed XGBoost/LightGBM.
3. **Join and evaluate**: merge `liga_mx_features.csv` with `club_america_match_text.csv` on match `id`, and decide how matches with no text are handled (masked text embedding vs. tabular-only baseline).
