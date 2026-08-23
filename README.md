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
- **Preprocessing constraints**: text strictly sourced from the **48 hours** before kickoff, to prevent look-ahead bias.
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
├── text_tower.py               # RoBERTuito wrapper (frozen encoder) -> E_text embeddings
├── text_extraction/            # Text-collection pipeline (Club América pre-match text)
│   ├── matches.py                #   the 350 target matches + 48h windows
│   ├── news_{base,record,espn,foxsports,marca}.py   #   per-site adapters
│   ├── news_assign.py            #   ledger -> per-match (match, document) join
│   ├── wayback.py, http_cache.py, checkpoint.py   #   shared crawl infra
│   └── twitter_collector.py      #   Bright Data-based, recent-seasons-only
├── extract_news.py            # Runner: crawl ESPN/Récord/Fox Sports MX -> news_documents.jsonl
├── extract_twitter.py         # Runner: collect 2023-2024 tweets -> twitter_documents.jsonl (needs BRIGHT_DATA_API_KEY, see below)
├── text_coverage_report.py    # Runner: per-source/per-year document coverage across the 350 matches
└── data/
    ├── liga_mx/*.csv          # Raw match results, 2016-2024 (concatenated, deduplicated)
    ├── processed/
    │   ├── liga_mx_features.csv       # Output of feature_engineering.py, 2,813 matches x 57 columns
    │   ├── tabular_embeddings.csv     # Output of tabular_tower.py: id, date, teams, result, e_tab_0..63
    │   └── tabular_tower_weights.pt   # Trained TabularTower weights
    └── raw_text/               # Output of the text-extraction pipeline (see below)
        ├── news_documents.jsonl, twitter_documents.jsonl   #   one row per (match, document)
        └── coverage_report.csv
```

[feature_engineering.py](feature_engineering.py) loads and deduplicates the raw CSVs, sorts chronologically, derives the `result` label (H/D/A) from the score, and computes leakage-free pre-match features per team: team-ID encoding, an Elo rating (home-advantage adjusted, updated match by match), and rolling-window form (goals for/against, points) over the last 3 and 5 matches — both overall and split by venue (home/away subsequence). Cold-start matches (no prior history) get `0`. Output: `data/processed/liga_mx_features.csv`.

On top of that, a **tabular-only baseline** (no deep learning yet, just the engineered features straight into XGBoost) has been trained and evaluated with a strict chronological train/test split, to check the tabular signal is worth building the rest of the architecture on top of:

| | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Log loss |
|---|---|---|---|---|---|
| Majority-class baseline ("always H") | 46.0% | 0.153 | 0.333 | 0.210 | 1.064 |
| XGBoost on full engineered feature set | **51.3%** | **0.451** | **0.429** | **0.377** | **1.041** |

Accuracy alone is a misleading headline here: the majority-class baseline already scores 46% by always guessing "H" (the plurality outcome), so a small accuracy gain doesn't say much on its own about whether the model actually learned anything about all three outcomes. Macro-averaged precision/recall/F1 (unweighted mean across H/D/A) are more honest, since they weight each outcome class equally regardless of how common it is — and per-class breakdown (below) shows exactly where the model's 51.3% is coming from: mostly H and A, barely at all from D.

A feature ablation ([ablation.py](ablation.py)) further shows where that signal comes from — cumulative feature groups, same split/model config:

| Feature set | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Recall (Draw) | Log loss |
|---|---|---|---|---|---|---|
| Team ID only | 46.7% | 0.380 | 0.379 | 0.344 | 0.069 | 1.058 |
| + Elo | 48.0% | 0.427 | 0.404 | 0.380 | 0.104 | 1.035 |
| + recent form | 48.9% | 0.452 | 0.413 | 0.380 | 0.069 | 1.047 |
| + venue-specific form (full) | 49.2% | 0.393 | 0.407 | 0.354 | 0.014 | 1.043 |

Takeaways: Elo contributes the single largest jump (long-run team strength is the strongest signal available); recent form adds a smaller further gain; venue-splitting adds the least, so it's a defensible but low-impact piece of the feature set. Draws are essentially unpredictable from these features alone — recall on D peaks at 10% with Elo alone and *drops* to 1% once the full feature set (including venue-splitting) is added, even as accuracy keeps ticking up. That's the accuracy-vs-recall gap in miniature: more features make the model incrementally better at calling H/A, which nudges accuracy up, while making it strictly worse at ever calling D. A known pattern in soccer-outcome modeling, and a plausible place for the text tower to add value later (media coverage of a "toss-up" match may carry signal these stats don't).

**PyTorch Tabular Tower** ([tabular_tower.py](tabular_tower.py)) is now built: team IDs go through an `nn.Embedding` (raw integer IDs would mislead an MLP into treating team identity as an ordered magnitude, unlike a tree model), concatenated with the standardized continuous features, through an MLP trained with a temporary classification head (cross-entropy, early-stopped on a chronological validation split). The head is then discarded and the tower's penultimate layer is exported as a 64-dim `E_tab` per match, for every match in the dataset, to `data/processed/tabular_embeddings.csv` — the artifact the fusion step will consume once `E_text` exists. A `fusion_projection` layer (`Linear(64 → 128)`, matching `D`) is defined in the module but intentionally left untrained, since it has nothing to fuse against yet.

The tower's own classifier head gives a second, independent tabular-only comparison point:

| | Accuracy | Log loss |
|---|---|---|
| Majority-class baseline | 46.0% | 1.064 |
| XGBoost (full engineered features) | **51.3%** | 1.041 |
| PyTorch MLP tower (classifier head) | 49.2% | **1.034** |

Both beat the naive baseline. XGBoost wins on hard accuracy; the MLP is (marginally) better calibrated by log loss. Consistent with the thesis's own premise — boosting handles this domain's noise/variance better on point predictions — but the gap is smaller than expected going in, worth noting explicitly rather than assuming.

**Text Tower encoder** ([text_tower.py](text_tower.py)) is built as well, ahead of the text data itself: RoBERTuito is loaded via `AutoModel` rather than `AutoModelForSequenceClassification`, so its sentiment classification head is never loaded in the first place, and `TextTower.embed_document` returns the 768-dim `[CLS]` last-hidden-state directly. `TextTower.embed_match` mean-pools multiple documents into one vector for matches with several pieces of coverage, and returns a zero vector for matches with none. Because RoBERTuito arrives pre-trained and isn't fine-tuned here, none of this required the Liga MX text corpus — the module is exercised with sample Spanish text in its own smoke test (`python text_tower.py`).

**Text extraction pipeline** (`text_extraction/`, `extract_news.py`, `extract_twitter.py`) now provides the real per-match documents that `text_tower.py` consumes. Originally scoped as someone else's part; taken over in-house once the obvious approach ("scrape Twitter/X since 2016") turned out to hit a real blocker: X's native API only permits historical search on its Enterprise tier (~$42K/month), and the free tools that used to work around this are all dead as of 2026. Scoped to the 350 Club América matches (2016-2024):

- **News** (ESPN, Récord, Fox Sports MX — Marca is bot-protected, opt-in/manual only): crawled once per site into a deduplicated article ledger, then joined against every match's 48h window in a separate, network-free step (an article can legitimately serve more than one match if two kickoffs are <48h apart). A live, page-by-page audit found Récord's apparently-deep archive (87+ pages) is actually only genuinely populated from ~January 2025 onward — likely a CMS migration artifact — so despite looking like the most reliable source, it contributes essentially nothing to a 2016-2024 dataset. ESPN and Fox Sports MX's live pages only expose ~10-20 recent items directly, so historical reach for both comes from walking Wayback Machine snapshots instead.
- **Twitter/X**: no historical search attempted. Collected only for the 2023-2024 seasons (~70 matches), via [Bright Data](https://brightdata.com)'s Web Scraper API (`text_extraction/twitter_collector.py`) — a paid, browser-farm-backed scraping service. Three free/self-hosted approaches were tried first and each confirmed broken against X's current anti-bot defenses: `twikit` and its fork `twifork` both fail X's client-transaction request signing ("Couldn't get KEY_BYTE indices" — X changed its frontend bundle), and `snscrape`'s hardcoded GraphQL query-ID hash has since been rotated out by X (404). The collector submits an async "discover by keyword" job per match window via Bright Data's `/datasets/v3/trigger` + `/progress` + `/snapshot` endpoints, and classifies failures the same way the news pipeline does (transient — rate limit/5xx/network — gets backoff and retry; a config problem like a bad API key stops the run immediately rather than burning calls on a broken request); checkpoints per match; stops via a circuit breaker rather than silently producing an empty run.
- Because Bright Data is a plain HTTP API rather than a logged-in browser session, `extract_twitter.py` runs from the main `.venv` (Python 3.9) like everything else — no separate environment needed (the earlier `twikit`-based version required an isolated Python 3.10+ `.venv-twitter`, since `twikit`'s own code uses `X | Y` union syntax incompatible with 3.9; that's now retired).
- Both outputs land in `data/raw_text/{news,twitter}_documents.jsonl`, one row per (match, document), keyed by `match_id`/`match_date` — this is what feeds `TextTower.embed_match`'s document list per match. Sparse/zero-coverage matches are flagged by `text_coverage_report.py`, not dropped, matching `embed_match`'s own zero-vector cold-start handling.

**Measured news coverage** (`extract_news.py` + `text_coverage_report.py`, full run over the 2023-2024 scope, Fox Sports MX and ESPN only — Récord found nothing in range as expected): 14 of 350 matches (4.0%) have at least one document overall; within the scope actually targeted, coverage is 6.8% for 2023 and 23.4% for 2024, 0% for 2016-2022 (outside every source's genuinely reachable range, as expected and now confirmed rather than assumed). Twitter collection hasn't run yet — it needs a Bright Data API key in `.env` (`BRIGHT_DATA_API_KEY`, see `.env.example`); the exact input field names the collector sends (`keyword`/`start_date`/`end_date`) are Bright Data's documented general convention for keyword discovery, not a worked example specific to the X Posts dataset, so a first pilot run is the real verification step (see `text_extraction/twitter_collector.py`'s `_trigger_job` docstring if it needs adjusting).

One thing still open, not yet decided: how the fusion projections (`fusion_projection` in `tabular_tower.py`, and its text-side counterpart) actually get trained once both embeddings exist for every match — a joint temporary classifier over the summed vector, mirroring how `E_tab`'s own head was trained, or something else.

Everything below "Text Tower" in the architecture — dimensional alignment training, fusion, and the final classifier on `E_fusion` — is still pending, blocked on running Twitter collection (needs credentials) and wiring both extraction outputs through `text_tower.py`.

## Plan / progress tracker

- [x] Load, clean, and chronologically sort raw match data
- [x] Derive match outcome label from score (not the unreliable `home_win`/`away_win` columns)
- [x] Team-ID encoding (for a future tabular-tower embedding layer)
- [x] Elo rating, leakage-free (pre-match value only)
- [x] Rolling form features: overall + venue-specific, 3- and 5-match windows
- [x] Tabular-only baseline model (XGBoost on engineered features) — beats majority-class baseline
- [x] Feature ablation — quantifies which engineered features actually matter
- [x] PyTorch tabular tower (MLP) producing `E_tab`, exported per match
- [x] RoBERTuito text tower encoder (frozen, head discarded, `[CLS]` extraction + mean-pooling) — tested on sample text, not yet wired to real match data
- [x] Text extraction pipeline built and run: news adapters (ESPN/Récord/Fox Sports MX) — full 2023-2024 sweep done, 14/350 matches (4.0%) covered, measured not assumed
- [ ] Twitter collection (`extract_twitter.py`) — built (via Bright Data), not yet run; needs a Bright Data API key in `.env` (manual signup step, outside this codebase)
- [ ] Real per-match `E_text` export, keyed like `tabular_embeddings.csv` (wire `text_tower.py` to `data/raw_text/*.jsonl`)
- [ ] Dimensional alignment (`Linear` projections) + fusion (`torch.add`) → `E_fusion`
- [ ] Final classifier (XGBoost/LightGBM) on `E_fusion`
- [ ] Compare multimodal fusion model against the tabular-only baselines above

## Interface between pipeline stages

Two handoffs, both keyed by match so they compose as straight joins:

1. **Extraction → text tower**: `data/raw_text/{news,twitter}_documents.jsonl`, one row per (match, document), columns `match_id, match_date, home_team, away_team, source, doc_type, doc_id, url, published_at, collected_at, author, title, text, lang, like_count, retweet_count, reply_count, html_cache_path`. `TextTower.embed_match()` takes this match's `text` values as a plain `list[str]`.
2. **Text tower → fusion**: same shape as `tabular_embeddings.csv` — one row per match, `id`/`date` columns, plus a fixed-width embedding (`e_text_0..e_text_767` before projection, or post-projection at `D`). Not yet exported; `tabular_embeddings.csv` (`id, date, teams, result, e_tab_0..63`) is the pattern to match.

## Next up

Both towers' mechanics are built (`tabular_tower.py`, `text_tower.py`), and news extraction has run end-to-end with real, measured coverage. Next: run `extract_twitter.py --pilot 10` once a Bright Data API key is in `.env`, to confirm the collector's request shape actually matches Bright Data's X Posts dataset before the full 70-match sweep; then export real per-match `E_text` (wiring `text_tower.py` to both extraction outputs), decide and train the fusion projections, then the final classifier on `E_fusion`, before detaching for XGBoost/LightGBM.
