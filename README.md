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
   E_tab ∈ ℝ^64                     E_text ∈ ℝ^768 ([CLS] token)
        └───────────────┬─────────────────────┘
                    concatenate [E_tab ; E_text]
                         │
                    E_fusion ∈ ℝ^832 (detached from the PyTorch graph)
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

- **Fusion**: `E_tab` (64-dim) and `E_text` (768-dim) are combined by direct **concatenation**, `[E_tab ; E_text]`, producing an 832-dim `E_fusion`. No projection layer or dimension-matching step: concatenation doesn't require the two embeddings to share a size, only element-wise addition would have. This is also the standard operationalization of early fusion in the multimodal literature the thesis follows, unlike addition, which would need the two embedding spaces to be trained into genuine alignment first — a dependency this design doesn't take on.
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
│   ├── twitter_twitterapiio.py   #   twitterapi.io-based, hybrid Latest+Top, full 2016-2024 history
│   └── twitter_collector.py      #   Bright Data-based (account-only discovery), kept for later use
├── extract_news.py            # Runner: crawl ESPN/Récord/Fox Sports MX -> news_documents.jsonl
├── extract_twitter.py         # Runner: collect tweets -> twitter_documents.jsonl (needs TWITTERAPI_IO_API_KEY, see below)
├── text_coverage_report.py    # Runner: per-source/per-year document coverage across the 350 matches
├── export_text_embeddings.py  # Runner: news+twitter documents -> E_text per match -> text_embeddings.csv
├── train_fusion.py            # Runner: E_tab + E_text -> E_fusion -> XGBoost, vs. same-subset tabular-only baseline
└── data/
    ├── liga_mx/*.csv          # Raw match results, 2016-2024 (concatenated, deduplicated)
    ├── processed/
    │   ├── liga_mx_features.csv       # Output of feature_engineering.py, 2,813 matches x 57 columns
    │   ├── tabular_embeddings.csv     # Output of tabular_tower.py: id, date, teams, result, e_tab_0..63
    │   ├── tabular_tower_weights.pt   # Trained TabularTower weights
    │   └── text_embeddings.csv        # Output of export_text_embeddings.py: id, date, teams, result, e_text_0..767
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

**PyTorch Tabular Tower** ([tabular_tower.py](tabular_tower.py)) is now built: team IDs go through an `nn.Embedding` (raw integer IDs would mislead an MLP into treating team identity as an ordered magnitude, unlike a tree model), concatenated with the standardized continuous features, through an MLP trained with a temporary classification head (cross-entropy, early-stopped on a chronological validation split). The head is then discarded and the tower's penultimate layer is exported as a 64-dim `E_tab` per match, for every match in the dataset, to `data/processed/tabular_embeddings.csv` — the artifact the fusion step will consume once `E_text` exists, concatenated directly at its native 64-dim size (no projection layer; see Multimodal Fusion above).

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
- **Twitter/X**, via [twitterapi.io](https://twitterapi.io) (`text_extraction/twitter_twitterapiio.py`): genuine keyword + `since:`/`until:` date-range search, confirmed against the live API to actually support historical windows across the full 2016-2024 range — unlike everything tried before it. Three free/self-hosted approaches were tried first and confirmed broken against X's current anti-bot defenses: `twikit` and its fork `twifork` both fail X's client-transaction request signing ("Couldn't get KEY_BYTE indices"), and `snscrape`'s hardcoded GraphQL query-ID hash has been rotated out by X (404). [Bright Data](https://brightdata.com)'s Web Scraper API (`text_extraction/twitter_collector.py`) was tried next and works, but its X dataset turned out to only support discovery from a curated account list, not free-text search — kept in the repo for later use with a wider account list, but not the primary path.
- **Hybrid per-match strategy**: "Club América" is high-volume enough that `since:`/`until:` only loosely bound results (reaching a specific 48h window can take 10-15+ pages of newer, out-of-window content first, verified directly) — so each match runs a `Latest` pass (chronological, up to 15 pages, early-stops once a tweet older than the window start is seen) followed by a `Top` pass (engagement-sorted, up to 4 pages) only if `Latest` came up thin. `Top` isn't chronologically ordered (verified: dates jump around across pages), so it's a small fixed-budget supplement to fill gaps cheaply, not a full sweep — and since it skews toward viral content rather than representative discourse, it stays secondary to `Latest`. A credit/time budget (`--credit-budget`/`--time-budget-minutes`) stops the whole run cleanly before ever exceeding what's been paid for, rather than crashing on a real 402 mid-match.
- Both outputs land in `data/raw_text/{news,twitter}_documents.jsonl`, one row per (match, document), keyed by `match_id`/`match_date` — this is what feeds `TextTower.embed_match`'s document list per match. Sparse/zero-coverage matches are flagged by `text_coverage_report.py`, not dropped, matching `embed_match`'s own zero-vector cold-start handling.

**Measured coverage** (`extract_news.py` + `extract_twitter.py --source twitterapi_io --full-history` + `text_coverage_report.py`, full run over all 350 matches): **340/350 matches (97.1%) have at least one document overall**, almost entirely from Twitter (96.9% coverage on its own, vs. 4.0% for news). Per-year: 2017-2023 are all at 100%, 2024 at 97.9%, 2016 at 60.9% (the run's time budget ran out before reaching the earliest 2016 matches — a quick targeted follow-up would close this, not attempted due to a fundamental limit). Only 10 of 350 matches remain at zero coverage: 9 unattempted early-2016 matches plus one (2024-12-09) that was attempted and genuinely came up empty. This is a large jump from an earlier news-only measurement of 4.6% — the twitterapi.io pivot (after Bright Data's account-only discovery proved too narrow) is what made full-history coverage feasible at all.

**Fusion mechanism decided**: concatenation, not the element-wise sum this README originally described. Advisor feedback in review flagged that sum is the non-standard choice here — it requires both embeddings to be trained into a genuinely comparable geometry first (which nothing in this pipeline does), it's not what any of the thesis's cited references use, and it discards information whenever tabular and textual signal partially cancel in a shared dimension. Concatenation avoids all three: it doesn't need matching dimensionality, has no parameters of its own to train, and preserves every dimension both towers produce for XGBoost's splits to use directly. The `fusion_projection` layer previously defined in `tabular_tower.py` (and its would-be text-side counterpart) is gone — there's nothing left to train before the final classifier.

**Fusion evaluated** ([export_text_embeddings.py](export_text_embeddings.py) + [train_fusion.py](train_fusion.py)): real per-match `E_text` is now exported for all 350 matches (`text_tower.py`'s device selection also picked up MPS support along the way, cutting the ~11,860-document embedding run to a few minutes on Apple Silicon). Scored against a same-subset `E_tab`-only baseline (comparing apples to apples — same 350 Club América matches, same chronological split, only variable is whether `E_text` is concatenated on):

| | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | Log loss |
|---|---|---|---|---|---|
| `E_tab` only (64-dim), 350-match subset | 52.9% | 0.512 | 0.498 | 0.449 | **1.010** |
| `E_fusion = [E_tab ; E_text]` (832-dim) | **57.1%** | **0.514** | **0.531** | **0.483** | 1.018 |

Fusion helps overall (+4.3pts accuracy, +3.4pts recall/F1 macro), driven mostly by better H recall (76.7%→86.7%) and better A precision (41%→52%). It's a genuine but partial win, not reported as more than that: draw recall is unchanged at 9.5% in both rows — text did not help the one place the ablation flagged as its clearest opening — and log loss got slightly worse (1.010→1.018), so fusion trades a little calibration for better hard classification. Test set is only 70 matches, so treat these as a first measurement, not a precise estimate.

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
- [x] Twitter collection (`extract_twitter.py --source twitterapi_io --full-history`) — run over all 350 matches (2016-2024); 340/350 (97.1%) have real coverage (news + Twitter combined), 10 gaps remain (9 unattempted early-2016 matches, 1 genuinely empty)
- [x] Real per-match `E_text` export, keyed like `tabular_embeddings.csv` (`export_text_embeddings.py`)
- [x] Concatenation fusion (`[E_tab ; E_text]`) → 832-dim `E_fusion`
- [x] Final classifier (XGBoost) on `E_fusion` (`train_fusion.py`)
- [x] Compare fused model against a same-subset tabular-only baseline — accuracy 52.9%→57.1%, but draw recall unchanged and log loss slightly worse (see above)

## Interface between pipeline stages

Two handoffs, both keyed by match so they compose as straight joins:

1. **Extraction → text tower**: `data/raw_text/{news,twitter}_documents.jsonl`, one row per (match, document), columns `match_id, match_date, home_team, away_team, source, doc_type, doc_id, url, published_at, collected_at, author, title, text, lang, like_count, retweet_count, reply_count, html_cache_path`. `TextTower.embed_match()` takes this match's `text` values as a plain `list[str]`.
2. **Text tower → fusion**: `data/processed/text_embeddings.csv`, same shape as `tabular_embeddings.csv` — one row per match, `id`/`date` columns, plus a fixed-width `e_text_0..e_text_767` embedding (no projection step — concatenated with `E_tab` at its native size). Exported by `export_text_embeddings.py`, scoped to the 350 Club América matches.

## Next up

The core pipeline is now complete end to end: both towers, text extraction, fusion, and a real evaluation against a tabular-only baseline. What's left is refinement rather than new architecture: (1) close the remaining 9-match 2016 coverage gap with a quick targeted `extract_twitter.py` follow-up if full 100% coverage matters; (2) the draw-recall/calibration finding is worth a deeper look — e.g. whether a different pooling strategy for multi-document matches, or simply more text volume, moves it; (3) average the feature-ablation numbers over multiple seeds (flagged as a known limitation in `paper.tex`'s Table II footnote) before treating them as final.
