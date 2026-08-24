"""Step A of the corpus-quality experiment (see conversation): export
E_text from a cleaned, engagement-weighted version of the Twitter corpus,
instead of export_text_embeddings.py's plain mean-pool over every
collected tweet.

Motivation, checked against the actual corpus before deciding on these
rules (11,819 tweets): text length ranges 10-6853 chars with a handful
(6) of near-empty mentions like "Club América" alone; 40 tweets are
exact-duplicate boilerplate within the corpus (e.g. "Hoy juega el Club
América." posted by 15 different accounts) that add volume but no new
information; like_count is extremely power-law skewed (median 21, max
22,868), meaning a plain mean treats one bot-reply and one
widely-seen tweet as equally informative.

Three changes, each independently justified by that inspection:
  1. Drop documents under MIN_TEXT_LENGTH chars (near-empty mentions).
  2. Drop exact-duplicate text within the same match's document set
     (keep first occurrence) -- redundant boilerplate, not new signal.
  3. Weight pooling by log1p(likes + retweets) instead of a plain mean,
     so a widely-seen tweet counts more without one viral outlier
     (log, not linear, so the max-22,868-likes tweet doesn't swamp the
     other ~30 tweets in that match's window on its own).

Keeps export_text_embeddings.py and its output (text_embeddings.csv)
untouched as the baseline for comparison.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from text_extraction.config import TWITTER_DOCUMENTS_PATH
from text_extraction.matches import load_target_matches
from text_tower import EMBED_DIM, TextTower

MIN_TEXT_LENGTH = 20
OUTPUT_PATH = Path('data/processed/text_embeddings_cleaned.csv')


def load_documents_by_match():
    docs = pd.read_json(TWITTER_DOCUMENTS_PATH, lines=True)
    before = len(docs)

    docs = docs[docs['text'].str.len() >= MIN_TEXT_LENGTH]
    after_length_filter = len(docs)

    docs = docs.drop_duplicates(subset=['match_id', 'text'], keep='first')
    after_dedup = len(docs)

    docs['engagement'] = docs['like_count'].fillna(0) + docs['retweet_count'].fillna(0)
    docs['weight'] = np.log1p(docs['engagement']) + 1.0  # +1 so a zero-engagement tweet still counts

    print(f'{before} raw tweets -> {after_length_filter} after length filter '
          f'(-{before - after_length_filter}) -> {after_dedup} after per-match dedup '
          f'(-{after_length_filter - after_dedup})')

    by_match = {}
    for match_id, group in docs.groupby('match_id'):
        by_match[match_id] = (group['text'].tolist(), group['weight'].tolist())
    return by_match


def main():
    matches = load_target_matches()
    docs_by_match = load_documents_by_match()
    total_docs = sum(len(v[0]) for v in docs_by_match.values())

    tower = TextTower()
    print(f'Embedding on device: {tower.device}')
    print(f'{len(matches)} matches, {total_docs} documents total (cleaned)')

    rows = []
    for i, match in enumerate(matches.itertuples()):
        texts, weights = docs_by_match.get(match.match_id, ([], None))
        e_text = tower.embed_match(texts, weights=weights if texts else None).numpy()
        rows.append(e_text)
        if (i + 1) % 25 == 0 or (i + 1) == len(matches):
            print(f'  {i + 1}/{len(matches)} matches embedded', flush=True)

    embedding_cols = [f'e_text_{i}' for i in range(EMBED_DIM)]
    embeddings_df = pd.concat([
        matches[['match_id', 'match_date', 'home_team', 'away_team', 'result']]
        .rename(columns={'match_id': 'id', 'match_date': 'date'})
        .reset_index(drop=True),
        pd.DataFrame(rows, columns=embedding_cols),
    ], axis=1)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    embeddings_df.to_csv(OUTPUT_PATH, index=False)

    n_with_text = sum(1 for v in docs_by_match.values() if v[0])
    print(f'\nSaved {len(embeddings_df)} E_text embeddings ({EMBED_DIM}-dim) to {OUTPUT_PATH}')
    print(f'{n_with_text}/{len(matches)} matches had real text ({n_with_text / len(matches):.1%}).')


if __name__ == '__main__':
    main()
