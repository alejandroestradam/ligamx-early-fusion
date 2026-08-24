"""Step B of the corpus-quality experiment: compress Step A's cleaned
E_text (768-dim) down to 32 dims via PCA before fusion.

Motivation: the fusion subset has only 280 training matches; 768 text
dims outnumber the tabular tower's own 64 dims by ~12x, so on this few
rows most of that dimensionality is plausibly noise XGBoost has to sift
through rather than signal. Checked against the actual training-fold
embeddings before picking 32: 8 components explain 75.7% of variance,
16 -> 83.9%, 32 -> 90.2%, 64 -> 95.0% (see conversation). 32 is chosen
as the smallest count clearing ~90% while staying below the tabular
tower's own 64-dim footprint, so text can't dominate by dimension count
alone even after compression.

PCA is fit on the chronological *training* portion only (the same
80/20 split boundary train_and_evaluate always uses, which is fixed
regardless of run_id/seed) and applied to the test portion via
transform() only -- fitting on the full 350 rows would leak test-period
structure into the components themselves, the same anti-leakage
discipline tabular_tower.py already applies to its own standardization.
"""

from pathlib import Path

import pandas as pd
from sklearn.decomposition import PCA

INPUT_PATH = 'data/processed/text_embeddings_cleaned.csv'
OUTPUT_PATH = Path('data/processed/text_embeddings_cleaned_pca.csv')
N_COMPONENTS = 32


def main():
    df = pd.read_csv(INPUT_PATH, parse_dates=['date']).sort_values('date').reset_index(drop=True)
    e_text_cols = [c for c in df.columns if c.startswith('e_text_')]

    split_idx = int(len(df) * 0.8)
    pca = PCA(n_components=N_COMPONENTS, random_state=42)
    pca.fit(df[e_text_cols].iloc[:split_idx])
    print(f'Fit PCA({N_COMPONENTS}) on {split_idx} training-fold rows: '
          f'{pca.explained_variance_ratio_.sum():.1%} cumulative variance explained')

    reduced = pca.transform(df[e_text_cols])
    reduced_cols = [f'e_text_{i}' for i in range(N_COMPONENTS)]
    out = pd.concat([
        df[['id', 'date', 'home_team', 'away_team', 'result']],
        pd.DataFrame(reduced, columns=reduced_cols),
    ], axis=1)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUTPUT_PATH, index=False)
    print(f'Saved {len(out)} rows x {N_COMPONENTS}-dim PCA-compressed E_text to {OUTPUT_PATH}')


if __name__ == '__main__':
    main()
