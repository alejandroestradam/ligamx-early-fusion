"""Step C: expanding-window walk-forward cross-validation over the
Club América fusion comparison, with BOTH the tabular tower and the PCA
compression (Step B) retrained per fold on strictly pre-fold data.

Why per-fold retraining, not just more folds against the existing single
tabular tower: the tabular tower's own global 80/20 split only leaves 78
of the 350 Club América matches safely outside its training window
(cutoff 2023-04-08, see conversation) -- nowhere near enough for
meaningful CV. Retraining E_tab (and refitting PCA) per fold on only the
data that fold's test window couldn't have seen is what actually buys
more usable test coverage without leakage.

Fold structure: index-based over the 350-match Club América subset
(chronologically sorted), initial_train=150, chunk=25 -> folds covering
matches 150-349 (200 of 350 = 57.1%), vs. the single split's 70 (20%).

For each fold and each of N_SEEDS seeds:
  1. Train the tabular tower MLP on the full Liga MX dataset restricted
     to dates before the fold's test window (never sees this fold's
     Club América matches or anything after them).
  2. Fit PCA(32) on Step A's cleaned E_text restricted to this fold's
     own training rows only, transform train+test with it.
  3. Train XGBoost (E_tab-only and E_fusion) on this fold's train rows,
     evaluate on this fold's test rows, at the same explicit split_idx.
"""

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.decomposition import PCA

from modeling import load_features, train_and_evaluate
from tabular_tower import EMBED_DIM as TAB_EMBED_DIM, make_tensors, train_and_evaluate_mlp

N_SEEDS = 100
INIT_TRAIN = 150
CHUNK = 25
PCA_COMPONENTS = 32
CLEANED_TEXT_PATH = 'data/processed/text_embeddings_cleaned.csv'


def run_fold(full_df, num_teams, text_df, e_text_raw_cols, test_start, test_end, seed):
    fold_cutoff_date = text_df['date'].iloc[test_start]
    tab_train_pool = full_df[full_df['date'] < fold_cutoff_date].reset_index(drop=True)

    model, mean, std, _ = train_and_evaluate_mlp(tab_train_pool, num_teams, random_state=seed)

    needed_ids = text_df['id'].iloc[:test_end]
    ca_rows = full_df[full_df['id'].isin(needed_ids)].set_index('id').loc[needed_ids].reset_index()
    home, away, cont, _ = make_tensors(ca_rows, mean, std)
    with torch.no_grad():
        e_tab = model.embed(home, away, cont).numpy()
    e_tab_cols = [f'e_tab_{i}' for i in range(TAB_EMBED_DIM)]

    pca = PCA(n_components=PCA_COMPONENTS, random_state=42)
    pca.fit(text_df[e_text_raw_cols].iloc[:test_start])
    e_text_pca = pca.transform(text_df[e_text_raw_cols].iloc[:test_end])
    e_text_cols = [f'e_text_{i}' for i in range(PCA_COMPONENTS)]

    fold_df = pd.concat([
        ca_rows[['id', 'result']].reset_index(drop=True),
        pd.DataFrame(e_tab, columns=e_tab_cols),
        pd.DataFrame(e_text_pca, columns=e_text_cols),
    ], axis=1)

    tab_result = train_and_evaluate(fold_df, e_tab_cols, random_state=seed, split_idx=test_start)
    fus_result = train_and_evaluate(fold_df, e_tab_cols + e_text_cols, random_state=seed, split_idx=test_start)
    return tab_result, fus_result


def summarize(results, label):
    def agg(key):
        vals = np.array([r[key] for r in results])
        return vals.mean(), vals.std()

    print(f'\n{label} -- mean +/- std over {len(results)} (fold x seed) evaluations')
    for key, name in [
        ('accuracy', 'Accuracy'), ('precision_macro', 'Precision (macro)'),
        ('recall_macro', 'Recall (macro)'), ('f1_macro', 'F1 (macro)'), ('log_loss', 'Log loss'),
    ]:
        m, s = agg(key)
        print(f'  {name:20s}: {m:.4f} +/- {s:.4f}')
    for cls in 'HDA':
        vals = np.array([r['recall_per_class'][cls] for r in results])
        print(f'  Recall ({cls}){"":13s}: {vals.mean():.4f} +/- {vals.std():.4f}')


def main():
    full_df = load_features()
    num_teams = int(pd.concat([full_df['home_team_id'], full_df['away_team_id']]).max()) + 1

    text_df = pd.read_csv(CLEANED_TEXT_PATH, parse_dates=['date']).sort_values('date').reset_index(drop=True)
    e_text_raw_cols = [c for c in text_df.columns if c.startswith('e_text_')]

    n = len(text_df)
    folds = [(s, min(s + CHUNK, n)) for s in range(INIT_TRAIN, n, CHUNK)]
    print(f'{len(folds)} folds, walk-forward over matches {INIT_TRAIN}-{n} '
          f'({n - INIT_TRAIN} of {n} = {(n - INIT_TRAIN) / n:.1%} effective test coverage)')

    all_tab, all_fus = [], []
    for fold_idx, (test_start, test_end) in enumerate(folds):
        fold_cutoff_date = text_df['date'].iloc[test_start]
        tab_pool_size = (full_df['date'] < fold_cutoff_date).sum()
        print(f'\nFold {fold_idx}: test rows [{test_start}:{test_end}) '
              f'({test_end - test_start} matches), tabular tower trained on '
              f'{tab_pool_size} pre-{fold_cutoff_date.date()} matches', flush=True)

        for seed in range(N_SEEDS):
            tab_result, fus_result = run_fold(full_df, num_teams, text_df, e_text_raw_cols,
                                               test_start, test_end, seed)
            all_tab.append(tab_result)
            all_fus.append(fus_result)
            if (seed + 1) % 20 == 0:
                print(f'  seed {seed + 1}/{N_SEEDS} done', flush=True)

    summarize(all_tab, 'E_tab only (walk-forward)')
    summarize(all_fus, 'E_fusion (walk-forward, cleaned + PCA-32)')

    deltas = np.array([f['accuracy'] - t['accuracy'] for t, f in zip(all_tab, all_fus)])
    t_stat, p_val = stats.ttest_1samp(deltas, 0.0)
    print(f'\nPaired accuracy delta across {len(deltas)} (fold x seed) evaluations: '
          f'{deltas.mean():+.4f} +/- {deltas.std():.4f}  (fusion wins {int(np.sum(deltas > 0))}/{len(deltas)})')
    print(f'Paired t-test: t={t_stat:.3f}, p={p_val:.6f}')


if __name__ == '__main__':
    main()
