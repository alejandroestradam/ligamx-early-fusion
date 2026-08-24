"""10-run average of Table III's fusion comparison.

Extends the advisor's "run the model 10 times, report the average"
instruction (applied to the MLP for Table I in
tabular_tower_significance.py) to the fusion result: each run retrains
the tabular tower MLP from scratch (a fresh E_tab, since tabular_tower.py
itself was just found to be non-reproducible run-to-run even with a
fixed seed -- see tabular_tower_significance.py), then trains XGBoost on
E_tab-only and on E_fusion = [E_tab ; E_text] with a matching seed.
E_text itself is deterministic (frozen RoBERTuito encoder, no training),
so only text_embeddings.csv is reused as-is across runs.

This directly answers the significance problem flagged earlier for
Table III (see significance_test.py): a single 70-match test run isn't
reliable evidence on its own.
"""

import numpy as np
import pandas as pd
# tabular_tower (torch) must import before modeling (xgboost) -- see
# tabular_tower_significance.py's note on the macOS OpenMP segfault.
from tabular_tower import CONTINUOUS_COLUMNS, EMBED_DIM, make_tensors, train_and_evaluate_mlp
from modeling import load_features, train_and_evaluate

N_RUNS = 10
TEXT_EMBEDDINGS_PATH = 'data/processed/text_embeddings.csv'


def run_once(full_df, num_teams, text_df, e_text_cols, seed):
    model, mean, std, _ = train_and_evaluate_mlp(full_df, num_teams, random_state=seed)

    import torch
    all_home, all_away, all_cont, _ = make_tensors(full_df, mean, std)
    with torch.no_grad():
        e_tab = model.embed(all_home, all_away, all_cont).numpy()
    e_tab_cols = [f'e_tab_{i}' for i in range(EMBED_DIM)]
    tab_df = pd.concat([
        full_df[['id', 'result']].reset_index(drop=True),
        pd.DataFrame(e_tab, columns=e_tab_cols),
    ], axis=1)

    fusion_df = tab_df.merge(text_df[['id', 'date'] + e_text_cols], on='id', how='inner')
    fusion_df = fusion_df.sort_values('date').reset_index(drop=True)

    tab_result = train_and_evaluate(fusion_df, e_tab_cols, random_state=seed)
    fus_result = train_and_evaluate(fusion_df, e_tab_cols + e_text_cols, random_state=seed)
    return tab_result, fus_result


def summarize(results, label):
    def agg(key):
        vals = np.array([r[key] for r in results])
        return vals.mean(), vals.std()

    print(f'\n{label} -- mean +/- std over {N_RUNS} runs')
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
    text_df = pd.read_csv(TEXT_EMBEDDINGS_PATH, parse_dates=['date'])
    e_text_cols = [c for c in text_df.columns if c.startswith('e_text_')]

    tab_results, fus_results = [], []
    for seed in range(N_RUNS):
        tab_result, fus_result = run_once(full_df, num_teams, text_df, e_text_cols, seed)
        tab_results.append(tab_result)
        fus_results.append(fus_result)
        print(f'run {seed}: E_tab acc={tab_result["accuracy"]:.4f}  '
              f'E_fusion acc={fus_result["accuracy"]:.4f}  '
              f'(delta {fus_result["accuracy"] - tab_result["accuracy"]:+.4f})', flush=True)

    summarize(tab_results, 'E_tab only (64-dim)')
    summarize(fus_results, 'E_fusion = [E_tab ; E_text] (832-dim)')

    deltas = np.array([f['accuracy'] - t['accuracy'] for t, f in zip(tab_results, fus_results)])
    from scipy import stats
    t_stat, p_val = stats.ttest_1samp(deltas, 0.0)
    print(f'\nPaired accuracy delta across {N_RUNS} runs: {deltas.mean():+.4f} +/- {deltas.std():.4f}  '
          f'(fusion wins {int(np.sum(deltas > 0))}/{N_RUNS})')
    print(f'Paired t-test: t={t_stat:.3f}, p={p_val:.4f}')


if __name__ == '__main__':
    main()
