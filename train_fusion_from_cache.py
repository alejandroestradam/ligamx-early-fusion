"""Re-run Table III's E_tab-only vs E_fusion comparison over the 10
cached tabular-tower runs (data/processed/tabular_embeddings_runs.csv,
produced by export_tabular_embeddings_multirun.py) against the current
E_text (data/processed/text_embeddings.csv, Twitter-only as of the
export_text_embeddings.py fix).

No retraining of the MLP needed -- that's the whole point of caching the
10 runs. Only XGBoost is trained here, with a matching seed per cached
run, same as train_fusion_significance.py's full-pipeline version but
much cheaper since E_tab is loaded, not regenerated.
"""

import sys

import numpy as np
import pandas as pd
from scipy import stats

from modeling import train_and_evaluate

TABULAR_RUNS_PATH = 'data/processed/tabular_embeddings_runs.csv'
TEXT_EMBEDDINGS_PATH = sys.argv[1] if len(sys.argv) > 1 else 'data/processed/text_embeddings.csv'


def summarize(results, label):
    def agg(key):
        vals = np.array([r[key] for r in results])
        return vals.mean(), vals.std()

    print(f'\n{label} -- mean +/- std over {len(results)} cached runs')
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
    print(f'Text embeddings: {TEXT_EMBEDDINGS_PATH}')
    tab_runs = pd.read_csv(TABULAR_RUNS_PATH, parse_dates=['date'])
    text_df = pd.read_csv(TEXT_EMBEDDINGS_PATH, parse_dates=['date'])
    e_tab_cols = [c for c in tab_runs.columns if c.startswith('e_tab_')]
    e_text_cols = [c for c in text_df.columns if c.startswith('e_text_')]
    run_ids = sorted(tab_runs['run_id'].unique())

    tab_results, fus_results = [], []
    for run_id in run_ids:
        tab_df = tab_runs[tab_runs['run_id'] == run_id][['id', 'result'] + e_tab_cols]
        fusion_df = tab_df.merge(text_df[['id', 'date'] + e_text_cols], on='id', how='inner')
        fusion_df = fusion_df.sort_values('date').reset_index(drop=True)

        tab_result = train_and_evaluate(fusion_df, e_tab_cols, random_state=run_id)
        fus_result = train_and_evaluate(fusion_df, e_tab_cols + e_text_cols, random_state=run_id)
        tab_results.append(tab_result)
        fus_results.append(fus_result)
        print(f'run {run_id}: E_tab acc={tab_result["accuracy"]:.4f}  '
              f'E_fusion acc={fus_result["accuracy"]:.4f}  '
              f'(delta {fus_result["accuracy"] - tab_result["accuracy"]:+.4f})', flush=True)

    summarize(tab_results, 'E_tab only (64-dim)')
    summarize(fus_results, 'E_fusion = [E_tab ; E_text] (832-dim, Twitter-only text)')

    deltas = np.array([f['accuracy'] - t['accuracy'] for t, f in zip(tab_results, fus_results)])
    t_stat, p_val = stats.ttest_1samp(deltas, 0.0)
    print(f'\nPaired accuracy delta across {len(run_ids)} runs: {deltas.mean():+.4f} +/- {deltas.std():.4f}  '
          f'(fusion wins {int(np.sum(deltas > 0))}/{len(run_ids)})')
    print(f'Paired t-test: t={t_stat:.3f}, p={p_val:.4f}')


if __name__ == '__main__':
    main()
