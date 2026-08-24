"""10-run average of the tabular tower's own head (Table I's "Tabular
tower MLP (own head)" row), per advisor request: a single training run's
metrics aren't reliable evidence on their own -- report mean +/- std over
several runs instead, the same fix already applied to Table II's ablation
groups (see ablation_significance.py) and under consideration for Table
III's fusion result (see significance_test.py).

Only weight init, dropout, and the DataLoader's shuffle order vary across
runs; the chronological train/val/test split itself is deterministic.
"""

import numpy as np
import pandas as pd
# tabular_tower (torch) must import before modeling (xgboost) -- both
# bundle their own OpenMP runtime and the reverse order segfaults on
# macOS with no traceback.
from tabular_tower import train_and_evaluate_mlp
from modeling import load_features

N_RUNS = 10


def main():
    df = load_features()
    num_teams = int(pd.concat([df['home_team_id'], df['away_team_id']]).max()) + 1
    print(f'{len(df)}-match full dataset, {N_RUNS} runs of the tabular tower MLP\n')

    runs = []
    for seed in range(N_RUNS):
        _, _, _, metrics = train_and_evaluate_mlp(df, num_teams, random_state=seed)
        runs.append(metrics)
        print(f'  run {seed}: accuracy={metrics["accuracy"]:.4f}  '
              f'precision(macro)={metrics["precision_macro"]:.4f}  '
              f'recall(macro)={metrics["recall_macro"]:.4f}  '
              f'f1(macro)={metrics["f1_macro"]:.4f}  '
              f'log_loss={metrics["log_loss"]:.4f}  '
              f'recall_D={metrics["recall_per_class"]["D"]:.4f}')

    def agg(key):
        vals = np.array([r[key] for r in runs])
        return vals.mean(), vals.std()

    def agg_class(cls):
        vals = np.array([r['recall_per_class'][cls] for r in runs])
        return vals.mean(), vals.std()

    print(f'\n--- Mean +/- std over {N_RUNS} runs ---')
    for key, label in [
        ('accuracy', 'Accuracy'),
        ('precision_macro', 'Precision (macro)'),
        ('recall_macro', 'Recall (macro)'),
        ('f1_macro', 'F1 (macro)'),
        ('log_loss', 'Log loss'),
    ]:
        m, s = agg(key)
        print(f'  {label:20s}: {m:.4f} +/- {s:.4f}')
    for cls in 'HDA':
        m, s = agg_class(cls)
        print(f'  Recall ({cls}){"":13s}: {m:.4f} +/- {s:.4f}')


if __name__ == '__main__':
    main()
