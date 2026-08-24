"""Multi-seed version of ablation.py's cumulative feature groups.

Table II's own footnote already flags that a single run is sensitive to
which rows XGBoost's subsample/colsample_bytree happen to draw. This
re-runs each cumulative group over N_SEEDS seeds on the full 2,813-match
dataset and reports mean +/- std, resolving that footnote with numbers
instead of a caveat.
"""

import numpy as np

from ablation import FEATURE_GROUPS
from modeling import load_features, train_and_evaluate

N_SEEDS = 20


def main():
    df = load_features()
    print(f'{len(df)}-match full dataset, {N_SEEDS} seeds per feature group\n')

    rows = []
    for name, columns in FEATURE_GROUPS.items():
        acc, prec, rec, f1, recall_d, ll = [], [], [], [], [], []
        for seed in range(N_SEEDS):
            r = train_and_evaluate(df, columns, random_state=seed)
            acc.append(r['accuracy'])
            prec.append(r['precision_macro'])
            rec.append(r['recall_macro'])
            f1.append(r['f1_macro'])
            recall_d.append(r['recall_per_class']['D'])
            ll.append(r['log_loss'])
        rows.append({
            'feature set': name,
            'accuracy': f'{np.mean(acc):.4f} +/- {np.std(acc):.4f}',
            'precision_macro': f'{np.mean(prec):.4f} +/- {np.std(prec):.4f}',
            'recall_macro': f'{np.mean(rec):.4f} +/- {np.std(rec):.4f}',
            'f1_macro': f'{np.mean(f1):.4f} +/- {np.std(f1):.4f}',
            'recall_D': f'{np.mean(recall_d):.4f} +/- {np.std(recall_d):.4f}',
            'log_loss': f'{np.mean(ll):.4f} +/- {np.std(ll):.4f}',
        })
        print(f'{name}: done ({N_SEEDS} seeds)')

    import pandas as pd
    summary = pd.DataFrame(rows).set_index('feature set')
    print()
    print(summary.to_string())


if __name__ == '__main__':
    main()
