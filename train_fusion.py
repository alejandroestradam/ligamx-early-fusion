"""Final classifier on the fused multimodal embedding E_fusion = [E_tab ; E_text].

Scoped to the 350 Club América matches -- the only ones with real E_text,
since text was only ever collected for this case study (see paper.tex
Section III-D). To isolate exactly what adding text contributes, the
comparison baseline here is XGBoost on E_tab alone over this same
350-match subset (not the full-dataset Table I baseline in the paper,
which uses the raw engineered features over all 2,813 matches and would
conflate a different feature representation with a different subset).

Split/model logic is shared with train_baseline.py/ablation.py via
modeling.py, so all four scripts stay on the exact same chronological
split and XGBoost configuration.
"""

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from modeling import LABEL_TO_RESULT, train_and_evaluate

TABULAR_EMBEDDINGS_PATH = 'data/processed/tabular_embeddings.csv'
TEXT_EMBEDDINGS_PATH = 'data/processed/text_embeddings.csv'


def load_fusion_dataset():
    tab = pd.read_csv(TABULAR_EMBEDDINGS_PATH, parse_dates=['date'])
    text = pd.read_csv(TEXT_EMBEDDINGS_PATH, parse_dates=['date'])
    e_tab_cols = [c for c in tab.columns if c.startswith('e_tab_')]
    e_text_cols = [c for c in text.columns if c.startswith('e_text_')]

    df = tab[['id', 'date', 'result'] + e_tab_cols].merge(
        text[['id'] + e_text_cols], on='id', how='inner',
    )
    df = df.sort_values('date').reset_index(drop=True)
    return df, e_tab_cols, e_text_cols


def report(name, result):
    print(f'\n{name}')
    print(f'  Majority-class baseline ("{LABEL_TO_RESULT[result["majority_class"]]}" always): '
          f'accuracy = {result["majority_accuracy"]:.4f}, log loss = {result["majority_log_loss"]:.4f}')
    print(f'  Accuracy:          {result["accuracy"]:.4f}')
    print(f'  Precision (macro): {result["precision_macro"]:.4f}')
    print(f'  Recall (macro):    {result["recall_macro"]:.4f}')
    print(f'  F1 (macro):        {result["f1_macro"]:.4f}')
    print(f'  Log loss:          {result["log_loss"]:.4f}')
    print(f'  Recall per class:  {result["recall_per_class"]}')
    print('  Classification report:')
    print(classification_report(result['y_test'], result['pred'], target_names=['H', 'D', 'A']))
    print('  Confusion matrix (rows=actual, cols=predicted; order H, D, A):')
    print(confusion_matrix(result['y_test'], result['pred']))


def main():
    df, e_tab_cols, e_text_cols = load_fusion_dataset()
    split_idx = int(len(df) * 0.8)
    print(f'{len(df)} matches with both E_tab and E_text (Club América case study)')
    print(f'Train: {split_idx} matches ({df["date"].iloc[0].date()} to {df["date"].iloc[split_idx - 1].date()})')
    print(f'Test:  {len(df) - split_idx} matches ({df["date"].iloc[split_idx].date()} to {df["date"].iloc[-1].date()})')

    tabular_only = train_and_evaluate(df, e_tab_cols)
    report(f'E_tab only ({len(e_tab_cols)}-dim), same 350-match subset', tabular_only)

    fusion = train_and_evaluate(df, e_tab_cols + e_text_cols)
    report(f'E_fusion = [E_tab ; E_text] ({len(e_tab_cols) + len(e_text_cols)}-dim)', fusion)

    print('\n--- Summary ---')
    print(f'{"":30s} {"Accuracy":>10s} {"Prec(macro)":>12s} {"Recall(macro)":>14s} {"F1(macro)":>10s} {"LogLoss":>9s}')
    for name, r in [('E_tab only', tabular_only), ('E_fusion (E_tab + E_text)', fusion)]:
        print(f'{name:30s} {r["accuracy"]:>10.4f} {r["precision_macro"]:>12.4f} '
              f'{r["recall_macro"]:>14.4f} {r["f1_macro"]:>10.4f} {r["log_loss"]:>9.4f}')


if __name__ == '__main__':
    main()
