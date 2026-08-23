"""Baseline classifier on the tabular tower's features alone.

Trains a gradient-boosted (XGBoost) multiclass model on the engineered
features from feature_engineering.py, using a strict chronological
train/test split (no shuffling — this is a time series). Goal: establish
whether the tabular signal alone is predictive before investing in the
text tower and multimodal fusion.

Split/model logic lives in modeling.py, shared with ablation.py, so the
two scripts can't quietly drift apart on anything but feature selection.
"""

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from modeling import LABEL_TO_RESULT, load_features, train_and_evaluate

FEATURE_COLUMNS = [
    'home_team_id', 'away_team_id',
    'home_elo_pre_match', 'away_elo_pre_match', 'elo_diff',
    'home_matches_played_prior', 'home_rest_days',
    'away_matches_played_prior', 'away_rest_days',
]
for side in ('home', 'away'):
    for window in (3, 5):
        for stat in ('goals_for', 'goals_against', 'points'):
            FEATURE_COLUMNS.append(f'{side}_form_{stat}_last_{window}')
            FEATURE_COLUMNS.append(f'{side}_venue_form_{stat}_last_{window}')

df = load_features()
split_idx = int(len(df) * 0.8)
print(f'Train: {split_idx} matches ({df["date"].iloc[0].date()} to {df["date"].iloc[split_idx - 1].date()})')
print(f'Test:  {len(df) - split_idx} matches ({df["date"].iloc[split_idx].date()} to {df["date"].iloc[-1].date()})')

result = train_and_evaluate(df, FEATURE_COLUMNS)

print(f'\nMajority-class baseline ("{LABEL_TO_RESULT[result["majority_class"]]}" always): '
      f'accuracy = {result["majority_accuracy"]:.4f}, '
      f'precision (macro) = {result["majority_precision_macro"]:.4f}, '
      f'recall (macro) = {result["majority_recall_macro"]:.4f}, '
      f'F1 (macro) = {result["majority_f1_macro"]:.4f}, '
      f'log loss = {result["majority_log_loss"]:.4f}')
print(f'\nEarly stopping at iteration: {result["best_iteration"]}')
print(f'\nXGBoost accuracy:          {result["accuracy"]:.4f}')
print(f'XGBoost precision (macro): {result["precision_macro"]:.4f}')
print(f'XGBoost recall (macro):    {result["recall_macro"]:.4f}')
print(f'XGBoost F1 (macro):        {result["f1_macro"]:.4f}')
print(f'XGBoost log loss:          {result["log_loss"]:.4f}')
print('\nClassification report:')
print(classification_report(result['y_test'], result['pred'], target_names=['H', 'D', 'A']))
print('Confusion matrix (rows=actual, cols=predicted; order H, D, A):')
print(confusion_matrix(result['y_test'], result['pred']))

importances = pd.Series(result['model'].feature_importances_, index=FEATURE_COLUMNS)
print('\nTop 10 features by importance:')
print(importances.sort_values(ascending=False).head(10))
