"""Baseline classifier on the tabular tower's features alone.

Trains a gradient-boosted (XGBoost) multiclass model on the engineered
features from feature_engineering.py, using a strict chronological
train/test split (no shuffling — this is a time series). Goal: establish
whether the tabular signal alone is predictive before investing in the
text tower and multimodal fusion.
"""

from pathlib import Path 

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from xgboost import XGBClassifier

TEST_FRACTION = 0.2
RANDOM_STATE = 42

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

RESULT_TO_LABEL = {'H': 0, 'D': 1, 'A': 2}
LABEL_TO_RESULT = {v: k for k, v in RESULT_TO_LABEL.items()}

# 1. Load the engineered features and re-apply chronological order
# (persisted as strings in the CSV, so this isn't guaranteed on load).
df = pd.read_csv('data/processed/liga_mx_features.csv', parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)

X = df[FEATURE_COLUMNS]
y = df['result'].map(RESULT_TO_LABEL)

# 2. Chronological split: train on the past, test on the most recent
# matches. A random split would leak future form/Elo trends into training.
split_idx = int(len(df) * (1 - TEST_FRACTION))
X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
print(f'Train: {len(X_train)} matches ({df["date"].iloc[0].date()} to {df["date"].iloc[split_idx - 1].date()})')
print(f'Test:  {len(X_test)} matches ({df["date"].iloc[split_idx].date()} to {df["date"].iloc[-1].date()})')

# 3. Baselines to beat: always predict the majority class (home win) vs.
# the model. A model that can't clear this bar isn't adding value.
majority_class = y_train.mode()[0]
majority_pred = np.full(len(y_test), majority_class)
train_class_proba = y_train.value_counts(normalize=True).sort_index().values
constant_proba = np.tile(train_class_proba, (len(y_test), 1))
print(f'\nMajority-class baseline ("{LABEL_TO_RESULT[majority_class]}" always): '
      f'accuracy = {accuracy_score(y_test, majority_pred):.4f}, '
      f'log loss = {log_loss(y_test, constant_proba):.4f}')

# 4. Gradient-boosted classifier on the engineered tabular features.
# Shallow trees + explicit L1/L2 + early stopping: with only ~2,250 training
# rows against 44 features, an untuned deeper model overfits the training
# period and stops generalizing to the held-out matches.
val_split_idx = int(len(X_train) * 0.85)
X_fit, X_val = X_train.iloc[:val_split_idx], X_train.iloc[val_split_idx:]
y_fit, y_val = y_train.iloc[:val_split_idx], y_train.iloc[val_split_idx:]

model = XGBClassifier(
    objective='multi:softprob',
    num_class=3,
    n_estimators=500,
    max_depth=3,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.6,
    reg_alpha=1.0,
    reg_lambda=2.0,
    min_child_weight=5,
    eval_metric='mlogloss',
    early_stopping_rounds=30,
    random_state=RANDOM_STATE,
)
model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)
print(f'\nEarly stopping at iteration: {model.best_iteration}')

pred_proba = model.predict_proba(X_test)
pred = pred_proba.argmax(axis=1)

print(f'\nXGBoost accuracy: {accuracy_score(y_test, pred):.4f}')
print(f'XGBoost log loss: {log_loss(y_test, pred_proba):.4f}')
print('\nClassification report:')
print(classification_report(y_test, pred, target_names=['H', 'D', 'A']))
print('Confusion matrix (rows=actual, cols=predicted; order H, D, A):')
print(confusion_matrix(y_test, pred))

# 5. Feature importance, to sanity-check the model is leaning on
# sensible signals (Elo/form) rather than noise.
importances = pd.Series(model.feature_importances_, index=FEATURE_COLUMNS)
print('\nTop 10 features by importance:')
print(importances.sort_values(ascending=False).head(10))
