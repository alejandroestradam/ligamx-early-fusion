"""Shared train/evaluate logic for the tabular-tower baseline and its
feature ablations (train_baseline.py, ablation.py).

Kept separate from train_baseline.py so both scripts run the exact same
chronological split and model configuration and only vary which feature
columns go in — otherwise the two could quietly drift apart and any
difference in their numbers wouldn't be attributable to features alone.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, log_loss, precision_recall_fscore_support
from xgboost import XGBClassifier

TEST_FRACTION = 0.2
VAL_FRACTION_OF_TRAIN = 0.15
RANDOM_STATE = 42

RESULT_TO_LABEL = {'H': 0, 'D': 1, 'A': 2}
LABEL_TO_RESULT = {v: k for k, v in RESULT_TO_LABEL.items()}


def load_features():
    """Load the engineered feature set, re-sorted chronologically."""
    df = pd.read_csv('data/processed/liga_mx_features.csv', parse_dates=['date'])
    return df.sort_values('date').reset_index(drop=True)


def train_and_evaluate(df, feature_columns, random_state=RANDOM_STATE, split_idx=None):
    """Chronological split, regularized XGBoost, evaluated against the
    majority-class baseline. Returns a dict of metrics so callers can
    print a full report (train_baseline.py) or tabulate several runs
    side by side (ablation.py).

    random_state is exposed (default unchanged) so significance_test.py
    can re-run the same chronological split under several seeds to
    separate a genuine effect from XGBoost's own training stochasticity
    (subsample/colsample_bytree draw different rows/columns per seed).

    split_idx overrides the default 80/20 TEST_FRACTION cut with an
    explicit row count for train_fusion_walkforward.py's expanding-window
    folds, where each fold's train/test boundary is a specific date, not
    a fixed ratio of that fold's row count.
    """
    X = df[feature_columns]
    y = df['result'].map(RESULT_TO_LABEL)

    split_idx = split_idx if split_idx is not None else int(len(df) * (1 - TEST_FRACTION))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    majority_class = y_train.mode()[0]
    majority_pred = np.full(len(y_test), majority_class)
    train_class_proba = y_train.value_counts(normalize=True).sort_index().values
    constant_proba = np.tile(train_class_proba, (len(y_test), 1))
    majority_accuracy = accuracy_score(y_test, majority_pred)
    majority_log_loss = log_loss(y_test, constant_proba)
    majority_precision_macro, majority_recall_macro, majority_f1_macro, _ = precision_recall_fscore_support(
        y_test, majority_pred, average='macro', zero_division=0
    )

    val_split_idx = int(len(X_train) * (1 - VAL_FRACTION_OF_TRAIN))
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
        random_state=random_state,
    )
    model.fit(X_fit, y_fit, eval_set=[(X_val, y_val)], verbose=False)

    pred_proba = model.predict_proba(X_test)
    pred = pred_proba.argmax(axis=1)

    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, pred, labels=[0, 1, 2], zero_division=0
    )
    precision_macro, recall_macro, f1_macro, _ = precision_recall_fscore_support(
        y_test, pred, average='macro', zero_division=0
    )

    return {
        'model': model,
        'feature_columns': feature_columns,
        'n_features': len(feature_columns),
        'best_iteration': model.best_iteration,
        'majority_class': majority_class,
        'majority_accuracy': majority_accuracy,
        'majority_log_loss': majority_log_loss,
        'majority_precision_macro': majority_precision_macro,
        'majority_recall_macro': majority_recall_macro,
        'majority_f1_macro': majority_f1_macro,
        'accuracy': accuracy_score(y_test, pred),
        'log_loss': log_loss(y_test, pred_proba),
        'precision_macro': precision_macro,
        'recall_macro': recall_macro,
        'f1_macro': f1_macro,
        'precision_per_class': dict(zip('HDA', precision)),
        'recall_per_class': dict(zip('HDA', recall)),
        'f1_per_class': dict(zip('HDA', f1)),
        'y_test': y_test,
        'pred': pred,
        'pred_proba': pred_proba,
    }
