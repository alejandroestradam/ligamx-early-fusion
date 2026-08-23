"""Feature ablation for the tabular tower.

train_baseline.py answers "does the full engineered feature set beat a
naive baseline". This answers the follow-up: which *part* of that set is
actually doing the work — long-run team strength (Elo), recent form, or
the added granularity of splitting form by venue?

Each group is evaluated with the exact same chronological split and
model configuration as train_baseline.py (see modeling.py), so
differences between rows below are attributable to feature choice alone.
Groups are cumulative, in increasing order of information: team
identity < + Elo < + recent form < + venue-specific form.
"""

import pandas as pd

from modeling import load_features, train_and_evaluate

TEAM_ID = ['home_team_id', 'away_team_id']
ELO = ['home_elo_pre_match', 'away_elo_pre_match', 'elo_diff']
CONTEXT = ['home_matches_played_prior', 'home_rest_days', 'away_matches_played_prior', 'away_rest_days']

OVERALL_FORM, VENUE_FORM = [], []
for side in ('home', 'away'):
    for window in (3, 5):
        for stat in ('goals_for', 'goals_against', 'points'):
            OVERALL_FORM.append(f'{side}_form_{stat}_last_{window}')
            VENUE_FORM.append(f'{side}_venue_form_{stat}_last_{window}')

FEATURE_GROUPS = {
    'team_id only': TEAM_ID,
    '+ Elo': TEAM_ID + ELO,
    '+ recent form': TEAM_ID + ELO + CONTEXT + OVERALL_FORM,
    '+ venue-specific form (full)': TEAM_ID + ELO + CONTEXT + OVERALL_FORM + VENUE_FORM,
}

df = load_features()
rows = []
for name, columns in FEATURE_GROUPS.items():
    result = train_and_evaluate(df, columns)
    rows.append({
        'feature set': name,
        'n_features': result['n_features'],
        'accuracy': result['accuracy'],
        'precision_macro': result['precision_macro'],
        'recall_macro': result['recall_macro'],
        'f1_macro': result['f1_macro'],
        'recall_D': result['recall_per_class']['D'],
        'log_loss': result['log_loss'],
        'trees used': result['best_iteration'],
    })
    print(f'{name} ({result["n_features"]} features): done')

summary = pd.DataFrame(rows).set_index('feature set')
print(f'\nMajority-class baseline: accuracy = {result["majority_accuracy"]:.4f}, '
      f'precision (macro) = {result["majority_precision_macro"]:.4f}, '
      f'recall (macro) = {result["majority_recall_macro"]:.4f}, '
      f'F1 (macro) = {result["majority_f1_macro"]:.4f}, '
      f'log loss = {result["majority_log_loss"]:.4f}\n')
print(summary.round(4))
