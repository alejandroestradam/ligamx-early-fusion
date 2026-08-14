"""Tabular feature engineering for the Liga MX two-tower model (Tower 1).

Loads the match dataset, cleans and orders it chronologically, derives the
match outcome label from the score, and computes leakage-free per-team
features (overall form, venue-specific form, Elo rating) plus a team-ID
encoding for the tower's embedding layer.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path('data/liga_mx/2016-2024_liga_mx.csv')
OUTPUT_PATH = Path('data/processed/liga_mx_features.csv')

ROLLING_WINDOWS = (3, 5)
INITIAL_ELO = 1500.0
ELO_K_FACTOR = 20.0
ELO_HOME_ADVANTAGE = 65.0

# The raw data encodes some teams inconsistently (e.g. "Leon" vs "Leon"
# with an accent), which would silently split a team's match history into
# two identities and break the rolling-form features below.
TEAM_NAME_FIXES = {
    'Leon': 'León',
    'Atletico San Luis': 'Atlético San Luis',
}

# 1. Load the real match dataset (single accumulated file, 2016-2024).
# Earlier partial exports (2016-2022, 2016-2023) are subsets of this one, so
# there is nothing to concatenate: loading the file directly avoids the
# cross-file duplicate ids that a glob over the folder would introduce.
if not DATA_PATH.exists():
    raise FileNotFoundError(f'Dataset not found: {DATA_PATH}')

print(f'Loading {DATA_PATH}')
df = pd.read_csv(DATA_PATH)

# Defensive: the export has been re-generated a few times and has shipped
# with repeated fixtures before.
if 'id' in df.columns:
    df = df.drop_duplicates(subset=['id'])
else:
    df = df.drop_duplicates()

# 2. Basic cleanup and chronological sorting (critical for time series)
if 'date' not in df.columns:
    raise KeyError('The "date" column was not found in the data.')
# The column is ISO-8601 with an explicit UTC offset; utc=True keeps every
# kickoff on a single timeline, which is what the 24-48h pre-match text
# window in text_extraction.py is computed against.
df['date'] = pd.to_datetime(df['date'], errors='coerce', utc=True)
df = df.dropna(subset=['date'])

df['home_team'] = df['home_team'].replace(TEAM_NAME_FIXES)
df['away_team'] = df['away_team'].replace(TEAM_NAME_FIXES)

# Drop matches with no recorded score: these are the 2019 Clausura
# fixtures suspended by COVID-19 and never played, not a data gap to impute.
df = df.dropna(subset=['home_goals', 'away_goals'])

df = df.sort_values('date').reset_index(drop=True)

# 3. Match outcome label, derived from the score.
# home_win/away_win in the source data are only populated for decisive
# matches (NaN for ~98% of draws), so they can't be used as the label.
df['result'] = np.select(
    [df['home_goals'] > df['away_goals'], df['home_goals'] < df['away_goals']],
    ['H', 'A'],
    default='D',
)

# 4. Team-ID encoding, for the tower's team-identity embedding layer.
# Recent-form features alone don't capture a team's persistent quality;
# an embeddable ID lets the model learn that separately.
all_teams = sorted(set(df['home_team']) | set(df['away_team']))
team_to_id = {team: idx for idx, team in enumerate(all_teams)}
df['home_team_id'] = df['home_team'].map(team_to_id)
df['away_team_id'] = df['away_team'].map(team_to_id)

# 5. Elo rating, updated match by match in chronological order.
# Captures long-run team strength, which short rolling windows miss.
# The rating stored per match is always the *pre-match* value, so using
# it as a feature is leakage-free by construction.
elo_ratings = {}
home_elo_pre, away_elo_pre = [], []
for row in df.itertuples():
    home_elo = elo_ratings.get(row.home_team, INITIAL_ELO)
    away_elo = elo_ratings.get(row.away_team, INITIAL_ELO)
    home_elo_pre.append(home_elo)
    away_elo_pre.append(away_elo)

    expected_home = 1.0 / (1.0 + 10 ** ((away_elo - home_elo - ELO_HOME_ADVANTAGE) / 400.0))
    actual_home = 1.0 if row.result == 'H' else (0.0 if row.result == 'A' else 0.5)
    delta = ELO_K_FACTOR * (actual_home - expected_home)

    elo_ratings[row.home_team] = home_elo + delta
    elo_ratings[row.away_team] = away_elo - delta

df['home_elo_pre_match'] = home_elo_pre
df['away_elo_pre_match'] = away_elo_pre
df['elo_diff'] = df['home_elo_pre_match'] - df['away_elo_pre_match']

# 6. Rolling pre-match form (overall and venue-specific), computed
# without leakage. Reshape to one row per team per match ("long" format)
# so form can be computed with a vectorized groupby instead of a
# per-row date scan.
home_perspective = pd.DataFrame({
    'team': df['home_team'],
    'date': df['date'],
    'match_index': df.index,
    'is_home': True,
    'goals_for': df['home_goals'],
    'goals_against': df['away_goals'],
})
away_perspective = pd.DataFrame({
    'team': df['away_team'],
    'date': df['date'],
    'match_index': df.index,
    'is_home': False,
    'goals_for': df['away_goals'],
    'goals_against': df['home_goals'],
})
long_df = pd.concat([home_perspective, away_perspective], ignore_index=True)
long_df['points'] = np.select(
    [long_df['goals_for'] > long_df['goals_against'],
     long_df['goals_for'] < long_df['goals_against']],
    [3, 0],
    default=1,
)
long_df = long_df.sort_values(['team', 'date']).reset_index(drop=True)

by_team = long_df.groupby('team')
# By (team, is_home): a team's home matches and away matches form two
# separate chronological subsequences, one per venue.
by_team_venue = long_df.groupby(['team', 'is_home'])

# Matches played before this one and days of rest since the last one: both
# let the model tell a genuine cold start (0 games played) apart from a
# team that is simply in poor form (games played, but a 0 average).
long_df['matches_played_prior'] = by_team.cumcount()
long_df['rest_days'] = by_team['date'].diff().dt.days

feature_columns = ['matches_played_prior', 'rest_days']
for window in ROLLING_WINDOWS:
    for stat in ('goals_for', 'goals_against', 'points'):
        # shift(1) excludes the current match; min_periods=1 lets the
        # window fill in gradually instead of requiring `window` prior
        # matches before it produces a value.
        overall_col = f'form_{stat}_last_{window}'
        venue_col = f'venue_form_{stat}_last_{window}'
        long_df[overall_col] = by_team[stat].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )
        long_df[venue_col] = by_team_venue[stat].transform(
            lambda s: s.shift(1).rolling(window, min_periods=1).mean()
        )
        feature_columns += [overall_col, venue_col]

# Cold-start matches (no prior history at that venue) get 0 for both
# form and rest.
long_df[feature_columns] = long_df[feature_columns].fillna(0.0)

# 7. Merge the per-team features back onto the match-level dataframe, once
# from the home team's perspective and once from the away team's. Since
# venue-specific columns were computed within each team's (team, is_home)
# subgroup, filtering by is_home here automatically keeps them venue-correct.
home_features = long_df[long_df['is_home']].set_index('match_index')[feature_columns].add_prefix('home_')
away_features = long_df[~long_df['is_home']].set_index('match_index')[feature_columns].add_prefix('away_')
df = df.join(home_features).join(away_features)

# 8. Persist the engineered feature set for the next pipeline stage
# (dimensional alignment / two-tower modeling).
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT_PATH, index=False)
print(f'Saved {len(df)} matches with engineered features to {OUTPUT_PATH}')

sample_cols = [
    'id', 'date', 'home_team', 'away_team', 'result',
    'home_form_points_last_3', 'home_venue_form_points_last_3',
    'home_elo_pre_match', 'away_elo_pre_match', 'elo_diff',
    'home_team_id', 'away_team_id',
]
print(df[df['home_matches_played_prior'] > 0][sample_cols].head(10))
