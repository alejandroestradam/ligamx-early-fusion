"""Loads the target-team match list and pre-match text-collection windows.

Mirrors modeling.load_features()'s chronological-sort discipline rather
than reinventing it, since this module reads the exact same engineered
CSV and needs the exact same anti-leakage ordering guarantee.
"""

import pandas as pd

from text_extraction.config import FEATURES_PATH, RECENT_SEASONS, TEAM, WINDOW_HOURS


def load_target_matches(team: str = TEAM, window_hours: int = WINDOW_HOURS) -> pd.DataFrame:
    """One row per match involving `team`, with the 48h pre-kickoff window
    each news/tweet document must fall inside to count as pre-match text
    for that match.
    """
    df = pd.read_csv(FEATURES_PATH, parse_dates=['date'])
    df = df.sort_values('date').reset_index(drop=True)

    is_target = (df['home_team'] == team) | (df['away_team'] == team)
    df = df.loc[is_target, ['id', 'date', 'season', 'round', 'home_team', 'away_team', 'result']].copy()
    df = df.rename(columns={'id': 'match_id', 'date': 'match_date'})

    df['is_home'] = df['home_team'] == team
    df['opponent'] = df['away_team'].where(df['is_home'], df['home_team'])
    df['window_start'] = df['match_date'] - pd.Timedelta(hours=window_hours)
    df['window_end'] = df['match_date']

    return df.reset_index(drop=True)


def recent_seasons_subset(matches_df: pd.DataFrame, n_seasons: int = RECENT_SEASONS) -> pd.DataFrame:
    """Restrict to the most recent `n_seasons` calendar years, e.g. the
    2023-2024 subset used for Twitter collection (recent-only, since
    historical Twitter search isn't feasible — see the plan's rationale).
    """
    recent_years = sorted(matches_df['season'].unique())[-n_seasons:]
    return matches_df[matches_df['season'].isin(recent_years)].reset_index(drop=True)
