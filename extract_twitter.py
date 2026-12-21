"""Runner: collect Club América pre-match tweets.

Sources, selected via --source:

- blipbird: set BLIPBIRD_API_KEY and pass a positive --request-budget.
  Uses the same Latest+Top collector and resumes completed matches.
- twitterapi_io (legacy default, discontinued 2026-12-19): see
  text_extraction/twitter_twitterapiio.py. Requires TWITTERAPI_IO_API_KEY
  in .env. Supports --credit-budget/--time-budget-minutes to stop cleanly
  once a paid credit/time allowance is used, and --full-history to target
  all matches (newest-first) instead of just the recent-seasons subset.
- brightdata: Bright Data's Web Scraper API. Its X dataset only supports
  discovery from a curated account list (TWITTER_PROFILE_URLS in
  config.py), not free-text search -- kept around for later use with a
  wider account list. Requires BRIGHT_DATA_API_KEY in .env.

These run from the main .venv (Python 3.9); no separate environment is
needed since they only make plain HTTP requests.

Resumable per collection strategy (keyword search or account list): re-running after any
interruption (rate limit, network drop, Ctrl+C, budget exhaustion) picks
up exactly where it left off.
"""

from __future__ import annotations

import argparse
import os

from dotenv import load_dotenv

from text_extraction.matches import load_target_matches, recent_seasons_subset

load_dotenv()


def main(source: str, pilot: int | None, n_seasons: int, full_history: bool,
         credit_budget: int | None, time_budget_minutes: float | None,
         request_budget: int | None = None) -> None:
    if source == 'blipbird':
        if credit_budget is not None or not request_budget or request_budget < 1:
            raise SystemExit('Use --request-budget N (N > 0) instead of --credit-budget for Blipbird.')
    elif request_budget is not None:
        raise SystemExit('--request-budget requires --source blipbird.')
    matches_df = load_target_matches()
    if not full_history:
        matches_df = recent_seasons_subset(matches_df, n_seasons=n_seasons)
    if pilot:
        matches_df = matches_df.sort_values('match_date').tail(pilot).reset_index(drop=True)
    elif source in ('twitterapi_io', 'blipbird'):
        # Newest-first: if the run stops early (budget/time), the already-
        # valuable recent-seasons matches are guaranteed to be covered
        # before spending budget further back in history.
        matches_df = matches_df.sort_values('match_date', ascending=False).reset_index(drop=True)

    print(f'Collecting tweets for {len(matches_df)} matches via {source} '
          f'({matches_df["match_date"].min().date()} to {matches_df["match_date"].max().date()})')

    if source in ('twitterapi_io', 'blipbird'):
        from text_extraction.twitter_twitterapiio import TwitterApiIoConfigError, run_collection
        key_name = 'BLIPBIRD_API_KEY' if source == 'blipbird' else 'TWITTERAPI_IO_API_KEY'
        api_key = os.environ.get(key_name, '').strip()
        if not api_key:
            raise SystemExit(f'Set {key_name} in .env before running the Twitter collector.')
        time_budget_seconds = time_budget_minutes * 60 if time_budget_minutes else None
        if credit_budget:
            print(f'Credit budget: {credit_budget}, time budget: {time_budget_minutes} min')
        try:
            run_collection(api_key, matches_df, credit_budget=credit_budget, time_budget_seconds=time_budget_seconds,
                           source=source, request_budget=request_budget)
        except TwitterApiIoConfigError as exc:
            raise SystemExit(f'{source} request rejected: {exc}') from exc

    elif source == 'brightdata':
        from text_extraction.twitter_collector import BrightDataConfigError, run_collection
        api_key = os.environ.get('BRIGHT_DATA_API_KEY')
        if not api_key:
            raise SystemExit('Set BRIGHT_DATA_API_KEY in .env before running the Twitter collector.')
        try:
            run_collection(api_key, matches_df)
        except BrightDataConfigError as exc:
            raise SystemExit(
                f'Bright Data request rejected: {exc}\n'
                "Check BRIGHT_DATA_API_KEY, and if this is a 400, the input field names in "
                "text_extraction/twitter_collector.py's _scrape may need to match Bright "
                "Data's dashboard sample request for the X Posts dataset."
            ) from exc

    print('\nDone.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', choices=['twitterapi_io', 'brightdata', 'blipbird'], default='twitterapi_io')
    parser.add_argument('--pilot', type=int, default=None, help='restrict to the N most recent matches')
    parser.add_argument('--seasons', type=int, default=2, help='how many recent calendar years to cover')
    parser.add_argument('--full-history', action='store_true', help='target all matches (2016-2024), not just --seasons')
    parser.add_argument('--request-budget', type=int, help='(blipbird) maximum search requests including retries')
    parser.add_argument('--credit-budget', type=int, default=None, help='(twitterapi_io) stop cleanly once this many credits are used')
    parser.add_argument('--time-budget-minutes', type=float, default=None, help='(keyword search) stop cleanly after this many minutes')
    args = parser.parse_args()
    main(args.source, args.pilot, args.seasons, args.full_history, args.credit_budget, args.time_budget_minutes,
         args.request_budget)
