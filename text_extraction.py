"""Pre-match text extraction for the Liga MX two-tower model (Tower 2).

Reads the real match dataset (`data/liga_mx/2016-2024_liga_mx.csv`), keeps
every Club América fixture (home or away), and for each one queries the X
(Twitter) API v2 search endpoint for Spanish-language posts published in the
24-to-48-hour window *before* kickoff. The window is derived from each
match's own timestamp, so the text is causally prior to the result by
construction (no look-ahead bias).

Output (one row per match, plus the raw posts) is keyed by the dataset's
`id` column, which is the same key `feature_engineering.py` carries into
`data/processed/liga_mx_features.csv`, so the two towers can be joined later.

Usage
-----
    export X_BEARER_TOKEN="..."
    python text_extraction.py --dry-run          # show windows, no API calls
    python text_extraction.py --limit 5          # smoke test against the API
    python text_extraction.py                    # full run (resumable)

Access note: windows older than 7 days can only be searched with the
full-archive endpoint (`/2/tweets/search/all`), which requires an elevated
(Pro / Enterprise / academic) access level. With a Basic token only the last
7 days are reachable; the script detects this, reports it once, and records
the unreachable matches instead of failing the whole run.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import requests

DATA_PATH = Path('data/liga_mx/2016-2024_liga_mx.csv')
OUTPUT_DIR = Path('data/text')

TEAM = 'Club America'  # exactly as spelled in the dataset

# Search window, in hours before kickoff. 48 -> 24 is the pre-match press
# cycle: squad news and previews are out, the match has not started.
WINDOW_START_HOURS_BEFORE = 48
WINDOW_END_HOURS_BEFORE = 24
# Used only with --widen-on-empty, for old windows where archive coverage of
# the smaller accounts is thin.
WIDENED_START_HOURS_BEFORE = 96

SEARCH_ALL_URL = 'https://api.x.com/2/tweets/search/all'
SEARCH_RECENT_URL = 'https://api.x.com/2/tweets/search/recent'
RECENT_ENDPOINT_DAYS = 7

# The full-archive endpoint is capped at 1 request/second per app, which is
# stricter than its 300/15min quota, so it is the binding constraint.
MIN_REQUEST_INTERVAL_SECONDS = 1.1
MAX_RETRIES = 5
MAX_RESULTS_PER_PAGE = 100

TWEET_FIELDS = 'created_at,lang,author_id,public_metrics,possibly_sensitive'

# Spanish-language chatter about the club. Kept deliberately narrow: the
# fused embedding is meant to capture *coverage of América*, so generic
# league talk is noise. `-is:retweet` avoids counting the same headline
# hundreds of times, `-is:reply` drops most of the fan back-and-forth.
QUERY_TERMS = [
    '"Club América"',
    '"Club America"',
    '"las Águilas del América"',
    '#ClubAmerica',
    '#AmericaCampeon',
    '#VamosAmerica',
]
QUERY_FILTERS = 'lang:es -is:retweet -is:reply'

URL_RE = re.compile(r'https?://\S+|www\.\S+')
MENTION_RE = re.compile(r'@\w+')
WHITESPACE_RE = re.compile(r'\s+')


# --------------------------------------------------------------------------
# Match selection and window computation
# --------------------------------------------------------------------------

def load_team_matches(data_path: Path, team: str) -> pd.DataFrame:
    """Load the dataset and return the given team's matches, chronologically."""
    if not data_path.exists():
        raise FileNotFoundError(f'Dataset not found: {data_path}')

    df = pd.read_csv(data_path)
    if 'id' in df.columns:
        df = df.drop_duplicates(subset=['id'])

    missing = {'id', 'date', 'home_team', 'away_team'} - set(df.columns)
    if missing:
        raise KeyError(f'Dataset is missing required columns: {sorted(missing)}')

    # utc=True mirrors feature_engineering.py: the source column is ISO-8601
    # with an explicit offset, and every window below is computed in UTC
    # because that is what the API expects.
    df['date'] = pd.to_datetime(df['date'], errors='coerce', utc=True)
    df = df.dropna(subset=['date'])

    is_team = (df['home_team'] == team) | (df['away_team'] == team)
    matches = df.loc[is_team].sort_values('date').reset_index(drop=True)
    if matches.empty:
        available = sorted(set(df['home_team']) | set(df['away_team']))
        raise ValueError(
            f'No matches found for team {team!r}. Names in the dataset: {available}'
        )
    return matches


def build_windows(matches: pd.DataFrame, team: str, start_hours: int) -> list[dict]:
    """One search window per match, derived from that match's kickoff."""
    windows = []
    for row in matches.itertuples():
        kickoff = row.date.to_pydatetime()
        windows.append({
            'match_id': int(row.id),
            'kickoff_utc': to_api_timestamp(kickoff),
            'window_start': to_api_timestamp(kickoff - timedelta(hours=start_hours)),
            'window_end': to_api_timestamp(
                kickoff - timedelta(hours=WINDOW_END_HOURS_BEFORE)
            ),
            'window_hours_before': f'{start_hours}-{WINDOW_END_HOURS_BEFORE}',
            'season': getattr(row, 'season', ''),
            'round': getattr(row, 'round', ''),
            'home_team': row.home_team,
            'away_team': row.away_team,
            'is_home': row.home_team == team,
            'opponent': row.away_team if row.home_team == team else row.home_team,
        })
    return windows


def to_api_timestamp(moment: datetime) -> str:
    """RFC 3339 in UTC, the only format the v2 search endpoints accept."""
    return moment.astimezone(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def build_query(max_length: int) -> str:
    """Longest OR-group of QUERY_TERMS that fits the endpoint's query limit."""
    terms = list(QUERY_TERMS)
    while terms:
        query = f'({" OR ".join(terms)}) {QUERY_FILTERS}'
        if len(query) <= max_length:
            return query
        # Terms are ordered most to least important, so trimming from the
        # tail degrades recall gracefully instead of breaking the request.
        terms.pop()
    raise ValueError('QUERY_FILTERS alone exceed the endpoint query limit')


# --------------------------------------------------------------------------
# Text processing
# --------------------------------------------------------------------------

def clean_text(text: str) -> str:
    """Light normalization aligned with RoBERTuito's expected input.

    URLs and handles are replaced by placeholders rather than deleted so the
    tokenizer still sees a token where a link was; emojis, hashtags and
    accents are kept, since the Spanish-social-media model was pre-trained
    on exactly that.
    """
    text = URL_RE.sub('url', text)
    text = MENTION_RE.sub('@usuario', text)
    text = text.replace('’', "'")
    return WHITESPACE_RE.sub(' ', text).strip()


def to_post_record(item: dict) -> dict:
    """Flatten one API tweet object into the record we persist."""
    metrics = item.get('public_metrics') or {}
    return {
        'post_id': item.get('id'),
        'created_at': item.get('created_at'),
        'author_id': item.get('author_id'),
        'lang': item.get('lang'),
        'like_count': metrics.get('like_count'),
        'retweet_count': metrics.get('retweet_count'),
        'raw_text': item.get('text', ''),
        'clean_text': clean_text(item.get('text', '')),
    }


def dedupe_key(text: str) -> str:
    """Accent-, case- and punctuation-insensitive form used only for matching.

    Accents are folded for the key (never in the stored text, which the
    Spanish model needs intact) because the same headline circulates both
    with and without them.
    """
    folded = unicodedata.normalize('NFKD', text.lower())
    folded = ''.join(char for char in folded if not unicodedata.combining(char))
    return re.sub(r'[^\w\s]', '', folded).strip()


def dedupe_posts(posts: list[dict]) -> list[dict]:
    """Drop near-identical posts (copy-pasted headlines, quote spam)."""
    seen, unique = set(), []
    for post in posts:
        key = dedupe_key(post['clean_text'])
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(post)
    return unique


# --------------------------------------------------------------------------
# X API v2 client
# --------------------------------------------------------------------------

class RateLimitedOut(Exception):
    """Raised when retries are exhausted on a 429."""


class AccessLevelError(Exception):
    """Raised on 403: the token's access level cannot serve this endpoint."""


class XSearchClient:
    """Minimal v2 search client with rate-limit and retry handling."""

    def __init__(self, bearer_token: str, min_interval: float, verbose: bool = True):
        self.session = requests.Session()
        self.session.headers.update({
            'Authorization': f'Bearer {bearer_token}',
            'User-Agent': 'ligamx-early-fusion/1.0',
        })
        self.min_interval = min_interval
        self.verbose = verbose
        self._last_request_at = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_at = time.monotonic()

    def _sleep_for_rate_limit(self, response: requests.Response, attempt: int) -> None:
        """Wait out a 429 using the server's own reset hint when present."""
        reset = response.headers.get('x-rate-limit-reset')
        wait = None
        if reset:
            try:
                wait = float(reset) - time.time()
            except ValueError:
                wait = None
        if wait is None or wait <= 0:
            retry_after = response.headers.get('retry-after')
            wait = float(retry_after) if retry_after else min(60.0, 2.0 ** attempt)
        wait = max(1.0, min(wait + 1.0, 15 * 60))
        self.log(f'  rate limited (429); sleeping {wait:.0f}s')
        time.sleep(wait)

    def log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def get(self, url: str, params: dict) -> dict:
        last_error = None
        for attempt in range(MAX_RETRIES):
            self._throttle()
            try:
                response = self.session.get(url, params=params, timeout=30)
            except requests.RequestException as exc:
                # Transient network trouble: back off and retry.
                last_error = exc
                wait = min(60.0, 2.0 ** attempt)
                self.log(f'  network error ({exc.__class__.__name__}); retry in {wait:.0f}s')
                time.sleep(wait)
                continue

            if response.status_code == 200:
                return response.json()
            if response.status_code == 429:
                self._sleep_for_rate_limit(response, attempt)
                continue
            if response.status_code in (500, 502, 503, 504):
                wait = min(60.0, 2.0 ** attempt)
                self.log(f'  server error {response.status_code}; retry in {wait:.0f}s')
                time.sleep(wait)
                continue
            if response.status_code == 401:
                raise SystemExit(
                    'X API returned 401 Unauthorized: X_BEARER_TOKEN is missing, '
                    'expired or malformed.'
                )
            if response.status_code == 403:
                raise AccessLevelError(_error_detail(response))
            # 400 usually means a malformed query or an out-of-range window;
            # surface it as data (the caller records it) rather than crashing.
            raise requests.HTTPError(
                f'{response.status_code}: {_error_detail(response)}', response=response
            )

        raise RateLimitedOut(f'gave up after {MAX_RETRIES} attempts ({last_error})')

    def search(self, url: str, query: str, start_time: str, end_time: str,
               max_posts: int) -> list[dict]:
        """Paginate one window; `start_time`/`end_time` bound it server-side."""
        collected: list[dict] = []
        next_token = None
        while len(collected) < max_posts:
            params = {
                'query': query,
                'start_time': start_time,
                'end_time': end_time,
                'max_results': min(MAX_RESULTS_PER_PAGE, max_posts - len(collected)),
                'tweet.fields': TWEET_FIELDS,
                'sort_order': 'relevancy',
            }
            if params['max_results'] < 10:
                params['max_results'] = 10  # API minimum
            if next_token:
                params['next_token'] = next_token

            payload = self.get(url, params)
            collected.extend(payload.get('data') or [])
            next_token = (payload.get('meta') or {}).get('next_token')
            if not next_token:
                break
        return collected[:max_posts]


def _error_detail(response: requests.Response) -> str:
    try:
        payload = response.json()
    except ValueError:
        return response.text[:300]
    for key in ('detail', 'title', 'error'):
        if key in payload:
            return str(payload[key])
    errors = payload.get('errors')
    if errors:
        return str(errors[0])
    return str(payload)[:300]


def choose_endpoint(window_end: str, mode: str) -> str:
    """`recent` only covers the last 7 days; everything else needs `all`."""
    if mode == 'recent':
        return SEARCH_RECENT_URL
    if mode == 'all':
        return SEARCH_ALL_URL
    cutoff = datetime.now(timezone.utc) - timedelta(days=RECENT_ENDPOINT_DAYS)
    end = datetime.strptime(window_end, '%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=timezone.utc)
    return SEARCH_RECENT_URL if end > cutoff else SEARCH_ALL_URL


# --------------------------------------------------------------------------
# Persistence (append-only, so an interrupted run keeps its progress)
# --------------------------------------------------------------------------

MATCH_CSV_COLUMNS = [
    'match_id', 'kickoff_utc', 'window_start', 'window_end',
    'window_hours_before', 'season', 'round', 'home_team', 'away_team',
    'is_home', 'opponent', 'endpoint', 'status', 'n_posts', 'text',
]


def load_done_match_ids(csv_path: Path) -> set[int]:
    """Match ids already resolved, so --resume can skip them."""
    if not csv_path.exists():
        return set()
    done = set()
    with csv_path.open(newline='', encoding='utf-8') as handle:
        for row in csv.DictReader(handle):
            # Only terminal statuses count as done: transient failures are
            # left to be retried on the next run.
            if row.get('status') in ('ok', 'empty', 'no_archive_access'):
                done.add(int(row['match_id']))
    return done


def append_match_row(csv_path: Path, row: dict) -> None:
    is_new = not csv_path.exists()
    with csv_path.open('a', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=MATCH_CSV_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({key: row.get(key, '') for key in MATCH_CSV_COLUMNS})


def append_posts(jsonl_path: Path, match_id: int, posts: list[dict]) -> None:
    if not posts:
        return
    with jsonl_path.open('a', encoding='utf-8') as handle:
        for post in posts:
            handle.write(json.dumps({'match_id': match_id, **post}, ensure_ascii=False) + '\n')


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run(args: argparse.Namespace) -> int:
    matches = load_team_matches(Path(args.data), args.team)
    windows = build_windows(matches, args.team, WINDOW_START_HOURS_BEFORE)

    # Timestamps are fixed-width RFC 3339, so a lexicographic compare against
    # the day bounds is exact.
    if args.since:
        windows = [w for w in windows if w['kickoff_utc'] >= f'{args.since}T00:00:00Z']
    if args.until:
        windows = [w for w in windows if w['kickoff_utc'] <= f'{args.until}T23:59:59Z']

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.team.lower().replace(' ', '_')
    match_csv = out_dir / f'{slug}_match_text.csv'
    posts_jsonl = out_dir / f'{slug}_posts.jsonl'

    if args.overwrite:
        for path in (match_csv, posts_jsonl):
            path.unlink(missing_ok=True)

    done = load_done_match_ids(match_csv)
    pending = [w for w in windows if w['match_id'] not in done]
    if args.limit:
        pending = pending[:args.limit]

    print(f'{args.team}: {len(windows)} matches in range, '
          f'{len(done)} already extracted, {len(pending)} to process')

    if args.dry_run:
        for window in pending[:args.dry_run_preview]:
            print(f"  match {window['match_id']} "
                  f"{window['home_team']} vs {window['away_team']} "
                  f"kickoff={window['kickoff_utc']} "
                  f"window={window['window_start']} -> {window['window_end']} "
                  f"endpoint={choose_endpoint(window['window_end'], args.endpoint).rsplit('/', 1)[-1]}")
        print(f'Dry run: no API calls made. Would write to {match_csv}')
        return 0

    if not pending:
        print('Nothing to do.')
        return 0

    token = os.environ.get('X_BEARER_TOKEN')
    if not token:
        print('X_BEARER_TOKEN is not set. Export it, or use --dry-run to '
              'inspect the computed windows without calling the API.',
              file=sys.stderr)
        return 2

    client = XSearchClient(token, args.min_interval)
    archive_blocked = False  # flips once a 403 proves the token lacks /all
    counts = {'ok': 0, 'empty': 0, 'error': 0, 'no_archive_access': 0}

    for index, window in enumerate(pending, start=1):
        url = choose_endpoint(window['window_end'], args.endpoint)
        query = build_query(1024 if url == SEARCH_ALL_URL else 512)
        label = (f"[{index}/{len(pending)}] match {window['match_id']} "
                 f"{window['home_team']} vs {window['away_team']} "
                 f"({window['kickoff_utc'][:10]})")

        if archive_blocked and url == SEARCH_ALL_URL:
            # Do not keep spending requests on an endpoint we know is closed.
            print(f'{label}: skipped (full-archive access unavailable)')
            record(match_csv, posts_jsonl, window, url, 'no_archive_access', [])
            counts['no_archive_access'] += 1
            continue

        try:
            raw = client.search(url, query, window['window_start'],
                                window['window_end'], args.max_posts)
        except AccessLevelError as exc:
            if url == SEARCH_ALL_URL:
                archive_blocked = True
                print(f'{label}: 403 from full-archive search ({exc}).\n'
                      '  This token cannot search beyond the last 7 days; the '
                      'remaining historical matches will be recorded as '
                      '"no_archive_access".')
                status = 'no_archive_access'
            else:
                print(f'{label}: 403 ({exc})')
                status = 'error'
            record(match_csv, posts_jsonl, window, url, status, [])
            counts[status] += 1
            continue
        except (requests.HTTPError, RateLimitedOut) as exc:
            print(f'{label}: failed ({exc})')
            record(match_csv, posts_jsonl, window, url, 'error', [])
            counts['error'] += 1
            continue

        posts = dedupe_posts([to_post_record(item) for item in raw])

        # Fallback for old windows: archive coverage of Mexican football media
        # thins out the further back you go, so optionally widen the window
        # (still entirely pre-match) rather than losing the match's text.
        if not posts and args.widen_on_empty:
            wide_start = to_api_timestamp(
                datetime.strptime(window['kickoff_utc'], '%Y-%m-%dT%H:%M:%SZ')
                .replace(tzinfo=timezone.utc)
                - timedelta(hours=WIDENED_START_HOURS_BEFORE)
            )
            try:
                raw = client.search(url, query, wide_start, window['window_end'],
                                    args.max_posts)
            except (requests.HTTPError, RateLimitedOut, AccessLevelError) as exc:
                print(f'{label}: widened retry failed ({exc})')
                raw = []
            if raw:
                window = {**window,
                          'window_start': wide_start,
                          'window_hours_before':
                              f'{WIDENED_START_HOURS_BEFORE}-{WINDOW_END_HOURS_BEFORE}'}
                posts = dedupe_posts([to_post_record(item) for item in raw])

        status = 'ok' if posts else 'empty'
        counts[status] += 1
        print(f'{label}: {len(posts)} posts ({status})')
        record(match_csv, posts_jsonl, window, url, status, posts)

    print('\nDone. ' + ', '.join(f'{key}={value}' for key, value in counts.items()))
    print(f'Per-match text: {match_csv}')
    print(f'Raw posts:      {posts_jsonl}')
    if counts['no_archive_access']:
        print('\nSome matches were unreachable with this token\'s access level. '
              'Full-archive search (/2/tweets/search/all) is required for '
              'windows older than 7 days; re-run with an elevated token to '
              'fill them in (already-extracted matches are skipped).')
    return 0


def record(match_csv: Path, posts_jsonl: Path, window: dict, url: str,
           status: str, posts: list[dict]) -> None:
    """Persist one match immediately, keeping the run crash-safe."""
    append_posts(posts_jsonl, window['match_id'], posts)
    append_match_row(match_csv, {
        **window,
        'endpoint': url.rsplit('/', 1)[-1],
        'status': status,
        'n_posts': len(posts),
        # Newline-free single field: what the RoBERTuito tower will tokenize.
        'text': ' '.join(post['clean_text'] for post in posts),
    })


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('--data', default=str(DATA_PATH),
                        help=f'match dataset CSV (default: {DATA_PATH})')
    parser.add_argument('--team', default=TEAM,
                        help=f'team name as spelled in the dataset (default: {TEAM})')
    parser.add_argument('--out-dir', default=str(OUTPUT_DIR),
                        help=f'output directory (default: {OUTPUT_DIR})')
    parser.add_argument('--endpoint', choices=('auto', 'all', 'recent'), default='auto',
                        help='v2 search endpoint; auto picks recent for the last '
                             '7 days and full-archive otherwise')
    parser.add_argument('--max-posts', type=int, default=100,
                        help='max posts to keep per match (default: 100)')
    parser.add_argument('--limit', type=int, default=0,
                        help='process only the first N pending matches')
    parser.add_argument('--since', help='only matches with kickoff >= this date (YYYY-MM-DD)')
    parser.add_argument('--until', help='only matches with kickoff <= this date (YYYY-MM-DD)')
    parser.add_argument('--min-interval', type=float, default=MIN_REQUEST_INTERVAL_SECONDS,
                        help='minimum seconds between API requests')
    parser.add_argument('--widen-on-empty', action='store_true',
                        help=f'if a window returns nothing, retry with '
                             f'{WIDENED_START_HOURS_BEFORE}h before kickoff')
    parser.add_argument('--overwrite', action='store_true',
                        help='delete existing output and start over')
    parser.add_argument('--dry-run', action='store_true',
                        help='print the computed windows and exit (no API calls)')
    parser.add_argument('--dry-run-preview', type=int, default=10,
                        help='how many windows --dry-run prints (default: 10)')
    return parser.parse_args(argv)


if __name__ == '__main__':
    sys.exit(run(parse_args()))
