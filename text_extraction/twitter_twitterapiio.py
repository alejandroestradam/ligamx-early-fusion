"""Per-match X (Twitter) keyword search via a compatible advanced
search endpoint, with a resumable checkpoint loop.

Unlike Bright Data's X dataset (see twitter_collector.py), twitterapi.io
supported genuine keyword + date-range search (X's own since:/until:
operators), not just discovery from a curated account list -- confirmed
directly against the live API (2026-08-23). The since:/until: bounds are
loose in practice (a request bounded to a specific day still returned
tweets from days outside it), so results are never trusted as
pre-filtered -- every tweet is re-checked against the match's real 48h
window client-side before being kept.

Hybrid per-match strategy:
1. "Latest" pass (chronological, up to LATEST_MAX_PAGES): "Club América"
   is high-volume enough that reaching a specific historical 48h window
   can take 10-15+ pages of newer, out-of-window content first (verified
   directly). Results come back newest-first, so pagination stops as soon
   as a tweet older than the window start is seen.
2. "Top" pass (engagement-sorted, up to TOP_MAX_PAGES), only if pass 1
   found fewer than TOP_SUPPLEMENT_THRESHOLD tweets: "Top" is NOT
   chronologically ordered (verified: dates jump around across pages), so
   the early-stop trick doesn't apply -- it's a small fixed-budget
   supplement to cheaply fill gaps, not a full sweep. It also skews toward
   viral/high-engagement content rather than representative discourse, so
   it's deliberately secondary to "Latest", not a replacement for it.

A credit/time budget (see run_collection) stops the whole run cleanly --
checkpoint saved, no crash -- before ever exceeding what's actually been
paid for, rather than hitting a real 402 mid-match.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import requests

from text_extraction.checkpoint import load_checkpoint, save_checkpoint
from text_extraction.config import (
    CONSECUTIVE_FAILURE_LIMIT,
    TWITTER_CACHE_DIR,
    TWITTER_DOCUMENTS_PATH,
    TWITTERAPI_IO_CHECKPOINT_PATH,
    TWITTERAPI_IO_QUERY_TERMS,
)
from text_extraction.news_base import is_relevant

API_URL = 'https://api.twitterapi.io/twitter/tweet/advanced_search'
BLIPBIRD_URL = 'https://api.blipbird.com/twitter/tweet/advanced_search'
LATEST_MAX_PAGES = 15
TOP_MAX_PAGES = 4
TOP_SUPPLEMENT_THRESHOLD = 15  # run the Top pass only if Latest found fewer rows than this
CREDITS_PER_PAGE = 300  # observed flat cost per call regardless of tweets returned

MAX_BACKOFF_ATTEMPTS = 4
BACKOFF_BASE_SECONDS = 30
REQUEST_TIMEOUT_SECONDS = 30
MAX_PAGE_RETRIES = 3  # retries for a single page, so a transient error doesn't re-walk already-fetched pages

# The free tier enforces 1 request/5s specifically on this endpoint
# (confirmed via a live 429: "For free-tier users, the QPS limit is one
# request every 5 seconds."). On a paid tier, 8 back-to-back requests at
# this pace hit zero 429s -- real latency (~1.6-2.2s/call) ended up being
# the actual bottleneck, not this interval.
MIN_REQUEST_INTERVAL_SECONDS = 0.5
_last_request_time = [0.0]

_budget = {'credits_used': 0, 'credit_budget': None, 'start_time': None, 'time_budget_seconds': None}


class TwitterApiIoConfigError(RuntimeError):
    """Non-retryable failure (bad API key, malformed request) -- retrying
    the same request won't help, so this should stop the run.
    """


class TwitterApiIoTransientError(RuntimeError):
    """Retryable failure: rate limit, server error, timeout, network drop."""


class BudgetExhausted(RuntimeError):
    """Raised to stop the whole run cleanly once the credit or time budget
    would be exceeded -- checked before spending, not after overspending.
    """


def _check_budget() -> None:
    if _budget['credit_budget'] is not None:
        if _budget['credits_used'] + CREDITS_PER_PAGE > _budget['credit_budget']:
            raise BudgetExhausted(
                f'next page would exceed the credit budget ({_budget["credits_used"]}/'
                f'{_budget["credit_budget"]} used)'
            )
    if _budget['time_budget_seconds'] is not None:
        elapsed = time.monotonic() - _budget['start_time']
        if elapsed > _budget['time_budget_seconds']:
            raise BudgetExhausted(f'time budget exceeded ({elapsed:.0f}s / {_budget["time_budget_seconds"]}s)')


def _rate_limit() -> None:
    elapsed = time.monotonic() - _last_request_time[0]
    remaining = MIN_REQUEST_INTERVAL_SECONDS - elapsed
    if remaining > 0:
        time.sleep(remaining)
    _last_request_time[0] = time.monotonic()


def _search_page(api_key: str, query: str, cursor: str, query_type: str, source: str) -> dict:
    _check_budget()
    if source == 'blipbird':
        if not _budget.get('request_budget') or _budget['requests_used'] >= _budget['request_budget']:
            raise BudgetExhausted('Blipbird request limit reached')
        _budget['requests_used'] += 1
    _rate_limit()
    try:
        resp = requests.get(
            BLIPBIRD_URL if source == 'blipbird' else API_URL,
            allow_redirects=False,
            params={'query': query, 'queryType': query_type, 'cursor': cursor},
            headers={'X-API-Key': api_key},
            timeout=REQUEST_TIMEOUT_SECONDS,
        )
    except requests.exceptions.RequestException as exc:
        raise TwitterApiIoTransientError(str(exc)) from exc
    if resp.status_code == 429 or resp.status_code >= 500:
        raise TwitterApiIoTransientError(f'{resp.status_code}: {resp.text[:300]}')
    if resp.status_code == 410 and source == 'twitterapi_io':
        raise TwitterApiIoConfigError('TwitterAPI.io was discontinued on 2026-12-19 (HTTP 410).')
    if resp.status_code != 200:
        raise TwitterApiIoConfigError(f'{resp.status_code}: {resp.text[:500]}')
    try:
        data = resp.json()
    except ValueError as exc:
        raise TwitterApiIoConfigError('Invalid search response.') from exc
    if not isinstance(data, dict) or data.get('status') == 'error' or not isinstance(data.get('tweets'), list):
        raise TwitterApiIoConfigError('Search returned an error or an invalid tweets page.')
    if source == 'twitterapi_io':
        _budget['credits_used'] += CREDITS_PER_PAGE
    return data


def _parse_created_at(raw):
    if not raw:
        return None
    try:
        dt = datetime.strptime(raw, '%a %b %d %H:%M:%S %z %Y')
    except ValueError:
        return None
    return dt.astimezone(timezone.utc)


def _tweet_to_row(tweet: dict, match) -> dict | None:
    published_at = _parse_created_at(tweet.get('createdAt'))
    if published_at is None or not (match.window_start <= published_at <= match.window_end):
        return None
    tweet_id = tweet.get('id')
    text = tweet.get('text') or ''
    if not tweet_id or not is_relevant(text):
        return None
    author = tweet.get('author') or {}
    return {
        'match_id': match.match_id,
        'match_date': match.match_date.isoformat(),
        'home_team': match.home_team,
        'away_team': match.away_team,
        'source': 'twitter',
        'doc_type': 'tweet',
        'doc_id': str(tweet_id),
        'url': tweet.get('url'),
        'published_at': published_at.isoformat(),
        'collected_at': datetime.now(timezone.utc).isoformat(),
        'author': author.get('userName') or author.get('name'),
        'title': '',
        'text': text,
        'lang': tweet.get('lang'),
        'like_count': tweet.get('likeCount'),
        'retweet_count': tweet.get('retweetCount'),
        'reply_count': tweet.get('replyCount'),
        'html_cache_path': None,
    }


def _paginate(api_key: str, query: str, match, max_pages: int, query_type: str,
              chronological_stop: bool, seen_ids: set, source: str) -> tuple:
    """Page through one query, up to max_pages. Returns (raw_tweets, accepted_rows).

    chronological_stop only makes sense for queryType='Latest' (newest
    first) -- 'Top' is engagement-sorted, so a page there is only skipped
    when it stops yielding new tweets at all, not by date.
    """
    raw_tweets, rows = [], []
    cursor = ''
    raw_ids_seen = set()
    cursors = set()
    for page_num in range(max_pages):
        for page_attempt in range(MAX_PAGE_RETRIES):
            try:
                data = _search_page(api_key, query, cursor, query_type, source)
                break
            except TwitterApiIoTransientError as exc:
                wait = 5 * (2 ** page_attempt)
                print(f'    [{query_type}] page {page_num} transient failure ({exc}), retrying in {wait}s '
                      f'(attempt {page_attempt + 1}/{MAX_PAGE_RETRIES})', flush=True)
                time.sleep(wait)
        else:
            raise TwitterApiIoTransientError(f'page {page_num} failed after {MAX_PAGE_RETRIES} retries')

        tweets = data.get('tweets', [])
        raw_tweets.extend(tweets)

        new_raw_ids = {t.get('id') for t in tweets if t.get('id')} - raw_ids_seen
        print(f'    [{query_type}] page {page_num}: {len(tweets)} tweets ({len(new_raw_ids)} new), '
              f'has_next_page={data.get("has_next_page")}', flush=True)

        stop_paginating = not new_raw_ids  # a page with no new tweets means the API stopped making progress
        for tweet in tweets:
            raw_ids_seen.add(tweet.get('id'))
            if chronological_stop:
                published_at = _parse_created_at(tweet.get('createdAt'))
                if published_at is not None and published_at < match.window_start:
                    stop_paginating = True
            row = _tweet_to_row(tweet, match)
            if row is not None and row['doc_id'] not in seen_ids:
                seen_ids.add(row['doc_id'])
                rows.append(row)

        next_cursor = data.get('next_cursor')
        if stop_paginating or not data.get('has_next_page') or not next_cursor or next_cursor in cursors:
            break
        cursors.add(next_cursor)
        cursor = next_cursor

    return raw_tweets, rows


def collect_for_match(api_key: str, match, query_terms=TWITTERAPI_IO_QUERY_TERMS,
                       use_top_supplement: bool = True, *, source: str = 'twitterapi_io') -> list:
    """Search each query term within `match`'s window, return normalized
    rows already trimmed to the real 48h window.

    Caches raw API pages to disk before filtering/transformation, so a
    later schema change can re-derive rows without re-paying for a fresh
    search.
    """
    since = match.window_start.strftime('%Y-%m-%d')
    until = (match.window_end + timedelta(days=1)).strftime('%Y-%m-%d')

    raw_tweets, rows, seen_ids = [], [], set()
    for term in query_terms:
        query = f'"{term}" since:{since} until:{until}'

        latest_raw, latest_rows = _paginate(
            api_key, query, match, LATEST_MAX_PAGES, 'Latest', chronological_stop=True, seen_ids=seen_ids, source=source,
        )
        raw_tweets.extend(latest_raw)
        rows.extend(latest_rows)

        if use_top_supplement and len(rows) < TOP_SUPPLEMENT_THRESHOLD:
            top_raw, top_rows = _paginate(
                api_key, query, match, TOP_MAX_PAGES, 'Top', chronological_stop=False, seen_ids=seen_ids, source=source,
            )
            raw_tweets.extend(top_raw)
            rows.extend(top_rows)

    suffix = 'blipbird' if source == 'blipbird' else 'twitterapiio'
    cache_path = TWITTER_CACHE_DIR / f'{match.match_id}_{suffix}.json'
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(raw_tweets, ensure_ascii=False, indent=2), encoding='utf-8')

    return rows


def run_collection(api_key: str, matches_df, credit_budget: int = None, time_budget_seconds: float = None,
                   *, source: str = 'twitterapi_io', request_budget: int | None = None) -> None:
    if source not in ('twitterapi_io', 'blipbird'):
        raise ValueError('Unknown search source')
    if source == 'blipbird' and (credit_budget is not None or not request_budget or request_budget < 1):
        raise ValueError('Blipbird requires a positive request budget and no legacy credit budget')
    _budget.update(requests_used=0, request_budget=request_budget)

    def usage():
        if source == 'blipbird':
            return f'{_budget["requests_used"]}/{request_budget} search requests'
        return f'{_budget["credits_used"]} credits used'

    _budget['credit_budget'] = credit_budget
    _budget['time_budget_seconds'] = time_budget_seconds
    _budget['start_time'] = time.monotonic()
    _budget['credits_used'] = 0

    checkpoint = load_checkpoint(TWITTERAPI_IO_CHECKPOINT_PATH, {
        'processed_match_ids': [], 'failed_match_ids': [], 'consecutive_failures': 0,
    })
    processed = set(checkpoint['processed_match_ids'])

    TWITTER_DOCUMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    stopped_early = False
    for match in matches_df.itertuples():
        if match.match_id in processed:
            continue
        if source == 'blipbird' and match.window_start.tzinfo is None:
            raise TwitterApiIoConfigError('Use timezone-aware match dates to compare with UTC post times.')

        try:
            for attempt in range(MAX_BACKOFF_ATTEMPTS):
                try:
                    rows = collect_for_match(api_key, match, source=source)
                    break
                except TwitterApiIoTransientError as exc:
                    wait = BACKOFF_BASE_SECONDS * (2 ** attempt)
                    print(f'  transient failure on match {match.match_id} ({exc}), retrying in {wait}s '
                          f'(attempt {attempt + 1}/{MAX_BACKOFF_ATTEMPTS})', flush=True)
                    time.sleep(wait)
            else:
                print(f'  giving up on match {match.match_id} after {MAX_BACKOFF_ATTEMPTS} retries', flush=True)
                checkpoint['failed_match_ids'].append(match.match_id)
                checkpoint['consecutive_failures'] += 1
                save_checkpoint(TWITTERAPI_IO_CHECKPOINT_PATH, checkpoint)
                if checkpoint['consecutive_failures'] >= CONSECUTIVE_FAILURE_LIMIT:
                    raise RuntimeError(
                        f'{CONSECUTIVE_FAILURE_LIMIT} consecutive failures -- stopping rather than '
                        'silently producing an empty run. Check connectivity and re-run.'
                    )
                continue
        except BudgetExhausted as exc:
            print(f'\nBudget exhausted ({exc}) -- stopping cleanly.', flush=True)
            stopped_early = True
            break

        with open(TWITTER_DOCUMENTS_PATH, 'a', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')

        checkpoint['consecutive_failures'] = 0
        checkpoint['processed_match_ids'].append(match.match_id)
        save_checkpoint(TWITTERAPI_IO_CHECKPOINT_PATH, checkpoint)
        elapsed = time.monotonic() - _budget['start_time']
        print(f'  match {match.match_id} ({match.match_date.date()}): {len(rows)} tweets '
              f'[{usage()}, elapsed: {elapsed:.0f}s]', flush=True)

    total_elapsed = time.monotonic() - _budget['start_time']
    print(f'\n{"Stopped early" if stopped_early else "Finished"}: '
          f'{len(checkpoint["processed_match_ids"])} matches processed, '
          f'{usage()}, {total_elapsed:.0f}s elapsed.', flush=True)
