"""Per-match X (Twitter) search via Bright Data's Web Scraper API, with a
resumable checkpoint loop.

Runs only over the recent-seasons subset (see matches.recent_seasons_subset)
-- historical Twitter search isn't available at any reasonable cost or
reliability. Three free/self-hosted approaches were tried first and each
confirmed broken against X's current anti-bot defenses: twikit and its fork
twifork both fail X's client-transaction signing ("Couldn't get KEY_BYTE
indices" -- X changed its frontend bundle again), and snscrape's hardcoded
GraphQL query-ID hash has been rotated out by X (404). Bright Data is a
paid, browser-farm-backed scraping service: we synchronously scrape a
"discover by profile_url" job per match window, rather than logging into
X ourselves.

Bright Data's X dataset does not support free-text keyword search --
confirmed against the live API, which rejects discover_by=keyword with
"Available types: profile_url, profiles_array" -- so this collects posts
from a curated list of known accounts (TWITTER_PROFILE_URLS) rather than
an open search for mentions. It also has no endpoint for collecting
replies/comments under other accounts' posts; only a reply *count* is
available per post, not reply content.

Two request shapes were tried against the live API before landing on the
one below: the async /trigger endpoint with a bare-list body technically
worked but only returned posts clustered in a shallow window near
end_date, missing most of the requested date range (verified: a 46-day
request returned posts from only 3 of the 46 days). The synchronous
/scrape endpoint with the body shape below -- confirmed via Bright Data's
own dashboard sample request -- genuinely spans the full requested range
(verified: a 14-month request returned posts spread across 10 different
months), though still not exhaustively (an account posting several times
a day yielded only ~22 posts over 14 months) -- expect real but
incomplete coverage, not a hard guarantee every post in a window is
captured.

Failure handling mirrors the same design used for news collection and the
earlier twikit-based version: transient failures (rate limit, 5xx, network
drop) get exponential backoff and retry; a non-retryable failure (bad API
key, malformed request) stops the whole run immediately rather than
burning API calls retrying the same broken request across every match; a
circuit breaker stops the run after too many unclassified per-match
failures instead of silently producing an empty result set.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta, timezone

import requests

from text_extraction.checkpoint import load_checkpoint, save_checkpoint
from text_extraction.config import (
    BRIGHT_DATA_DATASET_ID,
    BRIGHT_DATA_REQUEST_TIMEOUT_SECONDS,
    CONSECUTIVE_FAILURE_LIMIT,
    TWITTER_CACHE_DIR,
    TWITTER_CHECKPOINT_PATH,
    TWITTER_DOCUMENTS_PATH,
    TWITTER_PROFILE_URLS,
)

API_BASE = 'https://api.brightdata.com/datasets/v3'
MAX_BACKOFF_ATTEMPTS = 4
BACKOFF_BASE_SECONDS = 30


class BrightDataConfigError(RuntimeError):
    """Non-retryable failure (bad API key, malformed request, failed job)
    -- retrying the same request won't help, so this should stop the run.
    """


class BrightDataTransientError(RuntimeError):
    """Retryable failure: rate limit, server error, timeout, network drop."""


def _headers(api_key: str) -> dict:
    return {'Authorization': f'Bearer {api_key}', 'Content-Type': 'application/json'}


def _request(method: str, url: str, api_key: str, **kwargs):
    timeout = kwargs.pop('timeout', 30)
    try:
        resp = requests.request(method, url, headers=_headers(api_key), timeout=timeout, **kwargs)
    except requests.exceptions.RequestException as exc:
        raise BrightDataTransientError(str(exc)) from exc
    if resp.status_code == 429 or resp.status_code >= 500:
        raise BrightDataTransientError(f'{resp.status_code}: {resp.text[:300]}')
    if not resp.ok:
        raise BrightDataConfigError(f'{resp.status_code}: {resp.text[:500]}')
    return resp


def _scrape(api_key: str, profile_url: str, start_date: str, end_date: str) -> list:
    """Synchronously collect posts from `profile_url` within the date
    range. Response is newline-delimited JSON, not a single JSON array;
    an empty/failed window comes back as one line with an 'error' key
    instead of post fields, which gets filtered out here.
    """
    resp = _request(
        'POST', f'{API_BASE}/scrape', api_key,
        params={
            'dataset_id': BRIGHT_DATA_DATASET_ID,
            'notify': 'false',
            'include_errors': 'true',
            'type': 'discover_new',
            'discover_by': 'profile_url',
        },
        json={'input': [{'url': profile_url, 'start_date': start_date, 'end_date': end_date}], 'limit_per_input': None},
        timeout=BRIGHT_DATA_REQUEST_TIMEOUT_SECONDS,
    )
    records = []
    for line in resp.text.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return [r for r in records if 'error' not in r]


def _parse_published_at(record: dict):
    raw = record.get('date_posted') or record.get('date') or record.get('created_at')
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace('Z', '+00:00'))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _record_to_row(record: dict, match) -> dict | None:
    published_at = _parse_published_at(record)
    if published_at is None or not (match.window_start <= published_at <= match.window_end):
        return None
    doc_id = record.get('id') or record.get('post_id') or record.get('url')
    if not doc_id:
        return None
    return {
        'match_id': match.match_id,
        'match_date': match.match_date.isoformat(),
        'home_team': match.home_team,
        'away_team': match.away_team,
        'source': 'twitter',
        'doc_type': 'tweet',
        'doc_id': str(doc_id),
        'url': record.get('url'),
        'published_at': published_at.isoformat(),
        'collected_at': datetime.now(timezone.utc).isoformat(),
        'author': record.get('user_posted') or record.get('name'),
        'title': '',
        'text': record.get('description') or record.get('text') or '',
        'lang': record.get('language'),
        'like_count': record.get('likes'),
        'retweet_count': record.get('reposts'),
        'reply_count': record.get('replies'),
        'html_cache_path': None,
    }


def collect_for_match(api_key: str, match, profile_urls=TWITTER_PROFILE_URLS) -> list:
    """Run one discovery job per monitored account for `match`'s window,
    return normalized rows already trimmed to the real 48h window.

    Caches raw Bright Data records to disk before filtering/transformation,
    so a later schema change can re-derive rows without re-paying for a
    fresh job.
    """
    since = match.window_start.strftime('%Y-%m-%d')
    until = (match.window_end + timedelta(days=1)).strftime('%Y-%m-%d')

    raw_records = []
    for profile_url in profile_urls:
        raw_records.extend(_scrape(api_key, profile_url, since, until))

    cache_path = TWITTER_CACHE_DIR / f'{match.match_id}.json'
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(raw_records, ensure_ascii=False, indent=2), encoding='utf-8')

    rows, seen_ids = [], set()
    for record in raw_records:
        row = _record_to_row(record, match)
        if row is None or row['doc_id'] in seen_ids:
            continue
        seen_ids.add(row['doc_id'])
        rows.append(row)
    return rows


def run_collection(api_key: str, matches_df) -> None:
    checkpoint = load_checkpoint(TWITTER_CHECKPOINT_PATH, {
        'processed_match_ids': [], 'failed_match_ids': [], 'consecutive_failures': 0,
    })
    processed = set(checkpoint['processed_match_ids'])

    TWITTER_DOCUMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)

    for match in matches_df.itertuples():
        if match.match_id in processed:
            continue

        for attempt in range(MAX_BACKOFF_ATTEMPTS):
            try:
                rows = collect_for_match(api_key, match)
                break
            except BrightDataTransientError as exc:
                wait = BACKOFF_BASE_SECONDS * (2 ** attempt)
                print(f'  transient failure on match {match.match_id} ({exc}), retrying in {wait}s '
                      f'(attempt {attempt + 1}/{MAX_BACKOFF_ATTEMPTS})')
                time.sleep(wait)
        else:
            print(f'  giving up on match {match.match_id} after {MAX_BACKOFF_ATTEMPTS} retries')
            checkpoint['failed_match_ids'].append(match.match_id)
            checkpoint['consecutive_failures'] += 1
            save_checkpoint(TWITTER_CHECKPOINT_PATH, checkpoint)
            if checkpoint['consecutive_failures'] >= CONSECUTIVE_FAILURE_LIMIT:
                raise RuntimeError(
                    f'{CONSECUTIVE_FAILURE_LIMIT} consecutive failures -- stopping rather than '
                    'silently producing an empty run. Check connectivity and re-run.'
                )
            continue

        with open(TWITTER_DOCUMENTS_PATH, 'a', encoding='utf-8') as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')

        checkpoint['consecutive_failures'] = 0
        checkpoint['processed_match_ids'].append(match.match_id)
        save_checkpoint(TWITTER_CHECKPOINT_PATH, checkpoint)
        print(f'  match {match.match_id} ({match.match_date.date()}): {len(rows)} tweets')
