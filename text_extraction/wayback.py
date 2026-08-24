"""Wayback Machine CDX discovery, shared by adapters whose live site page
has no walkable pagination (confirmed live for both ESPN MX and Fox
Sports MX's Club América team/tag pages — see the plan's verification
notes). Reconstructs a rough article history by fetching a sample of
historical snapshots of one URL and extracting whatever article links
each snapshot's HTML happened to list at that point in time.
"""

import re
import time
from datetime import datetime, timezone
from typing import Iterator

import requests

from text_extraction.config import MAX_RETRIES, USER_AGENT

CDX_ENDPOINT = 'http://web.archive.org/cdx/search/cdx'


def list_snapshots(target_url: str, earliest_date: datetime, limit: int = 500) -> list:
    """Return (timestamp, archived_url) pairs for snapshots of `target_url`
    from `earliest_date` to now, oldest coverage guaranteed by CDX's own
    ordering. A snapshot every few weeks is enough to reconstruct most of
    a "recent articles" widget's history — this is inherently lower-recall
    than a real paginated archive, which is why the coverage report
    measures it per-year instead of assuming completeness.

    Network failures here must not be allowed to propagate and kill an
    entire multi-site crawl (confirmed live: web.archive.org can be slow
    enough to hit a 30s timeout) — retried, and gives up quietly with an
    empty result rather than crashing the caller.
    """
    params = {
        'url': target_url,
        'output': 'json',
        'from': earliest_date.strftime('%Y%m%d'),
        'filter': 'statuscode:200',
        'collapse': 'timestamp:6',  # at most one snapshot per (year, month)
        'limit': limit,
    }
    for attempt in range(MAX_RETRIES):
        try:
            # web.archive.org is confirmed slow and variable (a manual
            # test took ~24s; a 45s timeout was too tight and lost real,
            # in-range data on the pilot run) -- generous since this is a
            # one-time-per-site cost, not a per-page one.
            response = requests.get(CDX_ENDPOINT, params=params, headers={'User-Agent': USER_AGENT}, timeout=90)
            response.raise_for_status()
            rows = response.json()
            if not rows or len(rows) < 2:
                return []
            header, *records = rows
            ts_idx = header.index('timestamp')
            orig_idx = header.index('original')
            return [(r[ts_idx], r[orig_idx]) for r in records]
        except (requests.RequestException, ValueError) as exc:
            print(f'  [wayback] CDX lookup failed for {target_url} (attempt {attempt + 1}/{MAX_RETRIES}): {exc}')
            time.sleep(5 * (attempt + 1))
    print(f'  [wayback] giving up on CDX lookup for {target_url} after {MAX_RETRIES} attempts — '
          'continuing without Wayback-derived history for this site.')
    return []


def snapshot_url(timestamp: str, original_url: str) -> str:
    return f'http://web.archive.org/web/{timestamp}id_/{original_url}'


def extract_links(html: str, link_pattern: str, base_domain: str) -> Iterator[str]:
    """Pull article-like links out of a raw (possibly Wayback-rewritten)
    HTML blob matching `link_pattern`, normalized back to live-site URLs.
    """
    for match in re.finditer(link_pattern, html):
        path = match.group(0)
        path = re.sub(r'^https?://web\.archive\.org/web/\d+(id_)?/', '', path)
        if path.startswith('http'):
            yield path
        else:
            yield f'https://{base_domain}{path if path.startswith("/") else "/" + path}'


def parse_wayback_timestamp(timestamp: str) -> datetime:
    return datetime.strptime(timestamp, '%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
