"""Cached, rate-limited HTTP GET for the news adapters.

Every response is written to disk keyed by a hash of its URL, so re-running
a crawl never re-fetches a page it already has, and a later change to the
parsing logic can re-extract from cache without hitting the network again.
"""

import hashlib
import random
import time

import requests

from text_extraction.config import (
    BACKOFF_BASE_SECONDS,
    HTML_CACHE_DIR,
    MAX_RETRIES,
    REQUEST_DELAY_RANGE,
    USER_AGENT,
)

_session = requests.Session()
_session.headers.update({'User-Agent': USER_AGENT})


def _cache_path(url: str):
    digest = hashlib.sha256(url.encode('utf-8')).hexdigest()
    return HTML_CACHE_DIR / f'{digest}.html'


def cached_get(url: str, force_refresh: bool = False) -> str:
    """Return the response body for `url`, using the on-disk cache unless
    `force_refresh` is set. Applies a polite randomized delay and retries
    with exponential backoff on rate limiting / transient errors.
    """
    cache_path = _cache_path(url)
    if cache_path.exists() and not force_refresh:
        return cache_path.read_text(encoding='utf-8')

    last_error = None
    for attempt in range(MAX_RETRIES):
        time.sleep(random.uniform(*REQUEST_DELAY_RANGE))
        try:
            response = _session.get(url, timeout=20)
            if response.status_code == 429:
                retry_after = int(response.headers.get('Retry-After', BACKOFF_BASE_SECONDS * (attempt + 1)))
                time.sleep(retry_after)
                continue
            response.raise_for_status()
            text = response.text
            HTML_CACHE_DIR.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(text, encoding='utf-8')
            return text
        except requests.RequestException as exc:
            last_error = exc
            time.sleep(BACKOFF_BASE_SECONDS * (attempt + 1))

    raise RuntimeError(f'Failed to fetch {url} after {MAX_RETRIES} attempts') from last_error


def cache_path_for(url: str) -> str:
    """Public accessor so callers can record where a URL's cached body
    lives (the output schema's `html_cache_path` column) without reaching
    into this module's private naming scheme.
    """
    return str(_cache_path(url))
