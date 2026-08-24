"""Shared article representation and per-site adapter interface.

Each site adapter only needs to implement discovery (finding candidate
article URLs) and a Club América / Liga MX relevance guard; the generic
title/body/author/date extraction is delegated to trafilatura so three
different site layouts don't need three hand-written HTML parsers.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterator, Optional, Protocol

import trafilatura
from dateutil import parser as dateutil_parser

from text_extraction.config import DISAMBIGUATION_EXCLUDE, DISAMBIGUATION_GUARDS
from text_extraction.http_cache import cached_get


@dataclass
class Article:
    url: str
    published_at: Optional[datetime]
    title: str
    author: Optional[str]
    text: str
    source: str


class NewsAdapter(Protocol):
    source_name: str

    def iter_candidate_urls(self, earliest_date: datetime) -> Iterator[str]:
        """Yield article URLs for this site's Club América coverage,
        newest-first, stopping once clearly past `earliest_date`."""

    def parse_article(self, html: str, url: str) -> Optional[Article]:
        """Parse one cached article page, or None if it's not a genuine
        Club América / Liga MX article (paywall stub, video-only page, or
        a same-name club like América de Cali)."""


def is_relevant(text: str) -> bool:
    """Guard against same-name clubs (e.g. América de Cali, confirmed to
    appear in live ESPN search results alongside Club América) slipping
    through as false positives.
    """
    if not text:
        return False
    lowered = text.lower()
    if any(exclude.lower() in lowered for exclude in DISAMBIGUATION_EXCLUDE):
        return False
    return any(guard.lower() in lowered for guard in DISAMBIGUATION_GUARDS)


def extract_generic(html: str, url: str, source: str) -> Optional[Article]:
    """Generic trafilatura-based extraction shared by every adapter's
    `parse_article`. Adapters may still override this (e.g. Fox Sports MX
    reads its date straight from the URL instead of the page body).
    """
    extracted = trafilatura.extract(
        html, url=url, output_format='json',
        with_metadata=True, include_comments=False,
    )
    if not extracted:
        return None

    import json
    data = json.loads(extracted)
    text = data.get('text') or ''
    title = data.get('title') or ''

    if not is_relevant(f'{title} {text}'):
        return None

    published_at = None
    raw_date = data.get('date')
    if raw_date:
        try:
            published_at = dateutil_parser.parse(raw_date)
            if published_at.tzinfo is None:
                published_at = published_at.replace(tzinfo=timezone.utc)
        except (ValueError, OverflowError):
            published_at = None

    return Article(
        url=url,
        published_at=published_at,
        title=title,
        author=data.get('author'),
        text=text,
        source=source,
    )


def fetch_and_parse(adapter: 'NewsAdapter', url: str) -> Optional[Article]:
    """Fetch (via the shared HTTP cache) and parse one URL with `adapter`."""
    html = cached_get(url)
    return adapter.parse_article(html, url)
