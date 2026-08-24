"""Fox Sports MX adapter. Confirmed live: the tag page (foxsports.com.mx/
tags/club-america/) only ever serves ~20 recent articles with no working
pagination (?page=N is silently ignored). Historical reach comes from
Wayback snapshots of the same page, but its Wayback coverage only starts
around 2023-11 — meaningfully thinner than ESPN's (back to 2016), which
the coverage report will surface rather than paper over.

Article URLs embed their publish date directly (/YYYY/MM/DD/slug/), which
is used as the authoritative published_at instead of relying on
trafilatura's page-body date guessing.
"""

import re
from datetime import datetime, timezone
from typing import Iterator, Optional

from text_extraction.http_cache import cached_get
from text_extraction.news_base import Article, extract_generic
from text_extraction.wayback import list_snapshots, snapshot_url

TAG_PAGE = 'www.foxsports.com.mx/tags/club-america/'
LIVE_URL = f'https://{TAG_PAGE}'
ARTICLE_LINK_PATTERN = re.compile(r'/(20\d{2})/(\d{2})/(\d{2})/([a-z0-9-]+)/')


def _extract_article_urls(html: str) -> Iterator[tuple]:
    seen_slugs = set()
    for match in ARTICLE_LINK_PATTERN.finditer(html):
        year, month, day, slug = match.groups()
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)
        url = f'https://www.foxsports.com.mx/{year}/{month}/{day}/{slug}/'
        try:
            url_date = datetime(int(year), int(month), int(day), tzinfo=timezone.utc)
        except ValueError:
            continue
        yield url, url_date


class FoxSportsAdapter:
    source_name = 'foxsports'

    def iter_candidate_urls(self, earliest_date: datetime) -> Iterator[str]:
        seen = set()

        live_html = cached_get(LIVE_URL)
        for url, url_date in _extract_article_urls(live_html):
            if url not in seen and url_date >= earliest_date:
                seen.add(url)
                yield url

        for timestamp, original_url in list_snapshots(TAG_PAGE, earliest_date):
            snap_html = cached_get(snapshot_url(timestamp, original_url))
            for url, url_date in _extract_article_urls(snap_html):
                if url not in seen and url_date >= earliest_date:
                    seen.add(url)
                    yield url

    def parse_article(self, html: str, url: str) -> Optional[Article]:
        article = extract_generic(html, url, self.source_name)
        if article is None:
            return None
        match = ARTICLE_LINK_PATTERN.search(url)
        if match:
            year, month, day, _ = match.groups()
            try:
                article.published_at = datetime(int(year), int(month), int(day), tzinfo=timezone.utc)
            except ValueError:
                pass
        return article
