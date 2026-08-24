"""ESPN MX adapter. Confirmed live: the team page itself (espn.com.mx/
futbol/equipo/_/id/227/america) is a thin "recent news" widget with no
pagination — it cannot be walked back to 2016 directly. Historical reach
instead comes from Wayback Machine snapshots of that same page (confirmed
available back to 2016-03, roughly monthly-to-weekly cadence), each of
which lists whatever ~10 articles were "recent" at that point in time.
This is structurally lower-recall than Récord's real archive — the
coverage report measures that rather than assuming it.
"""

import re
from datetime import datetime, timezone
from typing import Iterator, Optional

from text_extraction.http_cache import cached_get
from text_extraction.news_base import Article, extract_generic
from text_extraction.wayback import list_snapshots, snapshot_url

TEAM_PAGE = 'www.espn.com.mx/futbol/equipo/_/id/227/america'
LIVE_URL = f'https://{TEAM_PAGE}'
ARTICLE_LINK_PATTERN = re.compile(r'/futbol/nota/_/id/(\d+)/([a-z0-9-]+)')


def _extract_article_urls(html: str) -> Iterator[str]:
    seen_ids = set()
    for match in ARTICLE_LINK_PATTERN.finditer(html):
        note_id, slug = match.groups()
        if note_id in seen_ids:
            continue
        seen_ids.add(note_id)
        yield f'https://www.espn.com.mx/futbol/nota/_/id/{note_id}/{slug}'


class EspnAdapter:
    source_name = 'espn'

    def iter_candidate_urls(self, earliest_date: datetime) -> Iterator[str]:
        seen = set()

        # 1. Always crawl the live page for whatever's currently recent.
        live_html = cached_get(LIVE_URL)
        for url in _extract_article_urls(live_html):
            if url not in seen:
                seen.add(url)
                yield url

        # 2. Walk Wayback snapshots for historical reach.
        for timestamp, original_url in list_snapshots(TEAM_PAGE, earliest_date):
            snap_html = cached_get(snapshot_url(timestamp, original_url))
            for url in _extract_article_urls(snap_html):
                if url not in seen:
                    seen.add(url)
                    yield url

    def parse_article(self, html: str, url: str) -> Optional[Article]:
        return extract_generic(html, url, self.source_name)
