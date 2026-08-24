"""Récord (record.com.mx) adapter — the primary news source: a genuine,
deeply paginated article archive, confirmed live to run 87+ pages deep
under /tema/club-america (redirected from the more guessable /tags/ path).

Article URLs end in a digit run whose first 14 digits are a UTC
YYYYMMDDHHMMSS timestamp — confirmed to match that article's real
`article:published_time` exactly on multiple samples. That's used to skip
fetching individual articles clearly outside the needed date range.

Note: pages mix reverse-chronological content with recently-dated
trending/pinned links, so a page's articles are not purely monotonic by
date — a per-page "stop once this page looks old enough" heuristic was
tried and found unreliable (a live pinned item kept resetting it deep
into the archive). Pagination instead always walks to the natural end of
the archive (no new links found), which is cheap here since Récord's
archive is confirmed to be ~87 pages, not thousands.
"""

import re
from datetime import datetime, timezone
from typing import Iterator, Optional

from text_extraction.http_cache import cached_get
from text_extraction.news_base import Article, extract_generic

BASE_URL = 'https://www.record.com.mx'
ARCHIVE_PATH = '/tema/club-america'
ARTICLE_LINK_PATTERN = re.compile(r'href="(/historia/[a-z0-9-]+?-(\d{17,20}))"')
MAX_PAGES = 500  # safety ceiling well above the confirmed ~87 pages


def _url_date(digits: str) -> Optional[datetime]:
    try:
        return datetime.strptime(digits[:14], '%Y%m%d%H%M%S').replace(tzinfo=timezone.utc)
    except ValueError:
        return None


class RecordAdapter:
    source_name = 'record'

    def iter_candidate_urls(self, earliest_date: datetime) -> Iterator[str]:
        seen = set()
        for page in range(1, MAX_PAGES + 1):
            url = f'{BASE_URL}{ARCHIVE_PATH}' if page == 1 else f'{BASE_URL}{ARCHIVE_PATH}?page={page}'
            html = cached_get(url)
            matches = ARTICLE_LINK_PATTERN.findall(html)
            if not matches:
                break  # past the end of the archive, or a transient render issue

            new_matches = [(path, digits) for path, digits in matches if path not in seen]
            if not new_matches:
                break  # duplicate page content — pagination has looped

            for path, digits in new_matches:
                seen.add(path)
                url_date = _url_date(digits)
                if url_date is not None and url_date < earliest_date:
                    continue  # skip fetching articles clearly outside the needed range
                yield f'{BASE_URL}{path}'

    def parse_article(self, html: str, url: str) -> Optional[Article]:
        return extract_generic(html, url, self.source_name)
