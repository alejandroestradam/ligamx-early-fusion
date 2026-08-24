"""Marca (marca.com) adapter — disabled by default.

marca.com didn't even respond to a plain robots.txt fetch during planning
(likely bot-protected, e.g. Cloudflare), so it isn't treated as a
reliable automated source. This stub only yields whatever URLs a human
has manually curated into `data/raw_text/marca_manual_urls.txt` (one URL
per line), letting Marca coverage be added opportunistically without
blocking the rest of the pipeline on it.
"""

from datetime import datetime
from typing import Iterator, Optional

from text_extraction.config import MARCA_MANUAL_URLS_PATH
from text_extraction.news_base import Article, extract_generic


class MarcaAdapter:
    source_name = 'marca'

    def iter_candidate_urls(self, earliest_date: datetime) -> Iterator[str]:
        if not MARCA_MANUAL_URLS_PATH.exists():
            return
        for line in MARCA_MANUAL_URLS_PATH.read_text(encoding='utf-8').splitlines():
            url = line.strip()
            if url and not url.startswith('#'):
                yield url

    def parse_article(self, html: str, url: str) -> Optional[Article]:
        return extract_generic(html, url, self.source_name)
