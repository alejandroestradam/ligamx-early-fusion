"""Runner: crawl the configured news sites for Club América pre-match
coverage, then assign discovered articles to the target matches' 48h
windows.

Defaults to the recent-seasons subset (2023-2024, ~70 matches), not the
full 350 — a pilot run found that ESPN, Récord, and Fox Sports MX's
Club América archives don't actually have reliable content reaching back
to 2016 despite exposing deep-looking pagination (Récord's tag archive,
verified page by page, only genuinely covers ~Jan 2025 onward; ESPN/Fox
Sports MX depend on sparse Wayback Machine snapshots). Use --full-history
to attempt the full 2016-2024 sweep anyway if a deeper source is found
later; the coverage report will show exactly what's usable either way.

Resumable by construction, without a separate checkpoint file: every HTTP
response is cached to disk keyed by URL (text_extraction/http_cache.py),
and every parsed article is deduped against the on-disk ledger before
being (re-)fetched — so a rerun after an interruption replays already-done
work from disk/the ledger almost instantly and only does new work for
whatever wasn't finished.

Usage:
    python extract_news.py                       # recent-seasons run, all default sites
    python extract_news.py --pilot 10             # restrict to the 10 most recent matches
    python extract_news.py --full-history          # attempt the full 350-match, 2016-2024 sweep
    python extract_news.py --sites espn,record     # restrict which sites run
    python extract_news.py --force-refresh         # bypass the HTTP cache
"""

import argparse
import hashlib
import json
from datetime import datetime, timezone

import pandas as pd

from text_extraction.config import NEWS_ARTICLE_INDEX_PATH, NEWS_DOCUMENTS_PATH
from text_extraction.matches import load_target_matches, recent_seasons_subset
from text_extraction.news_assign import assign_documents_to_matches
from text_extraction.news_base import fetch_and_parse
from text_extraction.news_espn import EspnAdapter
from text_extraction.news_foxsports import FoxSportsAdapter
from text_extraction.news_marca import MarcaAdapter
from text_extraction.news_record import RecordAdapter

ADAPTERS = {
    'espn': EspnAdapter,
    'record': RecordAdapter,
    'foxsports': FoxSportsAdapter,
    'marca': MarcaAdapter,  # not in DEFAULT_SITES — opt-in only, see news_marca.py
}
DEFAULT_SITES = ['espn', 'record', 'foxsports']


def load_ledger() -> dict:
    """URL -> ledger row, for O(1) dedup checks while crawling."""
    if not NEWS_ARTICLE_INDEX_PATH.exists():
        return {}
    ledger = {}
    with open(NEWS_ARTICLE_INDEX_PATH, encoding='utf-8') as f:
        for line in f:
            row = json.loads(line)
            ledger[row['url']] = row
    return ledger


def append_to_ledger(row: dict) -> None:
    NEWS_ARTICLE_INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NEWS_ARTICLE_INDEX_PATH, 'a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')


def crawl_site(site_name: str, earliest_date: datetime, ledger: dict, force_refresh: bool) -> int:
    adapter = ADAPTERS[site_name]()
    new_count = 0
    for url in adapter.iter_candidate_urls(earliest_date):
        if url in ledger and not force_refresh:
            continue
        try:
            article = fetch_and_parse(adapter, url)
        except Exception as exc:  # a single bad page shouldn't abort the whole crawl
            print(f'  [{site_name}] failed to fetch/parse {url}: {exc}')
            continue
        if article is None:
            continue  # not relevant (disambiguation guard) or unparseable

        row = {
            'url': article.url,
            'source': article.source,
            'doc_id': hashlib.sha256(article.url.encode('utf-8')).hexdigest()[:16],
            'published_at': article.published_at.isoformat() if article.published_at else None,
            'collected_at': datetime.now(timezone.utc).isoformat(),
            'author': article.author,
            'title': article.title,
            'text': article.text,
            'html_cache_path': None,
        }
        ledger[url] = row
        append_to_ledger(row)
        new_count += 1
    return new_count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', type=int, default=None, help='restrict to the N most recent matches')
    parser.add_argument('--full-history', action='store_true',
                         help='attempt the full 350-match, 2016-2024 sweep instead of the recent-seasons default')
    parser.add_argument('--seasons', type=int, default=2, help='how many recent calendar years to cover (default)')
    parser.add_argument('--sites', type=str, default=None, help='comma-separated subset of: ' + ','.join(ADAPTERS))
    parser.add_argument('--force-refresh', action='store_true')
    args = parser.parse_args()

    matches_df = load_target_matches()
    if not args.full_history:
        matches_df = recent_seasons_subset(matches_df, n_seasons=args.seasons)
    if args.pilot:
        matches_df = matches_df.sort_values('match_date').tail(args.pilot).reset_index(drop=True)

    sites = args.sites.split(',') if args.sites else DEFAULT_SITES
    unknown = set(sites) - set(ADAPTERS)
    if unknown:
        raise SystemExit(f'Unknown site(s): {unknown}. Choose from {list(ADAPTERS)}')

    earliest_date = matches_df['window_start'].min()
    print(f'Target matches: {len(matches_df)} ({matches_df["match_date"].min().date()} to '
          f'{matches_df["match_date"].max().date()})')
    print(f'Crawling sites: {sites} back to {earliest_date.date()}')

    ledger = load_ledger()
    for site in sites:
        print(f'\n[{site}] crawling...')
        try:
            new_count = crawl_site(site, earliest_date, ledger, args.force_refresh)
            print(f'[{site}] {new_count} new articles added to the ledger')
        except Exception as exc:
            # A whole-site failure (e.g. a network timeout mid-crawl) must
            # not prevent the other sites' already-collected work from
            # reaching the assign+save step below — everything fetched so
            # far is already safe on disk (ledger + HTML cache), and a
            # rerun will resume this site from where it left off.
            print(f'[{site}] crawl failed: {exc}. Continuing with other sites; rerun to retry {site}.')

    print(f'\nLedger now has {len(ledger)} unique articles across all sites.')

    articles_df = pd.DataFrame(list(ledger.values()))
    documents_df = assign_documents_to_matches(articles_df, matches_df)

    NEWS_DOCUMENTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(NEWS_DOCUMENTS_PATH, 'w', encoding='utf-8') as f:
        for row in documents_df.to_dict(orient='records'):
            f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')

    print(f'Assigned {len(documents_df)} (match, article) pairs to {documents_df["match_id"].nunique()} '
          f'distinct matches, saved to {NEWS_DOCUMENTS_PATH}')


if __name__ == '__main__':
    main()
