"""Shared paths and constants for the text-extraction pipeline."""

from pathlib import Path

TEAM = 'Club America'
WINDOW_HOURS = 48
RECENT_SEASONS = 2  # calendar years, e.g. 2023-2024

FEATURES_PATH = Path('data/processed/liga_mx_features.csv')

RAW_TEXT_DIR = Path('data/raw_text')
HTML_CACHE_DIR = RAW_TEXT_DIR / 'html_cache'
TWITTER_CACHE_DIR = RAW_TEXT_DIR / 'twitter_cache'
NEWS_ARTICLE_INDEX_PATH = RAW_TEXT_DIR / 'news_article_index.jsonl'
NEWS_DOCUMENTS_PATH = RAW_TEXT_DIR / 'news_documents.jsonl'
TWITTER_DOCUMENTS_PATH = RAW_TEXT_DIR / 'twitter_documents.jsonl'
NEWS_CHECKPOINT_PATH = RAW_TEXT_DIR / 'news_checkpoint.json'
TWITTER_CHECKPOINT_PATH = RAW_TEXT_DIR / 'twitter_checkpoint.json'
TWITTERAPI_IO_CHECKPOINT_PATH = RAW_TEXT_DIR / 'twitterapiio_checkpoint.json'
COVERAGE_REPORT_PATH = RAW_TEXT_DIR / 'coverage_report.csv'
MARCA_MANUAL_URLS_PATH = RAW_TEXT_DIR / 'marca_manual_urls.txt'

# Bright Data Web Scraper API (text_extraction/twitter_collector.py). Free/
# self-hosted scraping (twikit, its fork twifork, snscrape) was tried first
# and confirmed broken against X's current anti-bot defenses -- see README.
BRIGHT_DATA_DATASET_ID = 'gd_lwxkxvnf1cynvib9co'  # X (Twitter) Posts dataset
BRIGHT_DATA_REQUEST_TIMEOUT_SECONDS = 180  # /scrape is synchronous and can run long on wide date ranges

# Entity aliases: many surface strings for the same team, used both to build
# search/query terms and to sanity-check that a parsed document is really
# about this club (not e.g. América de Cali, a same-name Colombian club
# confirmed to show up in ESPN search results for "América").
TEAM_ALIASES = ['Club América', 'América', 'Águilas', 'Club America']
DISAMBIGUATION_GUARDS = ['Liga MX', 'Águilas', 'Club América']
DISAMBIGUATION_EXCLUDE = ['América de Cali', 'América de Quito']

# Bright Data's X dataset only supports discovery by known account (no
# free-text keyword search, confirmed against the live API -- see README),
# so this is a curated account list rather than an open search. Starting
# with just the official club account.
TWITTER_PROFILE_URLS = ['https://x.com/ClubAmerica']

# twitterapi.io (text_extraction/twitter_twitterapiio.py) supports genuine
# keyword + since:/until: search, confirmed against the live API -- unlike
# Bright Data's X dataset, which only supports account-based discovery.
TWITTERAPI_IO_QUERY_TERMS = ['Club América']

USER_AGENT = (
    'Mozilla/5.0 (compatible; ligamx-thesis-research-bot/1.0; '
    'academic data collection for a Masters thesis)'
)
REQUEST_DELAY_RANGE = (1.5, 3.5)  # seconds, randomized between requests
MAX_RETRIES = 3
BACKOFF_BASE_SECONDS = 5

CONSECUTIVE_FAILURE_LIMIT = 5  # circuit breaker for the Twitter collector
