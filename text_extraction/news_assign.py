"""Joins the crawled article ledger to match windows. Pure pandas, no
network calls — so re-running this (e.g. after fixing a parsing bug, or
widening the window) never needs to re-crawl anything.

A single article can legitimately be assigned to more than one match if
two Club América kickoffs are less than 48h apart (e.g. two legs of a
playoff tie), so this is a one-to-many join, not one-to-one.
"""

import pandas as pd


def assign_documents_to_matches(articles_df: pd.DataFrame, matches_df: pd.DataFrame) -> pd.DataFrame:
    """`articles_df` is the crawled ledger (one row per unique article,
    across all sites); `matches_df` is `matches.load_target_matches()`'s
    output. Returns one row per (match, article) pair that falls inside
    that match's 48h pre-kickoff window, in the shared output schema.
    """
    articles = articles_df.dropna(subset=['published_at']).copy()
    articles['published_at'] = pd.to_datetime(articles['published_at'], utc=True)

    rows = []
    for match in matches_df.itertuples():
        in_window = articles[
            (articles['published_at'] >= match.window_start)
            & (articles['published_at'] <= match.window_end)
        ]
        for article in in_window.itertuples():
            rows.append({
                'match_id': match.match_id,
                'match_date': match.match_date,
                'home_team': match.home_team,
                'away_team': match.away_team,
                'source': article.source,
                'doc_type': 'article',
                'doc_id': article.doc_id,
                'url': article.url,
                'published_at': article.published_at,
                'collected_at': article.collected_at,
                'author': article.author,
                'title': article.title,
                'text': article.text,
                'lang': 'es',
                'like_count': None,
                'retweet_count': None,
                'reply_count': None,
                'html_cache_path': article.html_cache_path,
            })

    return pd.DataFrame(rows)
