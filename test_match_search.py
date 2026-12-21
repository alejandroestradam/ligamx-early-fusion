import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

import extract_twitter
from text_extraction import twitter_twitterapiio as collector


def page(ids, cursor=''):
    response = Mock(status_code=200)
    response.json.return_value = {
        'tweets': [{'id': i, 'text': 'Club América', 'createdAt': 'Tue Dec 03 19:00:00 +0000 2024'}
                   for i in ids],
        'has_next_page': bool(cursor), 'next_cursor': cursor,
    }
    return response


class MatchSearchTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.checkpoint = root / 'resume.json'
        self.docs = root / 'posts.jsonl'
        kick = pd.Timestamp('2024-12-04', tz='UTC')
        matches = pd.DataFrame([dict(match_id=42, match_date=kick, home_team='América',
                                     away_team='Cruz Azul', window_start=kick - pd.Timedelta(days=2),
                                     window_end=kick)])
        for context in (
            patch.dict(os.environ, {'TWITTERAPI_IO_API_KEY': 'old', 'BLIPBIRD_API_KEY': 'new'}, clear=True),
            patch.object(extract_twitter, 'load_target_matches', return_value=matches),
            patch.multiple(collector, TWITTER_DOCUMENTS_PATH=self.docs, TWITTER_CACHE_DIR=root,
                           TWITTERAPI_IO_CHECKPOINT_PATH=self.checkpoint),
            patch.object(collector.time, 'sleep'),
        ):
            context.start()
            self.addCleanup(context.stop)
        get = patch.object(collector.requests, 'get')
        self.get = get.start()
        self.addCleanup(get.stop)

    def collect(self, limit=3):
        extract_twitter.main('blipbird', None, 2, True, None, None, request_budget=limit)

    def test_pages_and_top_pass_share_match_ids_and_resume(self):
        self.get.side_effect = [page(['1'], 'next'), page(['1', '2'], 'next'), page(['2', '3'])]
        self.collect()
        self.collect()
        self.assertEqual([json.loads(line)['doc_id'] for line in self.docs.read_text().splitlines()],
                         ['1', '2', '3'])
        calls = self.get.call_args_list
        self.assertEqual([(c.kwargs['params']['queryType'], c.kwargs['params']['cursor']) for c in calls],
                         [('Latest', ''), ('Latest', 'next'), ('Top', '')])
        for call in calls:
            self.assertEqual(call.args[0], 'https://api.blipbird.com/twitter/tweet/advanced_search')
            self.assertEqual(call.kwargs['headers']['X-API-Key'], 'new')
            self.assertFalse(call.kwargs['allow_redirects'])

    def test_window_excludes_post_match_tweets(self):
        late = page(['4'])
        late.json.return_value['tweets'][0]['createdAt'] = 'Wed Dec 04 00:01:00 +0000 2024'
        self.get.side_effect = [late, page(['5'])]
        self.collect()
        self.assertEqual(json.loads(self.docs.read_text())['doc_id'], '5')

    def test_naive_window_stops_before_paying_for_a_page(self):
        matches = extract_twitter.load_target_matches.return_value
        matches['window_start'] = matches.window_start.dt.tz_localize(None)
        with self.assertRaisesRegex(SystemExit, 'timezone-aware'):
            self.collect()
        self.get.assert_not_called()

    def test_retry_counts_towards_cap_without_completing_match(self):
        self.get.return_value = Mock(status_code=503, text='unavailable')
        self.collect(limit=1)
        self.assertEqual(self.get.call_count, 1)
        self.assertFalse(self.checkpoint.exists())
        self.assertFalse(self.docs.exists())

    def test_missing_or_mixed_settings_do_not_spend(self):
        with self.assertRaises(SystemExit):
            self.collect(limit=0)
        with self.assertRaises(SystemExit):
            extract_twitter.main('blipbird', None, 2, True, 300, None, request_budget=1)
        del os.environ['BLIPBIRD_API_KEY']
        with self.assertRaises(SystemExit):
            self.collect()
        self.get.assert_not_called()

    def test_errors_do_not_checkpoint_empty_matches(self):
        for response in (Mock(status_code=302, text='redirect'), page([])):
            response.json.return_value = {'status': 'error'}
            self.get.return_value = response
            with self.assertRaises(SystemExit):
                self.collect()
            self.assertFalse(self.checkpoint.exists())

    def test_legacy_key_is_isolated_and_410_is_terminal(self):
        self.get.return_value = Mock(status_code=410, ok=False, text='service_discontinued')
        with self.assertRaisesRegex(SystemExit, 'discontinued'):
            extract_twitter.main('twitterapi_io', None, 2, True, 300, None)
        self.get.assert_called_once()
        self.assertEqual(self.get.call_args.args[0], collector.API_URL)
        self.assertEqual(self.get.call_args.kwargs['headers']['X-API-Key'], 'old')
        self.assertFalse(self.checkpoint.exists())
