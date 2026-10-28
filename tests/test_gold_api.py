"""Synthetic validation of request boundaries and response handling; not live evidence."""
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gold_api_check import fetch_ohlc, last_interval

class GoldAPITests(unittest.TestCase):
    def test_ny_close_both_seasons(self):
        for now, hour in [('2024-07-10T15:00Z', 21), ('2024-12-10T15:00Z', 22)]:
            start, end = last_interval('D1', pd.Timestamp(now))
            self.assertEqual(end.hour, hour)
            self.assertEqual(end.tz_convert('America/New_York').hour, 17)
            self.assertEqual((end - start).total_seconds(), 86400)
            start, end = last_interval('H4', pd.Timestamp(now))
            self.assertEqual(end.tz_convert('America/New_York').hour, 9)
            self.assertEqual((end - start).total_seconds(), 14400)

    def test_m15_closed_interval(self):
        start, end = last_interval('M15', pd.Timestamp('2024-07-10T15:17Z'))
        self.assertEqual(str(end), '2024-07-10 15:15:00+00:00')
        session = Mock()
        session.get.return_value = Mock(status_code=200)
        session.get.return_value.json.return_value = dict(open=2000, high=2002, low=1999, close=2001,
                                                        startTimestamp=int(start.timestamp()), endTimestamp=int(end.timestamp())-1)
        result = fetch_ohlc(session, 'synthetic-key', start, end)
        self.assertEqual(result['close'], 2001)
        self.assertEqual(session.get.call_args.kwargs['params']['endTimestamp'], int(end.timestamp())-1)

    def test_auth_error_does_not_echo_response(self):
        session = Mock()
        session.get.return_value = Mock(status_code=401, text='synthetic-key')
        start, end = last_interval('H1', pd.Timestamp('2024-07-10T15:17Z'))
        with self.assertRaisesRegex(RuntimeError, 'HTTP 401') as cm:
            fetch_ohlc(session, 'synthetic-key', start, end)
        self.assertNotIn('synthetic-key', str(cm.exception))

    def test_provider_must_honor_dates(self):
        session = Mock()
        session.get.return_value = Mock(status_code=200)
        session.get.return_value.json.return_value = dict(open=2000, high=2001, low=1999, close=2000,
                                                        startTimestamp=0, endTimestamp=1)
        start, end = last_interval('D1', pd.Timestamp('2024-07-10T15:17Z'))
        with self.assertRaisesRegex(RuntimeError, 'mismatched'):
            fetch_ohlc(session, 'synthetic-key', start, end)
