"""Synthetic unit fixtures only; no backtest or live price claims."""
import datetime as dt
import lzma
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from agent import decode_bi5, download_day, ny_close_bars, tdi, wilder_rsi
from cloud_run import build_report, closed_bars, send_telegram


def prices(index):
    return pd.DataFrame({'open': 2000., 'high': 2001., 'low': 1999., 'close': 2000.,
                         'volume': 1., 'spread': np.nan}, index=index)


class RegressionTests(unittest.TestCase):
    def test_dst_both_seasons_and_h4_boundaries(self):
        index = pd.to_datetime(['2024-03-08T21:59Z', '2024-03-11T20:59Z',
                                '2024-11-01T20:59Z', '2024-11-04T21:59Z'])
        for tf in ('H4', 'D1'):
            ends = ny_close_bars(prices(index), tf).index
            self.assertEqual(list(ends.hour), [22, 21, 21, 22])
            self.assertTrue(all(ends.tz_convert('America/New_York').hour == 17))
        index = pd.date_range('2024-07-01T21:00Z', periods=24, freq='h')
        ends = ny_close_bars(prices(index), 'H4').index.tz_convert('America/New_York')
        self.assertEqual(list(ends.hour), [21, 1, 5, 9, 13, 17])

    def test_intraday_repeated_hour_stays_separate(self):
        index = pd.to_datetime(['2024-11-03T05:15Z', '2024-11-03T06:15Z'])
        self.assertEqual(len(ny_close_bars(prices(index), 'H1')), 2)

    def test_unfinished_bar_excluded(self):
        index = pd.date_range('2024-07-01T12:00Z', periods=20, freq='min')
        bars = closed_bars(prices(index), 'M15', pd.Timestamp('2024-07-01T12:20Z'))
        self.assertEqual(len(bars), 1)
        self.assertEqual(bars.iloc[-1].m1_count, 15)

    def test_partial_bar_flagged(self):
        frame = prices(pd.date_range('2024-07-01T12:00Z', periods=5, freq='min'))
        bars = closed_bars(frame, 'M15', pd.Timestamp('2024-07-01T12:20Z'))
        self.assertFalse(bars.iloc[-1].quality_ok)

    def test_wilder_seed_and_recursion(self):
        rsi = wilder_rsi(pd.Series([1., 2., 3., 2., 4.]), period=3)
        self.assertAlmostEqual(rsi.iloc[3], 100 * 2 / 3)
        self.assertAlmostEqual(rsi.iloc[4], 100 * 10 / 12)
        self.assertTrue((wilder_rsi(pd.Series([5.] * 30)).dropna() == 50).all())

    def test_tdi_is_causal_and_bands_defined(self):
        data = pd.DataFrame({'close': 2000 + np.sin(np.arange(100))})
        full = tdi(data)
        pd.testing.assert_frame_equal(full.iloc[:60], tdi(data.iloc[:60]))
        self.assertTrue(np.isfinite(full.iloc[-1][['yellow', 'band_lower', 'band_upper']].astype(float)).all())
        self.assertTrue((full.signal.iloc[:20] == 'WAIT').all())

    def test_invalid_records_rejected(self):
        for seconds, vol in ((1, 1.), (86400, 1.), (0, float('nan')), (0, -1.)):
            raw = struct.pack('>IIIIIf', seconds, 2000, 2000, 1999, 2001, vol)
            with self.assertRaises(ValueError):
                decode_bi5(lzma.compress(raw), dt.date(2024, 1, 1))

    def test_today_cache_refetched(self):
        day = dt.datetime.now(dt.timezone.utc).date()
        raw = lzma.compress(struct.pack('>IIIIIf', 0, 2000000, 2000000, 1999000, 2001000, 1.))
        session = Mock()
        session.get.return_value = Mock(status_code=200, content=raw)
        with tempfile.TemporaryDirectory() as cache:
            download_day('XAUUSD', day, 'BID', cache, session=session)
            download_day('XAUUSD', day, 'BID', cache, session=session)
        self.assertEqual(session.get.call_count, 2)

    def test_provider_503_error_is_not_misreported_as_429(self):
        session = Mock()
        session.get.return_value = Mock(status_code=503)
        with tempfile.TemporaryDirectory() as cache, patch('agent.time.sleep'):
            with self.assertRaisesRegex(RuntimeError, 'Dukascopy HTTP 503 after 2 attempts'):
                download_day('XAUUSD', dt.date(2024, 1, 1), 'BID', cache, session=session, attempts=2)
        self.assertEqual(session.get.call_count, 2)

    def test_stale_data_rejected(self):
        frame = prices(pd.date_range('2024-07-01T12:00Z', periods=2, freq='min'))
        with self.assertRaisesRegex(RuntimeError, 'Stale'):
            build_report(frame, pd.Timestamp('2024-07-02T12:00Z'))

    def test_telegram_secret_not_in_error(self):
        with patch('cloud_run.requests.post', side_effect=requests.ConnectionError('https://api.telegram.org/botSECRET/sendMessage')):
            with self.assertRaises(RuntimeError) as raised:
                send_telegram('test', 'SECRET', '123')
        self.assertNotIn('SECRET', str(raised.exception))
        self.assertTrue(raised.exception.__suppress_context__)
        self.assertEqual(send_telegram('test', None, None), 'not_configured')
        with self.assertRaises(RuntimeError):
            send_telegram('test', 'SECRET', None)


if __name__ == '__main__':
    unittest.main()
