"""Offline collector tests. Fixtures are synthetic, never presented as live prices."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from gold_collector import desired_intervals, make_report, plan

class CollectorTests(unittest.TestCase):
    def setUp(self):
        self.now = pd.Timestamp('2026-10-28T15:30Z')
        self.state = {'bars': {tf: {} for tf in ('M15','H1','H4','D1')}}

    def test_plan_honors_budget_and_does_not_repeat(self):
        tasks, windows = plan(self.state, self.now, 8)
        self.assertEqual(len(tasks), 8)
        self.assertEqual(len(set((tf, end) for tf, _, end in tasks)), 8)
        for tf, start, end in tasks:
            self.assertLessEqual(end, self.now)
            self.state['bars'][tf][end.isoformat()] = {'close': 1}
        new, _ = plan(self.state, self.now, 8)
        self.assertFalse(set((tf, end) for tf, _, end in tasks) & set((tf, end) for tf, _, end in new))
        self.assertEqual(plan(self.state, self.now, 0)[0], [])

    def test_sessions_skip_weekend_and_maintenance(self):
        for tf in ('M15', 'H1', 'H4', 'D1'):
            values = desired_intervals(tf, pd.Timestamp('2026-11-02T14:30Z'))
            self.assertEqual(len(values), 60)
            self.assertEqual(len(set(end for _, end in values)), 60)
            if tf == 'D1':
                self.assertTrue(all(end.tz_convert('America/New_York').hour == 17 for _, end in values))
                self.assertTrue(all(end.tz_convert('America/New_York').weekday() < 5 for _, end in values))

    def test_no_tdi_until_contiguous_history_exists(self):
        _, windows = plan(self.state, self.now, 0)
        with tempfile.TemporaryDirectory() as folder, patch('gold_collector.Path', side_effect=lambda p: Path(folder)/p):
            report = make_report(self.state, self.now, windows)
            self.assertFalse(report['tdi_verified'])
            for tf, intervals in windows.items():
                for start, end in intervals:
                    self.state['bars'][tf][end.isoformat()] = dict(open=2000., high=2001., low=1999., close=2000., end_utc=end.isoformat())
            (Path(folder)/'output').mkdir()
            report = make_report(self.state, self.now, windows)
            self.assertTrue(report['tdi_verified'])
            del self.state['bars']['D1'][windows['D1'][3][1].isoformat()]
            report = make_report(self.state, self.now, windows)
            self.assertFalse(report['tdi_verified'])
            self.assertEqual(report['timeframes']['D1']['status'], 'warming_up')
