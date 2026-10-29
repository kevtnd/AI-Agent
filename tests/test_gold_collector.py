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
from gold_collector import desired_intervals, make_report, plan, acquisition_window, acquisition_progress, active_requests, MAX_CALLS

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

    def test_acquisition_start_fixed_and_end_advances_without_deleting_bars(self):
        old_bars = copy.deepcopy(self.state['bars'])
        a = dict(acquisition_window(self.state, self.now))
        self.assertEqual(a['start_utc'], '2026-04-28T15:00:00+00:00')
        b = acquisition_window(self.state, self.now+pd.Timedelta(days=40))
        self.assertEqual(a['start_utc'], b['start_utc'])
        self.assertGreater(b['end_utc'], a['end_utc'])
        self.assertEqual(old_bars, self.state['bars'])

    def test_backfill_enabled_without_environment_and_not_starved(self):
        tasks, windows = plan(self.state, self.now, 10)
        self.assertEqual(len(tasks), 10)
        self.assertTrue(any(end not in [x[1] for x in windows[tf][:4 if tf=='M15' else 1]]
                            for tf, start, end in tasks))
        self.assertEqual(MAX_CALLS, 10)
        for tf, start, end in tasks:
            self.assertGreaterEqual(start, pd.Timestamp(self.state['acquisition_window']['start_utc']))
            self.assertLessEqual(end, self.now)

    def test_rolling_quota_includes_reservations_and_future_clock_skew(self):
        self.state['requests'] = [(self.now-pd.Timedelta(seconds=s)).isoformat()
                                  for s in (3606,3604,30,0,-10)]
        self.assertEqual(len(active_requests(self.state,self.now)),4)

    def test_failed_interval_cooldown_does_not_erase_missing_count(self):
        tasks,_ = plan(self.state,self.now,10)
        tf,_,end = tasks[0]
        self.state['retry_after']={tf+':'+end.isoformat():(self.now+pd.Timedelta(hours=24)).isoformat()}
        other,_=plan(self.state,self.now,10)
        self.assertNotIn((tf,end),[(t,e) for t,s,e in other])
        progress=acquisition_progress(self.state,self.now)
        self.assertEqual(progress['frames'][tf]['collected'],0)
        self.assertGreater(progress['frames'][tf]['missing'],0)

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
