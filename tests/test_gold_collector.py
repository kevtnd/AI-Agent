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
from gold_collector import desired_intervals, make_report, plan, acquisition_window, acquisition_progress, active_requests, MAX_CALLS, configured_keys, collect_batch, acquisition_stages, key_budgets, assign_keys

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

    def test_two_keys_alternate_and_cursor_survives_restart(self):
        from unittest.mock import Mock
        keys=configured_keys({'GOLD_API_KEY':'fixture-a','GOLD_API_KEY_2':'fixture-b'})
        tasks,_=plan(self.state,self.now,4)
        backend=Mock()
        with patch('gold_collector.fetch_ohlc',return_value={'close':1}), patch('gold_collector.time.sleep'):
            errors,attempts=collect_batch(None,self.state,tasks[:3],keys,backend,self.now)
            self.assertFalse(errors)
            self.assertEqual([x['key_label'] for x in attempts],['GOLD_API_KEY','GOLD_API_KEY_2','GOLD_API_KEY'])
            _,more=collect_batch(None,self.state,tasks[3:],keys,backend,self.now)
            self.assertEqual(more[0]['key_label'],'GOLD_API_KEY_2')
        self.assertEqual(len(configured_keys({'GOLD_API_KEY':'same','GOLD_API_KEY_2':'same'})),1)

    def test_shared_rate_limit_stops_all_keys(self):
        from unittest.mock import Mock
        tasks,_=plan(self.state,self.now,4)
        with patch('gold_collector.fetch_ohlc',side_effect=RuntimeError('Gold-API HTTP 429')), patch('gold_collector.time.sleep'):
            errors,attempts=collect_batch(None,self.state,tasks,[('a','fixture-a'),('b','fixture-b')],Mock(),self.now)
        self.assertEqual(len(attempts),1)
        self.assertEqual(len(errors),1)

    def test_october_priority_and_stage_boundaries(self):
        tasks,_=plan(self.state,self.now,10)
        self.assertEqual([x['name'] for x in acquisition_stages(self.state,self.now)],['october_2026','three_months','six_months'])
        self.assertTrue(all(start>=pd.Timestamp('2026-10-01T00:00Z') for tf,start,end in tasks))
        p=acquisition_progress(self.state,self.now)
        self.assertEqual(p['active_stage'],'october_2026')
        self.assertEqual(p['ath_extension_status'],'pending_verified_ATH_date')

    def test_network_retry_shorter_than_bad_interval_retry(self):
        from unittest.mock import Mock
        tasks,_=plan(self.state,self.now,1)
        with patch('gold_collector.fetch_ohlc',side_effect=RuntimeError('Gold-API network request failed')), patch('gold_collector.time.sleep'):
            collect_batch(None,self.state,tasks,[('a','fixture')],Mock(),self.now)
        when=pd.Timestamp(next(iter(self.state['retry_after'].values())))
        self.assertEqual(when-self.now,pd.Timedelta(minutes=15))

    def test_separate_account_budget_migration_is_conservative(self):
        stamp=self.now.isoformat()
        self.state['requests']=[stamp]*8
        keys=[('a','fixture-a'),('b','fixture-b')]
        report={'requests_reserved':8,'credential_rotation':{'attempts':[
            {'key_label':k,'status':'ok'} for k in ['a','b']*4]}}
        budgets=key_budgets(self.state,keys,self.now,report)
        self.assertEqual(budgets,{'a':6,'b':6})
        assigned=assign_keys(keys,budgets,0,12)
        self.assertEqual(assigned.count('a'),6)
        self.assertEqual(assigned.count('b'),6)
        self.assertEqual(len(assign_keys(keys,{'a':0,'b':3},0,20)),3)

    def test_unknown_legacy_usage_charged_to_both_accounts(self):
        self.state['requests']=[self.now.isoformat()]*8
        self.assertEqual(key_budgets(self.state,[('a','x'),('b','y')],self.now),{'a':2,'b':2})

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
