"""Synthetic test fixtures verify mechanics only, never live performance."""
import copy
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from gold_collector import initialize_history, history_progress, history_intervals
from training import build_features, chronological_splits, fit_and_evaluate, run_training


class TrainingTests(unittest.TestCase):
    def test_fixed_year_and_no_training_on_sparse_real_state(self):
        state = {'bars':{tf:{} for tf in ('M15','H1','H4','D1')}}
        initialize_history(state, pd.Timestamp('2026-10-28T15:00Z'))
        original = dict(state['history_window'])
        initialize_history(state, pd.Timestamp('2026-11-30T15:00Z'))
        self.assertEqual(state['history_window'], original)
        self.assertEqual(original['start_utc'], '2025-10-28T15:00:00+00:00')
        progress = history_progress(state)
        report, model = run_training(state, progress)
        self.assertIsNone(model)
        self.assertFalse(report['model_trained'])
        self.assertGreater(progress['frames']['H1']['expected'], 5000)

    def test_label_boundaries_purged(self):
        idx = pd.date_range('2024-01-01', periods=100, freq='h', tz='UTC')
        data = pd.DataFrame({'label_end':idx + pd.Timedelta(hours=1)}, index=idx)
        train, val, test = chronological_splits(data)
        self.assertTrue((train.label_end < val.index[0]).all())
        self.assertTrue((val.label_end < test.index[0]).all())
        self.assertFalse(set(train.index) & set(test.index))

    def test_fit_does_not_learn_scaling_from_holdout(self):
        idx = pd.date_range('2025-01-01', periods=700, freq='h', tz='UTC')
        data = pd.DataFrame({'f':np.sin(np.arange(700)/5), 'target':np.arange(700)%2,
                             'label_end':idx+pd.Timedelta(hours=1)}, index=idx)
        metrics, model = fit_and_evaluate(data, ['f'])
        self.assertEqual(metrics['status'], 'trained_research_candidate')
        train, _, _ = chronological_splits(data)
        self.assertAlmostEqual(model['mean'][0], train.f.mean())
        data.loc[data.index[560:], 'f'] = 1e9
        _, changed = fit_and_evaluate(data, ['f'])
        self.assertEqual(model['mean'], changed['mean'])
        self.assertEqual(model['coef'], changed['coef'])
        self.assertFalse(model['production_inference_enabled'])

    def test_higher_timeframe_features_cannot_see_future(self):
        state={'bars':{tf:{} for tf in ('M15','H1','H4','D1')}}
        initialize_history(state,pd.Timestamp('2026-10-28T15:00Z'))
        for tf in ('H1','H4','D1'):
            for i,(start,end) in enumerate(reversed(history_intervals(tf,state['history_window']))):
                close=2000+np.sin(i/5)*10+i*.01
                state['bars'][tf][end.isoformat()]=dict(open=close,high=close+1,low=close-1,close=close,end_utc=end.isoformat())
        before, features=build_features(state,state['history_window'])
        cutoff=pd.Timestamp('2026-07-01T00:00Z')
        for key,bar in state['bars']['D1'].items():
            if pd.Timestamp(key)>cutoff:
                for k in ('open','high','low','close'):bar[k]+=10000
        after,_=build_features(state,state['history_window'])
        pd.testing.assert_frame_equal(before.loc[:cutoff,features],after.loc[:cutoff,features])
        self.assertIn('month_ny_sin',features)
        self.assertIn('dst_ny',features)
        self.assertTrue((before.label_end > before.index).all())
        self.assertNotIn('forward_return', features)
        self.assertNotIn('target', features)

if __name__=='__main__':unittest.main()
