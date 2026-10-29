"""Synthetic causality/execution mechanism tests, never strategy evidence."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from smc_lab import setup_features,zone_retests,candidates
from dow_ema_lab import rule_bars

class SMCTests(unittest.TestCase):
    def zone_bars(self):
        idx=pd.date_range('2026-01-05',periods=6,freq='5min',tz='UTC')
        b=pd.DataFrame({'open':[99,100,103,103,103,103], 'high':[100,104,105,105,105,105],
          'low':[98,99,102,101,101,101], 'close':[99,103,104,104,104,104],
          'valid':True,'fvg_up':[False,False,True,False,False,False],'fvg_down':False,
          'recent_chain_up':True,'recent_chain_down':False,'chain_up':False,'chain_down':False},index=idx)
        return b
    def test_fvg_not_tradable_on_creation_and_first_retest_only(self):
        b=self.zone_bars();x=zone_retests(b)
        self.assertEqual(list(x.index),[b.index[3]])
        self.assertAlmostEqual(x.stop_price.iloc[0],99.8)
    def test_wick_invalidation_wins_over_rejection(self):
        b=self.zone_bars();b.loc[b.index[3],'low']=99
        self.assertTrue(zone_retests(b).empty)
    def test_missing_bar_clears_zone(self):
        b=self.zone_bars();b.loc[b.index[3],'close']=np.nan
        self.assertTrue(zone_retests(b).empty)
    def test_zone_results_are_prefix_invariant(self):
        b=self.zone_bars();pd.testing.assert_frame_equal(zone_retests(b.iloc[:4]),zone_retests(b))
    def test_sweep_must_precede_bos(self):
        idx=pd.RangeIndex(30)
        b=pd.DataFrame({'open':100.,'high':101.,'low':99.,'close':100.,'swing_high':101.,'swing_low':99.},index=idx)
        b.loc[25,['high','close']]=[103.,102.]
        self.assertFalse(setup_features(b).chain_up.iloc[25])
        b.loc[23,['low','close']]=[98.,100.]
        self.assertTrue(setup_features(b).chain_up.iloc[25])
    def test_complete_pipeline_features_do_not_repaint(self):
        rng=np.random.default_rng(7);idx=pd.date_range('2026-01-05',periods=1500,freq='min',tz='UTC')
        c=100+rng.normal(0,.1,len(idx)).cumsum()
        m=pd.DataFrame({'open':c,'close':c,'high':c+.15,'low':c-.15,'volume':1},index=idx)
        full=setup_features(rule_bars(m,5));prefix=setup_features(rule_bars(m.iloc[:1200],5))
        pd.testing.assert_frame_equal(prefix.iloc[:-1],full.loc[prefix.index].iloc[:-1])

if __name__=='__main__':unittest.main()
