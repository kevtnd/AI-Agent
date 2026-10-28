"""Synthetic causal mechanism checks, not strategy performance evidence."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from dow_ema_lab import confirmed_swings,rule_bars,signals

class DowTests(unittest.TestCase):
    def test_pivot_available_only_after_two_completed_bars(self):
        b=pd.DataFrame({'high':[1,2,5,3,2,1,2], 'low':[0,1,2,1,0,-1,0]})
        s=confirmed_swings(b)
        self.assertTrue(pd.isna(s.swing_high.iloc[3]))
        self.assertEqual(s.swing_high.iloc[4],5)
    def test_confirmed_swings_do_not_change_when_future_is_appended(self):
        rng=np.random.default_rng(42)
        mid=rng.normal(size=100).cumsum()+100
        b=pd.DataFrame({'high':mid+1,'low':mid-1})
        full=confirmed_swings(b)
        for n in (20,40,80):
            pd.testing.assert_frame_equal(confirmed_swings(b.iloc[:n]),full.iloc[:n])
    def test_equal_highs_are_not_strict_swings(self):
        b=pd.DataFrame({'high':[1,2,5,5,2,1], 'low':[0]*6})
        self.assertTrue(confirmed_swings(b).swing_high.isna().all())
    def test_incomplete_entry_bars_are_not_valid(self):
        idx=pd.date_range('2026-01-05',periods=1000,freq='min',tz='UTC')
        m=pd.DataFrame({'open':100.,'high':101.,'low':99.,'close':100.,'volume':1.},index=idx)
        m=m.drop(idx[500])
        b=rule_bars(m,5)
        self.assertFalse(b.loc[idx[500]+pd.Timedelta(minutes=5),'valid'])
        self.assertTrue(pd.notna(b.ema89.iloc[-1]))
        self.assertTrue(pd.notna(b.green.iloc[-1]))
        prefix=rule_bars(m.iloc[:800],5)
        pd.testing.assert_frame_equal(prefix.iloc[:-1],b.loc[prefix.index].iloc[:-1])
    def test_stop_is_swing_based_and_wrong_side_rejected(self):
        idx=pd.date_range('2026-01-05',periods=2,freq='5min',tz='UTC')
        b=pd.DataFrame({'valid':True,'recent_touch':True,'dow':1,'ema_trend':1,'trigger':1,
                        'swing_low':[98.,102.],'swing_high':105.},index=idx)
        m=pd.DataFrame({'open':100.},index=idx)
        s=signals(m,{5:b},'same',5)
        self.assertEqual(len(s),1)
        self.assertAlmostEqual(s.atr_price.iloc[0],2.2)

if __name__=='__main__':unittest.main()
