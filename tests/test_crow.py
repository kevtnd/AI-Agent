"""Mechanism tests of reconstruction, not proof of EX5 equivalence."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from crow_lab import crow_structure,crow_signals

class CrowTests(unittest.TestCase):
    def test_first_break_bos_then_opposite_choch_and_no_duplicate_break(self):
        b=pd.DataFrame({'high':[101,105,102,106,107,108,109],
          'low':[99,98,99,100,97,96,95],'close':[100,100,100,106,97,96,95]})
        out=crow_structure(b,radius=1)
        self.assertEqual(out.crow_code.tolist(),[0,0,0,1,-2,0,0])
        self.assertEqual(out.crow_trend.tolist(),[0,0,0,1,-1,-1,-1])
    def test_pivot_not_available_before_confirmation(self):
        b=pd.DataFrame({'high':[1,2,5,3,2],'low':[-1,-2,-3,-2,-1],'close':[0]*5})
        out=crow_structure(b,radius=2)
        self.assertTrue(out.crow_upper.iloc[:4].isna().all())
        self.assertEqual(out.crow_upper.iloc[4],5)
    def test_future_extension_does_not_repaint_reconstruction(self):
        rng=np.random.default_rng(25);mid=100+rng.normal(size=200).cumsum()
        b=pd.DataFrame({'high':mid+1,'low':mid-1,'close':mid})
        full=crow_structure(b)
        for n in (20,60,130):pd.testing.assert_frame_equal(crow_structure(b.iloc[:n]),full.iloc[:n])
    def test_wick_alone_does_not_break(self):
        b=pd.DataFrame({'high':[101,105,102,106],'low':[99,98,99,100],'close':[100,100,100,104]})
        self.assertEqual(crow_structure(b,1).crow_code.iloc[-1],0)
    def test_missing_pivot_confirmation_candle_rejects_swing(self):
        b=pd.DataFrame({'high':[1,5,np.nan],'low':[0,-1,np.nan],'close':[.5,2,np.nan]})
        self.assertTrue(crow_structure(b,1).crow_upper.isna().all())
    def test_direct_signal_uses_opposite_active_level_and_rejects_wrong_side(self):
        idx=pd.date_range('2026-01-05',periods=2,freq='5min',tz='UTC')
        b=pd.DataFrame({'crow_code':[2,2],'crow_upper':110.,'crow_lower':[98.,102.],
                        'valid':True,'ema_trend':1,'green':60.,'red':50.},index=idx)
        m=pd.DataFrame({'open':100.},index=idx)
        x=crow_signals(m,b,b,'choch_ema')
        self.assertEqual(len(x),1);self.assertAlmostEqual(x.atr_price.iloc[0],2.2)

if __name__=='__main__':unittest.main()
