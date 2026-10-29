import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import numpy as np
import pandas as pd
from emmanuel_mtf_lab import indicators,attach_context,macro_indicators

class EmmanuelMechanisms(unittest.TestCase):
    def fixture(self):
        idx=pd.date_range('2025-01-01',periods=140,freq='5min',tz='UTC');v=100+np.arange(140)*.1+np.sin(np.arange(140))
        return pd.DataFrame({'open':v-.1,'high':v+.5,'low':v-.5,'close':v,'green':50+np.sin(np.arange(140)),'red':np.full(140,50.),'valid':True,'ema_trend':1},index=idx)
    def test_future_mutation_does_not_change_past_indicators(self):
        b=self.fixture();before=indicators(b);b.loc[b.index[100]:,['open','high','low','close','green']]+=100
        pd.testing.assert_frame_equal(before.iloc[:100],indicators(b).iloc[:100])
    def test_context_is_backward_and_expires(self):
        c=indicators(self.fixture()).iloc[[50]]
        idx=pd.DatetimeIndex([c.index[0]-pd.Timedelta(minutes=1),c.index[0],c.index[0]+pd.Timedelta(minutes=11)])
        x=attach_context(pd.DataFrame(index=idx),c,5)
        self.assertTrue(pd.isna(x.iloc[0].tf5_context_close));self.assertEqual(x.iloc[1].tf5_context_close,c.index[0]);self.assertTrue(pd.isna(x.iloc[2].tf5_context_close))
    def test_slope_units_and_cross(self):
        b=self.fixture();b.loc[b.index[-2]:,'green']=[49.,52.];x=indicators(b)
        self.assertEqual(x.slope.iloc[-1],3.);self.assertEqual(x.cross.iloc[-1],1)
    def test_flat_stochastic_is_unavailable(self):
        b=self.fixture();b[['open','high','low','close']]=100.;x=indicators(b)
        self.assertFalse(x.ready.any());self.assertFalse(np.isinf(x.k).any())
    def test_macro_closures_do_not_destroy_observed_bar_warmup(self):
        b=self.fixture();b['quality']=True;b['context_valid']=True
        b.loc[b.index[::10],'quality']=False
        x=macro_indicators(b)
        self.assertTrue(x.ready.iloc[-1]);self.assertFalse(x.ready.iloc[-10])
        self.assertFalse(x.loc[~b.quality,'ready'].any())
    def test_sr_does_not_include_current_extreme(self):
        b=self.fixture();x=indicators(b);b.loc[b.index[-1],'low']=-999
        self.assertEqual(x.support.iloc[-1],indicators(b).support.iloc[-1])
if __name__=='__main__':unittest.main()
