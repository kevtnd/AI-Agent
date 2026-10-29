import sys,unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from topdown_lab import attach_context,hierarchy_mask,expected_minutes

class TopDownTests(unittest.TestCase):
    def contexts(self):
        ix=pd.DatetimeIndex(['2026-01-05T12:00Z','2026-01-05T13:00Z'])
        return {tf:pd.DataFrame({'regime':[1,-1],'crow_trend':[1,-1],'ema_trend':[1,-1],
                'context_valid':True,'closed_at':ix},index=ix) for tf in ('D1','H4','H1','M30')}
    def test_no_future_context_used(self):
        t=pd.DatetimeIndex(['2026-01-05T12:30Z'])
        a=attach_context(t,self.contexts())
        self.assertTrue(hierarchy_mask(a,1,'strict').iloc[0])
        for tf in ('D1','H4','H1','M30'):self.assertLessEqual(a[tf+'_closed_at'].iloc[0],t[0])
    def test_appending_future_does_not_change_past_context(self):
        times=pd.DatetimeIndex(['2026-01-05T12:30Z'])
        full=self.contexts();short={tf:b.iloc[:1] for tf,b in full.items()}
        pd.testing.assert_frame_equal(attach_context(times,full),attach_context(times,short))
    def test_invalid_latest_bar_does_not_fall_back_to_old_valid(self):
        c=self.contexts();c['H4'].loc[:,'context_valid']=[True,False]
        a=attach_context(pd.DatetimeIndex(['2026-01-05T13:00Z']),c)
        self.assertFalse(hierarchy_mask(a,-1,'strict').iloc[0])
    def test_pullback_mode_allows_middle_ema_retracement_only(self):
        c=self.contexts()
        for tf in ('H1','M30'):c[tf].loc[:,['ema_trend','regime']]=-1
        a=attach_context(pd.DatetimeIndex(['2026-01-05T12:30Z']),c)
        self.assertFalse(hierarchy_mask(a,1,'strict').iloc[0])
        self.assertTrue(hierarchy_mask(a,1,'pullback').iloc[0])
        c['D1'].loc[:,'regime']=-1
        self.assertFalse(hierarchy_mask(attach_context(a.index,c),1,'pullback').iloc[0])
    def test_daily_expected_minutes_account_for_maintenance(self):
        self.assertEqual(expected_minutes(pd.Timestamp('2026-01-06T22:00Z'),'D1'),1380)
        self.assertEqual(expected_minutes(pd.Timestamp('2026-01-06T02:00Z'),'H4'),180)

    def test_bias_context_does_not_require_every_swing_to_align(self):
        c=self.contexts();c['D1'].loc[:,'crow_trend']=-1;c['D1'].loc[:,'regime']=0
        a=attach_context(pd.DatetimeIndex(['2026-01-05T12:30Z']),c)
        self.assertFalse(hierarchy_mask(a,1,'strict').iloc[0])
        self.assertTrue(hierarchy_mask(a,1,'bias_pullback').iloc[0])
