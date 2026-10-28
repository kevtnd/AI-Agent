"""Synthetic execution-path tests; no live fills or returns claimed."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sniping_lab import label_events,choose_nonoverlapping,trade_metrics,split_events

class SnipingTests(unittest.TestCase):
    def setup_prices(self,rows,index=None):
        if index is None:index=pd.date_range('2026-01-05T12:00Z',periods=len(rows),freq='min')
        m1=pd.DataFrame(rows,columns=['open','high','low','close'],index=index)
        x=pd.DataFrame({'atr_price':[4.],'feature':[1.]},index=index[:1])
        return m1,x
    def test_tp_before_later_stop_and_short_loses(self):
        m1,x=self.setup_prices([(100,100.5,99.5,100),(100,103.5,99.5,103),(103,103.5,98,99)])
        events=label_events(m1,x,.25,3.,horizon=3)
        long=events[events.side==1].iloc[0];short=events[events.side==-1].iloc[0]
        self.assertEqual(long.gross_r,3.)
        self.assertEqual(long.tp_before_sl,1)
        self.assertEqual(short.gross_r,-1.)
    def test_same_minute_tie_is_conservative_loss(self):
        m1,x=self.setup_prices([(100,104,98,100),(100,100,100,100)])
        events=label_events(m1,x,.25,3.,horizon=2)
        row=events[events.side==1].iloc[0]
        self.assertTrue(row.ambiguous_minute)
        self.assertEqual(row.gross_r,-1.)
    def test_gapped_stop_fills_worse_and_missing_minutes_excluded(self):
        m1,x=self.setup_prices([(100,100.5,99.5,100),(98,98.5,97.5,98),(98,98.5,97.5,98)])
        events=label_events(m1,x,.25,3.,horizon=3)
        self.assertEqual(events[events.side==1].iloc[0].gross_r,-2.)
        m1.index=pd.to_datetime(['2026-01-05T12:00Z','2026-01-05T12:02Z','2026-01-05T12:03Z'])
        self.assertTrue(label_events(m1,x,.25,3.,horizon=3).empty)
    def test_selection_uses_probability_not_future_return_and_no_overlap(self):
        times=pd.to_datetime(['2026-01-05T12:00Z','2026-01-05T12:00Z','2026-01-05T12:01Z','2026-01-05T12:03Z'])
        events=pd.DataFrame({'entry_utc':times,'exit_utc':times+pd.Timedelta(minutes=2),
                            'side':[1,-1,1,1],'gross_r':[-1.,8.,8.,3.]})
        selected=choose_nonoverlapping(events,np.array([.7,.6,.9,.8]),.5)
        self.assertEqual(list(selected.index),[0,3])
    def test_costs_in_price_units_reduce_realized_r(self):
        trades=pd.DataFrame({'gross_r':[3.,-1.],'stop_distance_price':[1.,1.],
                             'tp_before_sl':[1,0],'ambiguous_minute':[False,False],'timed_out':[False,False]})
        metrics=trade_metrics(trades,.5)
        self.assertAlmostEqual(metrics['expectancy_r'],.5)
        self.assertAlmostEqual(metrics['max_drawdown_r'],1.5)
    def test_temporal_split_keeps_sides_together_and_purges_labels(self):
        times=pd.date_range('2026-01-01',periods=100,freq='h',tz='UTC').repeat(2)
        data=pd.DataFrame({'entry_utc':times,'label_end':times+pd.Timedelta(minutes=60),'side':[1,-1]*100})
        fitting,cal,val,test=split_events(data)
        for a,b in ((fitting,cal),(cal,val),(val,test)):
            self.assertTrue((a.label_end < b.entry_utc.min()).all())
            self.assertFalse(set(a.entry_utc)&set(b.entry_utc))
        self.assertTrue((test.groupby('entry_utc').size()==2).all())
