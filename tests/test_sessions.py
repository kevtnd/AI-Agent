"""Known timezone boundaries and DST mismatch weeks; synthetic timestamps only."""
import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from sessions import session_features, session_regimes

class SessionTests(unittest.TestCase):
    def test_tokyo_boundary_and_weekend(self):
        data=session_features(pd.to_datetime(['2026-07-10T00:00Z','2026-07-10T09:00Z','2026-07-11T00:00Z']))
        self.assertEqual(list(data.session_asia_tokyo),[1,0,0])
        self.assertEqual(list(data.session_asia_tokyo_first_hour),[1,0,0])
    def test_frankfurt_precedes_london_both_seasons(self):
        data=session_features(pd.to_datetime(['2026-01-12T07:00Z','2026-01-12T08:00Z','2026-07-10T06:00Z','2026-07-10T07:00Z']))
        self.assertEqual(list(data.session_europe_frankfurt),[1,1,1,1])
        self.assertEqual(list(data.session_london),[0,1,0,1])
        self.assertEqual(list(data.session_europe_union),[1,1,1,1])
    def test_us_europe_dst_mismatch_is_not_fixed_utc_offset(self):
        data=session_features(pd.to_datetime(['2026-02-10T12:00Z','2026-03-10T12:00Z','2026-07-10T12:00Z','2026-10-27T12:00Z']))
        self.assertEqual(list(data.session_london),[1,1,1,1])
        self.assertEqual(list(data.session_london_ny_overlap),[0,1,1,1])
    def test_overlaps_and_disjoint_regimes(self):
        data=session_features(pd.date_range('2026-07-10T00:00Z',periods=24,freq='h'))
        labels=session_regimes(data)
        self.assertEqual(int(labels.value_counts().sum()),len(data))
        self.assertEqual(data.loc[pd.Timestamp('2026-07-10T07:00Z'),'session_asia_london_overlap'],1)
        self.assertEqual(data.loc[pd.Timestamp('2026-07-10T12:00Z'),'session_london_ny_overlap'],1)
        self.assertGreater(int(data[['session_asia_tokyo','session_europe_frankfurt','session_london','session_new_york']].sum().sum()),len(data))
    def test_naive_time_rejected_and_prefix_is_causal(self):
        with self.assertRaises(ValueError):
            session_features(pd.date_range('2026-01-01',periods=3,freq='h'))
        index=pd.date_range('2026-03-06',periods=200,freq='h',tz='UTC')
        pd.testing.assert_frame_equal(session_features(index).iloc[:50],session_features(index[:50]))
