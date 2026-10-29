import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import unittest
import numpy as np
from shared_stop_lab import simulate_shared,USD_PER_PRICE_LOT

class SharedStopMechanisms(unittest.TestCase):
    def test_same_absolute_stop_add_and_fees(self):
        p=[[100,101,99,100],[95,96,94,95],[94,95,89,90]]
        r=simulate_shared(p,[0,1,0],1,10,add_lot=.03)
        self.assertEqual(r['core_legs'],2);self.assertEqual(r['shared_stop'],90.)
        self.assertAlmostEqual(r['fees_usd'],1.44)
        self.assertAlmostEqual(r['pnl_usd'],-42.97846153846154)
        self.assertTrue(all(e['shared_stop']==90 for e in r['events']))
    def test_short_symmetry(self):
        p=np.array([[100,101,99,100],[95,96,94,95],[94,95,89,90.]])
        mirrored=np.column_stack([200-p[:,0],200-p[:,2],200-p[:,1],200-p[:,3]])
        a=simulate_shared(p,[0,1,0],1,10,add_lot=.02)
        b=simulate_shared(mirrored,[0,-1,0],-1,10,add_lot=.02)
        self.assertAlmostEqual(a['pnl_usd'],b['pnl_usd']);self.assertEqual(b['shared_stop'],110.)
    def test_no_signal_no_add(self):
        r=simulate_shared([[100,101,99,100],[94,95,93,94]],[0,0],1,10,add_lot=.03)
        self.assertEqual(r['core_legs'],1)
    def test_max_one_add(self):
        r=simulate_shared([[100,101,99,100],[95,96,94,95],[94,95,93,94]],[0,1,1],1,10,add_lot=.03)
        self.assertEqual(r['core_legs'],2)
    def test_gap_beyond_stop_blocks_add(self):
        r=simulate_shared([[100,101,99,100],[80,81,79,80]],[0,1],1,10,add_lot=.03)
        self.assertEqual(r['core_legs'],1);self.assertEqual(r['reason'],'structure_gap')
        self.assertGreater(-r['pnl_usd'],r['planned_loss_cap_usd'])
    def test_hedge_roundtrips_and_cycle_cap(self):
        p=[[100,100.1,99.9,100]]*7
        r=simulate_shared(p,[-1,1,-1,1,-1,1,-1],1,10,hedge_lot=.06)
        self.assertEqual(r['hedge_cycles'],2);self.assertAlmostEqual(r['fees_usd'],3.60)
        self.assertLessEqual(r['peak_gross_lots'],.12)
    def test_hedge_preserves_structure_stop(self):
        r=simulate_shared([[100,101,99,100],[99,100,89,90]],[-1,0],1,10,hedge_lot=.03)
        self.assertEqual(r['reason'],'shared_structure_stop')
    def test_matched_risk_matches_single_budget(self):
        p=[[100,101,99,100],[95,96,94,95]]
        a=simulate_shared(p,[0,1],1,10)
        b=simulate_shared(p,[0,1],1,10,add_lot=.03,risk_matched=True)
        self.assertAlmostEqual(a['planned_loss_cap_usd'],b['planned_loss_cap_usd']);self.assertLess(b['initial_lots'],.03)
    def test_stop_wins_tp_tie(self):
        r=simulate_shared([[100,130,89,100]],[0],1,10,rr=2.)
        self.assertLess(r['pnl_usd'],0)
    def test_reject_wide_or_unbounded_lots(self):
        with self.assertRaises(ValueError):simulate_shared([[100,101,99,100]],[0],1,11)
        with self.assertRaises(ValueError):simulate_shared([[100,101,99,100]],[0],1,10,hedge_lot=.12)
if __name__=='__main__':unittest.main()
