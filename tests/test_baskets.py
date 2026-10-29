import sys,unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from basket_lab import simulate_path

class BasketTests(unittest.TestCase):
    def test_same_minute_tp_sl_loses(self):
        r=simulate_path(np.array([[100,104,98,102]]),[0],1,1,'single',3,0)
        self.assertEqual(r['net_r'],-1);self.assertEqual(r['reason'],'basket_stop')
    def test_hedge_lock_does_not_create_profit_and_pays_twice(self):
        x=np.array([[100,100.1,99.9,100],[100,110,90,100]])
        r=simulate_path(x,[0,-1],1,10,'hedge_unhedge',cost=.5)
        self.assertAlmostEqual(r['net_r'],-.1);self.assertEqual(r['hedge_cycles'],1)
    def test_unhedge_realizes_loss_not_erases_it(self):
        x=np.array([[100,100,100,100],[100,101,100,101],[101,101,101,101]])
        r=simulate_path(x,[0,-1,1],1,10,'hedge_unhedge',cost=0)
        self.assertAlmostEqual(r['net_r'],0)
    def test_pyramid_three_core_legs_max(self):
        x=np.array([[100,100,100,100],[100.5,100.5,100.5,100.5],[101,101,101,101],[102,102,102,102]])
        r=simulate_path(x,[1]*4,1,1,'pyramid',rr=5,cost=0)
        self.assertEqual(r['core_legs'],3);self.assertAlmostEqual(r['peak_gross_units'],1)
    def test_no_add_without_closed_control_confirmation(self):
        x=np.array([[100,100,100,100],[101,101,101,101]])
        r=simulate_path(x,[0,0],1,1,'pyramid',cost=0)
        self.assertEqual(r['core_legs'],1)
    def test_adverse_gap_fills_worse_than_stop(self):
        x=np.array([[100,100,100,100],[98,98,98,98]])
        self.assertEqual(simulate_path(x,[0,0],1,1,'single',cost=0)['net_r'],-2)
    def test_costs_can_stop_tiny_width(self):
        r=simulate_path(np.array([[100,100,100,100]]),[0],1,.2,'single',cost=.5)
        self.assertLessEqual(r['net_r'],-1)

    def test_structure_invalidation_stops_averaging_before_widening(self):
        x=np.array([[100,100,100,100],[99.75,99.75,99.75,99.75],[99.5,99.5,99.5,99.5],[98,98,98,98]])
        r=simulate_path(x,[1]*4,1,1,'average_pullback',cost=0)
        self.assertEqual(r['core_legs'],3)
        self.assertIn(r['reason'],('structure_gap_stop','gap_stop'))
        self.assertLess(r['net_r'],0)
