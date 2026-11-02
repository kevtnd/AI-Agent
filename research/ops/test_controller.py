import unittest
from datetime import datetime
from controller import decision, market_open
class Tests(unittest.TestCase):
    def setUp(self): self.now = datetime.fromisoformat('2026-11-02T10:00:00+00:00').timestamp()
    def test_running_and_cooldown_prevent_duplicate(self):
        self.assertEqual(decision('gold',{},[{'status':'queued'}],{},self.now),'wait_active_run')
        self.assertEqual(decision('tms',{},[],{'last_dispatch_epoch':self.now-60},self.now),'wait_recovery_cooldown')
    def test_source_block_is_respected(self):
        self.assertEqual(decision('tms',{'host_retry_epoch':self.now+60},[],{},self.now),'respect_source_cooldown')
    def test_old_snapshot_dispatches_existing_only(self):
        self.assertEqual(decision('gold',{'generated_at_utc':'2026-11-02T06:00:00Z'},[],{},self.now),'dispatch_existing_collector')
    def test_weekend_and_dst(self):
        self.assertFalse(market_open(datetime.fromisoformat('2026-11-01T20:00:00Z').timestamp()))
        self.assertTrue(market_open(datetime.fromisoformat('2026-11-01T23:00:00Z').timestamp()))
    def test_incomplete_snapshot_never_calls_complete(self):
        self.assertEqual(decision('tms',{'parsed_pages_total':4575,'target_pages':8217,'at':'2026-11-02T09:00:00Z'},[],{},self.now),'healthy_wait_schedule')
if __name__ == '__main__': unittest.main()
