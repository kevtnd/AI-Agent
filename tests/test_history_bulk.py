"""Synthetic one-line CSV test; not historical evidence."""
import io
import sys
import unittest
import zipfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from history_bulk import decode_month

class BulkTests(unittest.TestCase):
    def payload(self,line):
        buffer=io.BytesIO()
        with zipfile.ZipFile(buffer,'w') as z:
            z.writestr('DAT_ASCII_XAUUSD_M1_202607.csv',line)
        return buffer.getvalue()
    def test_fixed_est_not_new_york_dst(self):
        frame=decode_month(self.payload('20260701 120000;2000;2001;1999;2000;0'),2026,7)
        self.assertEqual(frame.index[0].hour,17)
        self.assertEqual(frame.index[0].tz_convert('America/New_York').hour,13)
    def test_identical_duplicates_removed_and_conflicts_quarantined(self):
        rows = ('20260701 120000;2000;2001;1999;2000;0\n'
                '20260701 120000;2000;2001;1999;2000;0\n'
                '20260701 120100;2001;2002;2000;2001;0\n'
                '20260701 120100;2002;2003;2001;2002;0\n'
                '20260701 120200;2003;2004;2002;2003;0')
        frame = decode_month(self.payload(rows), 2026, 7)
        self.assertEqual(len(frame), 2)
        self.assertEqual(frame.attrs['identical_duplicate_rows_removed'], 1)
        self.assertEqual(frame.attrs['conflicting_minutes_quarantined'], 1)
        self.assertNotIn(1, list(frame.index.minute))

    def test_wrong_month_and_bad_ohlc_fail(self):
        with self.assertRaises(ValueError):
            decode_month(self.payload('20260601 120000;2000;2001;1999;2000;0'),2026,7)
        with self.assertRaises(ValueError):
            decode_month(self.payload('20260701 120000;2000;1990;1999;2000;0'),2026,7)
