"""Synthetic one-line CSV test; not historical evidence."""
import io
import sys
import unittest
import zipfile
import tempfile
import hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from history_bulk import decode_month, research_window, download_periods, research_parameters, split_year_archive
import pandas as pd
from unittest.mock import patch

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

    def test_three_year_window_anchored_to_actual_source_end(self):
        m=pd.DataFrame(index=pd.DatetimeIndex(['2022-09-01T00:00Z','2026-10-23T21:58Z']))
        w=research_window(m,pd.Timestamp('2026-10-29T12:00Z'),3)
        self.assertEqual(w['start_utc'],'2023-10-23T21:00:00+00:00')
        self.assertEqual(w['end_utc'],'2026-10-23T21:00:00+00:00')
        self.assertEqual(w['years'],3)
    def test_download_plan_covers_three_years_and_extra_warmup(self):
        with patch.dict('os.environ',{'HISTDATA_YEARS':'3','HISTDATA_WARMUP_MONTHS':'12'}):
            p=download_periods(pd.Timestamp('2026-10-29T12:00Z'))
        self.assertEqual(str(p[0]),'2022-09')
        self.assertEqual(str(p[-1]),'2026-10')
        self.assertEqual(len(p),50)

    def test_annual_archive_months_preserve_duplicates_and_deterministic_bytes(self):
        buffer=io.BytesIO()
        lines=('20260701 120000;2000;2001;1999;2000;0\n'*2+
               '20260801 120000;2000;2001;1999;2000;0\n')
        with zipfile.ZipFile(buffer,'w') as z:z.writestr('DAT_ASCII_XAUUSD_M1_2026.csv',lines)
        with tempfile.TemporaryDirectory() as folder:
            split_year_archive(buffer.getvalue(),2026,folder)
            p=Path(folder)/'XAUUSD-202607.zip'
            first=p.read_bytes();frame=decode_month(first,2026,7)
            self.assertEqual(frame.attrs['identical_duplicate_rows_removed'],1)
            self.assertTrue((Path(folder)/'XAUUSD-202608.zip').exists())
            p.unlink();split_year_archive(buffer.getvalue(),2026,folder)
            self.assertEqual(first,p.read_bytes())
    def test_annual_wrong_year_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):split_year_archive(self.payload('20250701 120000;2000;2001;1999;2000;0'),2026,folder)
