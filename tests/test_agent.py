import datetime as dt
import lzma
import struct
import unittest
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
import pandas as pd
from agent import decode_bi5, feed_url, ny_close_bars, tdi

class AgentTests(unittest.TestCase):
    def test_feed_url(self):
        self.assertIn('/2024/00/15/BID_', feed_url('XAUUSD',dt.date(2024,1,15),'BID'))
    def test_decode(self):
        raw=struct.pack('>IIIIIf',0,2050000,2050200,2049900,2050300,1.0)
        frame=decode_bi5(lzma.compress(raw,format=lzma.FORMAT_ALONE),dt.date(2024,1,15))
        self.assertEqual(frame.iloc[0]['close'],2050.2)
    def test_dst_close(self):
        idx=pd.to_datetime(['2024-03-08 21:59:00Z','2024-03-11 20:59:00Z'],utc=True)
        frame=pd.DataFrame({'open':[1.,2.],'high':[1.,2.],'low':[1.,2.],'close':[1.,2.],'volume':[1.,1.],'spread':[.1,.1]},index=idx)
        bars=ny_close_bars(frame,'D1')
        self.assertEqual(bars.index[0].hour,22)
        self.assertEqual(bars.index[1].hour,21)
    def test_no_early_signal(self):
        idx=pd.date_range('2024-01-01',periods=50,freq='D',tz='UTC')
        df=pd.DataFrame({'close':[100+i*.1 for i in range(50)]},index=idx)
        result=tdi(df)
        self.assertEqual(result.signal.iloc[0],'WAIT')
        self.assertTrue(pd.isna(result.rsi.iloc[12]))

if __name__=='__main__':unittest.main()
