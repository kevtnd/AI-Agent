"""Free Dukascopy XAUUSD M1 -> NY-close bars -> causal TDI research. Python 3.9+."""
import argparse
import datetime as dt
import math
import lzma
import struct
import time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

NY = ZoneInfo('America/New_York')
REC = struct.Struct('>IIIIIf')  # seconds, open, close, low, high, volume


def feed_url(symbol, day, side):
    return f'https://datafeed.dukascopy.com/datafeed/{symbol.upper()}/{day.year}/{day.month-1:02d}/{day.day:02d}/{side}_candles_min_1.bi5'


def decode_bi5(payload, day, scale=1000):
    data = lzma.decompress(payload)
    if len(data) % REC.size:
        raise ValueError('Invalid BI5 record length')
    start = pd.Timestamp(day, tz='UTC')
    rows = []
    for offset in range(0, len(data), REC.size):
        seconds, op, cl, lo, hi, vol = REC.unpack_from(data, offset)
        if seconds >= 86400 or seconds % 60 or not 0 < lo <= min(op, cl) <= max(op, cl) <= hi or not math.isfinite(vol) or vol < 0:
            raise ValueError('Invalid BI5 OHLC or timestamp')
        rows.append((start + pd.Timedelta(seconds=int(seconds)), op/scale, hi/scale, lo/scale, cl/scale, vol))
    frame = pd.DataFrame(rows, columns=['time','open','high','low','close','volume']).set_index('time')
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError('Duplicate or unordered BI5 timestamps')
    return frame


def download_day(symbol, day, side, cache, session=None, attempts=5):
    path = Path(cache) / symbol.upper() / str(day.year) / f'{day.month-1:02d}' / f'{day.day:02d}_{side}.bi5'
    # Current and previous UTC day may still be published or revised.
    stable = day < dt.datetime.now(dt.timezone.utc).date() - dt.timedelta(days=1)
    if path.exists() and stable:
        return decode_bi5(path.read_bytes(), day)
    s = session or requests.Session()
    last_status = None
    for attempt in range(attempts):
        try:
            r = s.get(feed_url(symbol, day, side), timeout=20)
            last_status = r.status_code
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                if attempt < attempts - 1:
                    time.sleep(min(2 ** (attempt + 1), 30))
                continue
            r.raise_for_status()
            if not r.content:
                return None
            decoded = decode_bi5(r.content, day)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(r.content)
            return decoded
        except requests.RequestException:
            if attempt == attempts-1:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f'Dukascopy HTTP {last_status} after {attempts} attempts: {feed_url(symbol, day, side)}')


def fetch_m1(symbol, start, end, cache):
    if symbol.upper() != 'XAUUSD':
        raise ValueError('Only XAUUSD is supported: price scale is 1000')
    frames = []
    missing = []
    with requests.Session() as session:
        for ts in pd.date_range(start, end, freq='D'):
            day = ts.date()
            if day.weekday() == 5:
                continue
            bid = download_day(symbol, day, 'BID', cache, session=session)
            if bid is None or bid.empty:
                missing.append(day.isoformat())
                continue
            bid['spread'] = np.nan
            frames.append(bid)
    if not frames:
        raise ValueError('No price data downloaded; provider/network unavailable')
    out = pd.concat(frames).sort_index()
    if out.index.has_duplicates:
        raise ValueError('Duplicate M1 timestamps')
    out.attrs['missing_days'] = missing
    return out


def read_csv(path):
    df = pd.read_csv(path)
    time_col = next((c for c in ('time','timestamp','datetime') if c in df.columns), None)
    if not time_col:
        raise ValueError('CSV requires time/timestamp/datetime UTC column')
    df.index = pd.to_datetime(df.pop(time_col), utc=True)
    for c in ('open','high','low','close'):
        df[c] = pd.to_numeric(df[c])
    if 'volume' not in df:
        df['volume'] = 0.0
    if 'spread' not in df:
        df['spread'] = np.nan
    return df.sort_index()


def ny_close_bars(m1, timeframe):
    """End-label NY 17:00 anchored bars. DST changes affect UTC close, not NY local close.
    H4 buckets: 17,21,01,05,09,13 NY; D1 closes at 17 NY.
    Does not fill missing M1; excludes latest unfinished bucket separately.
    """
    minutes = {'M15':15,'H1':60,'H4':240,'D1':1440}[timeframe]
    if m1.index.tz is None:
        raise ValueError('Input index must be timezone-aware UTC')
    if timeframe in ('M15', 'H1'):
        tmp = m1.copy()
        tmp['_end'] = m1.index.tz_convert('UTC').floor(f'{minutes}min') + pd.Timedelta(minutes=minutes)
        result = tmp.groupby('_end').agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum','spread':'mean'})
        result['m1_count'] = tmp.groupby('_end').size()
        result.index.name = 'bar_end_utc'
        return result
    local = m1.index.tz_convert(NY)
    wall = local.tz_localize(None)
    anchor = wall.normalize() + pd.Timedelta(hours=17)
    anchor = anchor.where(wall >= anchor, anchor - pd.Timedelta(days=1))
    elapsed = ((wall - anchor) / pd.Timedelta(minutes=1)).astype(int)
    end_wall = anchor + pd.to_timedelta(((elapsed // minutes) + 1) * minutes, unit='m')
    # Fall-back hour can repeat. Grouping based on wall time gives session-aligned candles.
    ends = end_wall.tz_localize(NY, ambiguous=False, nonexistent='shift_forward').tz_convert('UTC')
    tmp = m1.copy()
    tmp['_end'] = ends
    result = tmp.groupby('_end', sort=True).agg({
        'open':'first','high':'max','low':'min','close':'last','volume':'sum','spread':'mean'
    })
    result['m1_count'] = tmp.groupby('_end').size()
    result.index.name = 'bar_end_utc'
    return result


def wilder_rsi(close, period=13):
    change = close.diff()
    gain = change.clip(lower=0)
    loss = -change.clip(upper=0)
    # Explicit Wilder SMA seed (not ewm first-observation seed).
    result = pd.Series(np.nan, index=close.index, dtype=float)
    if len(close) <= period:
        return result
    avg_gain = gain.iloc[1:period+1].mean()
    avg_loss = loss.iloc[1:period+1].mean()
    for i in range(period, len(close)):
        if i > period:
            avg_gain = (avg_gain*(period-1) + gain.iloc[i])/period
            avg_loss = (avg_loss*(period-1) + loss.iloc[i])/period
        result.iloc[i] = 50 if avg_gain == avg_loss == 0 else (100 if avg_loss == 0 else 100-100/(1+avg_gain/avg_loss))
    return result


def tdi(bars):
    out = bars.copy()
    out['rsi'] = wilder_rsi(out.close, 13)
    out['green'] = out.rsi.rolling(2).mean()
    out['red'] = out.rsi.rolling(7).mean()
    out['yellow'] = out.rsi.rolling(34).mean()
    deviation = out.rsi.rolling(34).std(ddof=0) * 1.6185
    out['band_upper'] = out.yellow + deviation
    out['band_lower'] = out.yellow - deviation
    up = (out.green > out.red) & (out.green.shift() <= out.red.shift())
    down = (out.green < out.red) & (out.green.shift() >= out.red.shift())
    out['signal'] = np.select([up, down], ['BUY_CANDIDATE','SELL_CANDIDATE'], default='WAIT')
    return out


def run():
    p = argparse.ArgumentParser()
    p.add_argument('--symbol', default='XAUUSD')
    p.add_argument('--start', default='2024-01-15')
    p.add_argument('--end', default='2024-02-15')
    p.add_argument('--cache', default='cache')
    p.add_argument('--csv', help='Use existing M1 CSV instead of downloading')
    p.add_argument('--output', default='output')
    args = p.parse_args()
    m1 = read_csv(args.csv) if args.csv else fetch_m1(args.symbol,args.start,args.end,args.cache)
    out_dir = Path(args.output); out_dir.mkdir(parents=True, exist_ok=True)
    m1.to_csv(out_dir/'m1_bid.csv', index_label='time')
    for tf in ('M15','H1','H4','D1'):
        bars = ny_close_bars(m1,tf)
        # Latest bucket may still be forming. Do not issue a signal from it.
        if len(bars) and m1.index.max() < bars.index.max()-pd.Timedelta(minutes=1):
            bars = bars.iloc[:-1]
        signals = tdi(bars)
        signals.to_csv(out_dir/f'{tf}_tdi.csv', index_label='bar_end_utc')
        print(tf, len(signals), 'bars', 'candidate signals', (signals.signal != 'WAIT').sum())
    print('Outputs:',out_dir.resolve())

if __name__ == '__main__':
    run()
