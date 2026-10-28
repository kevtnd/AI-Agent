"""Bounded real Gold-API access check. Never logs credentials or simulates prices."""
import datetime as dt
import json
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from cloud_run import send_telegram

BASE = 'https://api.gold-api.com'


def last_interval(timeframe, now):
    now = pd.Timestamp(now).tz_convert('UTC')
    if timeframe in ('M15', 'H1'):
        minutes = 15 if timeframe == 'M15' else 60
        end = now.floor(f'{minutes}min')
        return end - pd.Timedelta(minutes=minutes), end
    local = now.tz_convert('America/New_York').tz_localize(None)
    anchor = local.normalize() + pd.Timedelta(hours=17)
    if local < anchor:
        anchor -= pd.Timedelta(days=1)
    if timeframe == 'D1':
        end = anchor
        start = anchor - pd.Timedelta(days=1)
    elif timeframe == 'H4':
        count = int((local - anchor) / pd.Timedelta(hours=4))
        end = anchor + pd.Timedelta(hours=4 * count)
        start = end - pd.Timedelta(hours=4)
    else:
        raise ValueError('Unsupported timeframe')
    # Forex is closed at DST transitions; do not infer synthetic weekend prices.
    return (start.tz_localize('America/New_York', ambiguous=False, nonexistent='shift_forward').tz_convert('UTC'),
            end.tz_localize('America/New_York', ambiguous=False, nonexistent='shift_forward').tz_convert('UTC'))


def fetch_ohlc(session, key, start, end):
    params = {'startTimestamp': int(start.timestamp()), 'endTimestamp': int(end.timestamp()) - 1}
    try:
        response = session.get(BASE + '/ohlc/XAU', params=params,
                               headers={'x-api-key': key}, timeout=30)
    except requests.RequestException:
        raise RuntimeError('Gold-API network request failed') from None
    if response.status_code != 200:
        raise RuntimeError(f'Gold-API HTTP {response.status_code}; check API key, plan and quota')
    try:
        data = response.json()
        values = {k: float(data[k]) for k in ('open', 'high', 'low', 'close')}
        if not all(math.isfinite(v) and v > 0 for v in values.values()):
            raise ValueError('Nonpositive/nonfinite price')
        if not values['low'] <= min(values['open'], values['close']) <= max(values['open'], values['close']) <= values['high']:
            raise ValueError('Invalid OHLC ordering')
        for k, value in params.items():
            if int(data[k]) != value:
                raise ValueError('Provider did not honor requested timestamps')
    except (KeyError, TypeError, ValueError, OverflowError):
        raise RuntimeError('Gold-API returned invalid OHLC or mismatched timestamps') from None
    return dict(values, start_utc=start.isoformat(), end_utc=end.isoformat(),
                requested_end_inclusive_utc=(end - pd.Timedelta(seconds=1)).isoformat())


def main():
    output = Path('output')
    output.mkdir(exist_ok=True)
    report = {'source': 'Gold-API', 'symbol': 'XAU/USD spot',
              'generated_at_utc': pd.Timestamp.now(tz='UTC').isoformat(),
              'kind': 'connection_and_ohlc_check', 'tdi_verified': False, 'checks': {}}
    failed = False
    key = os.getenv('GOLD_API_KEY')
    if not key:
        report['error'] = 'Missing repository Actions secret GOLD_API_KEY'
        failed = True
    else:
        now = pd.Timestamp.now(tz='UTC')
        with requests.Session() as session:
            for tf in ('M15', 'H1', 'H4', 'D1', 'D1_HISTORICAL'):
                end_tf = 'D1' if tf == 'D1_HISTORICAL' else tf
                start, end = last_interval(end_tf, now)
                if tf == 'D1_HISTORICAL':
                    start -= pd.Timedelta(days=90)
                    end -= pd.Timedelta(days=90)
                    # A weekday historical segment; no weekend price fabrication.
                    while end.tz_convert('America/New_York').weekday() in (5, 6):
                        start -= pd.Timedelta(days=1)
                        end -= pd.Timedelta(days=1)
                try:
                    report['checks'][tf] = dict(status='ok', **fetch_ohlc(session, key, start, end))
                except RuntimeError as exc:
                    report['checks'][tf] = {'status': 'failed', 'error': str(exc)}
                    failed = True
                    # Do not spend the rest of the free quota on known failures.
                    break
                time.sleep(2)
    # This message is an explicit connection test, never a trading signal or fake TDI.
    message = ('Forex Agent: Telegram connection test.\n'
               'Gold-API check: ' + ('FAILED; no TDI result.' if failed else 'OHLC access OK; TDI history not yet verified.') +
               '\nNo order was placed.')
    try:
        report['telegram_status'] = send_telegram(message, os.getenv('TELEGRAM_BOT_TOKEN'), os.getenv('TELEGRAM_CHAT_ID'))
    except RuntimeError as exc:
        report['telegram_status'] = 'failed'
        report['telegram_error'] = str(exc)
        failed = True
    (output / 'gold_api_check.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
