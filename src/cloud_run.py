"""Read-only Dukascopy research reports. No broker or order API."""
import datetime as dt
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from agent import fetch_m1, ny_close_bars, tdi

TIMEFRAMES = ('M15', 'H1', 'H4', 'D1')
MIN_COVERAGE = {'M15': 0.8, 'H1': 0.8, 'H4': 0.7, 'D1': 0.9}
MINUTES = {'M15': 15, 'H1': 60, 'H4': 240, 'D1': 1440}


def closed_bars(m1, timeframe, now):
    bars = ny_close_bars(m1, timeframe)
    bars = bars[bars.index <= now].copy()
    bars['coverage'] = bars.m1_count / MINUTES[timeframe]
    # Retain gaps in the exported diagnostics; do not silently label them complete.
    bars['quality_ok'] = bars.coverage >= MIN_COVERAGE[timeframe]
    return bars


def build_report(m1, now):
    if m1.empty:
        raise RuntimeError('No data returned')
    age = (now - m1.index.max()).total_seconds() / 3600
    max_age = 96 if now.tz_convert('America/New_York').weekday() in (5, 6) else 6
    if age < 0 or age > max_age:
        raise RuntimeError(f'Stale/future Dukascopy data: latest={m1.index.max().isoformat()}, age_hours={age:.2f}')
    payload = {'generated_at_utc': now.isoformat(), 'source': 'Dukascopy',
               'symbol': 'XAUUSD', 'price_side': 'BID', 'latest_m1_utc': m1.index.max().isoformat(),
               'missing_utc_days': m1.attrs.get('missing_days', []), 'timeframes': {}}
    report = [f'XAUUSD research ({now:%Y-%m-%d %H:%M} UTC)',
              'Source: Dukascopy BID M1. Candidates only; no orders.']
    output = Path('output')
    output.mkdir(exist_ok=True)
    for tf in TIMEFRAMES:
        bars = closed_bars(m1, tf, now)
        if len(bars) < 50:
            raise RuntimeError(f'Insufficient {tf} closed bars: {len(bars)}')
        signals = tdi(bars)
        signals.to_csv(output / f'{tf}_tdi.csv', index_label='bar_end_utc')
        last = signals.iloc[-1]
        fields = ('close', 'rsi', 'green', 'red', 'yellow', 'band_upper', 'band_lower')
        if not np.isfinite(last[list(fields)].astype(float)).all():
            raise RuntimeError(f'Nonfinite {tf} indicator')
        # Suppress candidate alerts if any of the latest 50 bars has poor coverage.
        quality_ok = bool(signals.quality_ok.tail(50).all())
        entry = {k: float(last[k]) for k in fields}
        entry.update(end_utc=signals.index[-1].isoformat(), m1_count=int(last.m1_count),
                     coverage=float(last.coverage), quality_ok=quality_ok,
                     signal=str(last.signal) if quality_ok else 'DATA_QUALITY_HOLD')
        payload['timeframes'][tf] = entry
        report.append(f'{tf} {signals.index[-1]:%m-%d %H:%M} UTC | BID {last.close:.3f} | TDI {last.green:.2f}/{last.red:.2f} | {entry["signal"]}')
    if payload['missing_utc_days']:
        report.append('Missing UTC days (may include market holidays): ' + ', '.join(payload['missing_utc_days']))
    return payload, '\n'.join(report)


def send_telegram(message, token, chat_id):
    if not token and not chat_id:
        return 'not_configured'
    if not token or not chat_id:
        raise RuntimeError('Both Telegram secrets must be configured')
    # Never expose requests exceptions: they can contain the token-bearing URL.
    try:
        response = requests.post(f'https://api.telegram.org/bot{token}/sendMessage',
                                 json={'chat_id': chat_id, 'text': message}, timeout=30)
        if response.status_code != 200:
            hints = {400: 'check TELEGRAM_CHAT_ID and press Start in the bot chat',
                     401: 'TELEGRAM_BOT_TOKEN is invalid or revoked',
                     403: 'bot blocked or missing chat permission',
                     429: 'Telegram rate limit; retry later'}
            raise RuntimeError(f'Telegram HTTP {response.status_code}: ' + hints.get(response.status_code, 'service error'))
        if not response.json().get('ok'):
            raise ValueError('Rejected')
    except (requests.RequestException, ValueError):
        raise RuntimeError('Telegram delivery failed; check bot permission and GitHub Secrets') from None
    return 'sent'


def main():
    now = pd.Timestamp.now(tz='UTC')
    today = now.date()
    lookback = int(os.getenv('LOOKBACK_DAYS', '120'))
    if not 80 <= lookback <= 365:
        raise ValueError('LOOKBACK_DAYS must be between 80 and 365')
    start = today - dt.timedelta(days=lookback)
    m1 = fetch_m1('XAUUSD', start.isoformat(), today.isoformat(), 'cache')
    payload, message = build_report(m1, now)
    report_path = Path('output/latest.json')
    payload['telegram_status'] = 'pending'
    report_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    print(message)
    try:
        payload['telegram_status'] = send_telegram(message, os.getenv('TELEGRAM_BOT_TOKEN'), os.getenv('TELEGRAM_CHAT_ID'))
    except RuntimeError:
        payload['telegram_status'] = 'failed'
        report_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
        raise
    report_path.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding='utf-8')
    print('Telegram:', payload['telegram_status'])


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        Path('output').mkdir(exist_ok=True)
        Path('output/error.json').write_text(json.dumps({'status': 'failed', 'error': str(exc), 'generated_at_utc': pd.Timestamp.now(tz='UTC').isoformat(), 'source': 'Dukascopy', 'live_report_verified': False}, indent=2), encoding='utf-8')
        print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
