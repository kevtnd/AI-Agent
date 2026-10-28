"""Quota-bounded Gold-API collector with durable private GitHub state; no orders."""
import base64
import json
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests

from agent import tdi
from cloud_run import send_telegram
from gold_api_check import fetch_ohlc, last_interval

FRAMES = ('M15', 'H1', 'H4', 'D1')
STATE_BRANCH = 'gold-data'
STATE_PATH = 'data/gold_api_state.json'
MAX_CALLS = 8  # Reserve two calls/hour for diagnostics or quota-window jitter.
TARGET = 60


def previous_boundary(tf, end):
    if tf in ('M15', 'H1'):
        return end - pd.Timedelta(minutes=15 if tf == 'M15' else 60)
    wall = end.tz_convert('America/New_York').tz_localize(None)
    wall -= pd.Timedelta(hours=4) if tf == 'H4' else pd.Timedelta(days=1)
    return wall.tz_localize('America/New_York', ambiguous=False, nonexistent='shift_forward').tz_convert('UTC')


def trading_interval(start, end):
    # Spot metals weekly schedule with 17-18 NY maintenance. Holidays are not
    # invented; an empty provider response fails and is retried at a later run.
    mid = (start + (end - start) / 2).tz_convert('America/New_York')
    weekday, hour = mid.weekday(), mid.hour
    if weekday == 5 or (weekday == 6 and hour < 18) or (weekday == 4 and hour >= 17):
        return False
    return hour != 17


def desired_intervals(tf, now, count=TARGET):
    _, end = last_interval(tf, now)
    result = []
    for _ in range(count * 5):
        start = previous_boundary(tf, end)
        if trading_interval(start, end):
            result.append((start, end))
            if len(result) == count:
                return result
        end = start
    raise RuntimeError('Cannot construct market session window')


def plan(state, now, budget):
    windows = {tf: desired_intervals(tf, now) for tf in FRAMES}
    tasks, seen = [], set()
    def add(tf, interval):
        start, end = interval
        key = (tf, end.isoformat())
        if key not in seen and key[1] not in state['bars'][tf]:
            seen.add(key)
            tasks.append((tf, start, end))
    # Keep the most recent hour up to date before spending spare quota on history.
    for tf in FRAMES:
        for interval in windows[tf][:(4 if tf == 'M15' else 1)]:
            add(tf, interval)
    for i in range(TARGET):
        for tf in FRAMES:
            add(tf, windows[tf][i])
    return tasks[:budget], windows


class GitHubState:
    def __init__(self):
        self.repo = os.environ['GITHUB_REPOSITORY']
        self.headers = {'Authorization': 'Bearer ' + os.environ['GH_STATE_TOKEN'],
                        'Accept': 'application/vnd.github+json'}
        self.url = 'https://api.github.com/repos/' + self.repo
        self.sha = None
        self.session = requests.Session()

    def request(self, method, path, **kwargs):
        try:
            return self.session.request(method, self.url + path, headers=self.headers, timeout=30, **kwargs)
        except requests.RequestException:
            raise RuntimeError('GitHub state network error') from None

    def load(self):
        response = self.request('GET', '/contents/' + STATE_PATH, params={'ref': STATE_BRANCH})
        if response.status_code == 200:
            item = response.json()
            self.sha = item['sha']
            state = json.loads(base64.b64decode(item['content']))
            if state.get('version') != 1 or state.get('source') != 'Gold-API':
                raise RuntimeError('Unexpected state version/source')
            return state
        if response.status_code != 404:
            raise RuntimeError(f'GitHub state read HTTP {response.status_code}')
        response = self.request('GET', '/git/ref/heads/' + STATE_BRANCH)
        if response.status_code == 404:
            result = self.request('POST', '/git/refs', json={'ref': 'refs/heads/' + STATE_BRANCH,
                                  'sha': os.environ['GITHUB_SHA']})
            if result.status_code != 201:
                raise RuntimeError(f'GitHub state branch create HTTP {result.status_code}')
        elif response.status_code != 200:
            raise RuntimeError(f'GitHub state branch read HTTP {response.status_code}')
        return json.loads(Path('data/gold_api_seed.json').read_text())

    def save(self, state):
        encoded = base64.b64encode(json.dumps(state, allow_nan=False, sort_keys=True).encode()).decode()
        payload = {'message': 'Update real Gold-API candles and quota ledger',
                   'content': encoded, 'branch': STATE_BRANCH}
        if self.sha:
            payload['sha'] = self.sha
        response = self.request('PUT', '/contents/' + STATE_PATH, json=payload)
        if response.status_code not in (200, 201):
            raise RuntimeError(f'GitHub state save HTTP {response.status_code}; no more API calls made')
        self.sha = response.json()['content']['sha']


def make_report(state, now, windows):
    report = {'source': 'Gold-API', 'symbol': 'XAU/USD spot', 'price_basis': 'provider spot',
              'generated_at_utc': now.isoformat(), 'tdi_verified': False, 'status': 'warming_up',
              'timeframes': {}, 'limitations': 'Provider OHLC; no M1 coverage or broker-feed equivalence claimed.'}
    for tf in FRAMES:
        expected = windows[tf]
        available = [state['bars'][tf][end.isoformat()] for _, end in expected
                     if end.isoformat() in state['bars'][tf]]
        entry = {'collected': len(available), 'target': TARGET, 'status': 'warming_up'}
        # No gap bridging: each of the last 50 expected trading bars must exist.
        recent = [state['bars'][tf].get(end.isoformat()) for _, end in expected[:50]]
        if all(recent):
            data = pd.DataFrame(list(reversed(available)))
            data.index = pd.to_datetime(data.end_utc, utc=True)
            calculated = tdi(data)
            calculated.to_csv(Path('output') / f'{tf}_tdi.csv', index_label='bar_end_utc')
            last = calculated.iloc[-1]
            fields = ['close', 'green', 'red', 'yellow', 'band_upper', 'band_lower']
            if calculated.iloc[-1][fields].isna().any():
                raise RuntimeError('Nonfinite TDI after warmup')
            entry.update({k: float(last[k]) for k in fields})
            entry.update(status='ready', end_utc=data.index[-1].isoformat(), signal=str(last.signal))
        report['timeframes'][tf] = entry
    if all(x['status'] == 'ready' for x in report['timeframes'].values()):
        report.update(status='ready', tdi_verified=True)
    return report


def main():
    Path('output').mkdir(exist_ok=True)
    key = os.getenv('GOLD_API_KEY')
    if not key:
        raise RuntimeError('Missing GOLD_API_KEY repository secret')
    now = pd.Timestamp.now(tz='UTC')
    backend = GitHubState()
    state = backend.load()
    report_only = os.getenv('REPORT_ONLY') == 'true'
    # Wait briefly for rolling-window expiry when hourly scheduler jitter makes
    # the next run a few seconds early; otherwise an entire collection hour
    # would be skipped. Each wait is bounded to 60 seconds.
    for _ in range(4):
        state['requests'] = [x for x in state.get('requests', [])
                             if (now - pd.Timestamp(x)).total_seconds() < 3605]
        if report_only or len(state['requests']) < MAX_CALLS:
            break
        wait = (pd.Timestamp(min(state['requests'])) + pd.Timedelta(seconds=3606) - now).total_seconds()
        if wait > 180:
            break
        time.sleep(max(1, min(wait, 60)))
        now = pd.Timestamp.now(tz='UTC')
    budget = 0 if report_only else max(0, MAX_CALLS - len(state['requests']))
    tasks, windows = plan(state, now, budget)
    # Reserve the entire batch durably BEFORE requests, so killed jobs cannot
    # silently forget quota usage. Unused reservations are conservative.
    state['requests'].extend([now.isoformat()] * len(tasks))
    backend.save(state)
    errors = []
    with requests.Session() as session:
        for tf, start, end in tasks:
            try:
                candle = fetch_ohlc(session, key, start, end)
                state['bars'][tf][end.isoformat()] = candle
            except RuntimeError as exc:
                errors.append({'timeframe': tf, 'end_utc': end.isoformat(), 'error': str(exc)})
                break
            time.sleep(2)
    for tf in FRAMES:
        keys = sorted(state['bars'][tf])
        state['bars'][tf] = {k: state['bars'][tf][k] for k in keys[-300:]}
    backend.save(state)
    report = make_report(state, now, windows)
    report.update(requests_reserved=len(tasks), requests_in_quota_window=len(state['requests']), errors=errors)
    report['telegram_status'] = 'not_due'
    # A first ready report, then the dedicated daily report cron; no hourly spam.
    due = report['status'] == 'ready' and (not state.get('last_report_date') or report_only)
    if due and state.get('last_report_date') != now.date().isoformat():
        lines = ['XAU/USD spot — Gold-API TDI research. No orders.']
        for tf, entry in report['timeframes'].items():
            lines.append(f'{tf} {entry["end_utc"]}: {entry["close"]:.3f} | TDI {entry["green"]:.2f}/{entry["red"]:.2f} | {entry["signal"]}')
        try:
            report['telegram_status'] = send_telegram('\n'.join(lines), os.getenv('TELEGRAM_BOT_TOKEN'), os.getenv('TELEGRAM_CHAT_ID'))
            if report['telegram_status'] == 'sent':
                state['last_report_date'] = now.date().isoformat()
                backend.save(state)
        except RuntimeError as exc:
            report['telegram_status'] = 'failed'
            report['telegram_error'] = str(exc)
            errors.append({'error': str(exc)})
    Path('output/latest.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='utf-8')
    print(json.dumps(report, indent=2, allow_nan=False))
    return 1 if errors else 0


if __name__ == '__main__':
    try:
        sys.exit(main())
    except Exception as exc:
        Path('output').mkdir(exist_ok=True)
        Path('output/error.json').write_text(json.dumps({'status': 'failed', 'error': str(exc), 'tdi_verified': False}), encoding='utf-8')
        print(str(exc), file=sys.stderr)
        sys.exit(1)
