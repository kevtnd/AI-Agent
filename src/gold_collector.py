"""Quota-bounded Gold-API collector with durable private GitHub state; no orders."""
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


def initialize_history(state, now):
    if 'history_window' not in state:
        end = last_interval('H1', now)[1]
        start = end - pd.DateOffset(years=1)
        state['history_window'] = {'start_utc': start.isoformat(), 'end_utc': end.isoformat(),
                                   'period': 'one_calendar_year', 'frozen': True}
    return state['history_window']


def history_intervals(tf, window):
    boundary = pd.Timestamp(window['end_utc'])
    start_limit = pd.Timestamp(window['start_utc'])
    _, end = last_interval(tf, boundary)
    result = []
    while end > start_limit:
        start = previous_boundary(tf, end)
        if start >= start_limit and trading_interval(start, end):
            result.append((start, end))
        end = start
    return result


def history_progress(state):
    window = state['history_window']
    result = {}
    for tf in FRAMES:
        expected = history_intervals(tf, window)
        collected = sum(end.isoformat() in state['bars'][tf] for _, end in expected)
        result[tf] = {'expected': len(expected), 'collected': collected,
                      'missing': len(expected)-collected, 'complete': collected == len(expected)}
    remaining = sum(v['missing'] for v in result.values())
    return {'window': window, 'frames': result, 'missing_requests': remaining,
            'theoretical_minimum_days_without_live_collection': round(remaining / (MAX_CALLS * 24), 1),
            'note': 'Lower bound only: live collection, scheduler delays and failures make actual completion slower.'}


def plan(state, now, budget):
    initialize_history(state, now)
    windows = {tf: desired_intervals(tf, now) for tf in FRAMES}
    tasks, seen = [], set()
    def add(tf, interval):
        start, end = interval
        key = (tf, end.isoformat())
        if key not in seen and key[1] not in state['bars'][tf]:
            seen.add(key)
            tasks.append((tf, start, end))
    if budget <= 0:
        return [], windows
    for tf in FRAMES:
        for interval in windows[tf][:(4 if tf == 'M15' else 1)]:
            add(tf, interval)
    # Finish enough recent history for indicators, before year-scale training.
    for i in range(TARGET):
        for tf in FRAMES:
            add(tf, windows[tf][i])
        if len(tasks) >= budget:
            return tasks[:budget], windows
    if os.getenv('COLLECT_YEAR_VIA_GOLD_API', 'false') != 'true':
        return tasks[:budget], windows
    # Optional API-only year backfill; default bulk research uses HistData separately.
    archive = {tf: history_intervals(tf, state['history_window']) for tf in ('H1','H4','D1')}
    for i in range(max(map(len, archive.values()))):
        for tf, intervals in archive.items():
            if i < len(intervals):
                add(tf, intervals[i])
        if len(tasks) >= budget:
            return tasks[:budget], windows
    for interval in history_intervals('M15', state['history_window']):
        add('M15', interval)
        if len(tasks) >= budget:
            break
    return tasks[:budget], windows


from state_store import GitHubState


def make_report(state, now, windows):
    report = {'source': 'Gold-API', 'symbol': 'XAU/USD spot', 'price_basis': 'provider spot',
              'generated_at_utc': now.isoformat(), 'tdi_verified': False, 'status': 'warming_up',
              'timeframes': {}, 'limitations': 'Provider OHLC; no M1 coverage or broker-feed equivalence claimed.'}
    from sessions import session_features, REPORT_FLAGS
    session_now = session_features(pd.DatetimeIndex([now])).iloc[0]
    report['sessions_at_report_time'] = {flag.removeprefix('session_'):int(session_now[flag]) for flag in REPORT_FLAGS}
    report['session_note'] = 'Research local-time windows; overlaps intentional; not broker trading hours.'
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
            closed_session = session_features(pd.DatetimeIndex([data.index[-1]])).iloc[0]
            entry['sessions_at_candle_close'] = {flag.removeprefix('session_'):int(closed_session[flag]) for flag in REPORT_FLAGS}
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
    backend.save(state)
    report = make_report(state, now, windows)
    progress = history_progress(state)
    report['history'] = progress
    report['training'] = {'status':'separate_histdata_research_pipeline', 'data_branch':'histdata-research', 'source_mixing':False}
    for tf in FRAMES:
        rows = list(state['bars'][tf].values())
        if rows:
            pd.DataFrame(rows).sort_values('end_utc').to_csv(Path('output') / f'{tf}_source_ohlc.csv', index=False)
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
