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
MAX_CALLS = 10  # Shared rolling-hour OHLC/history quota; durably reserved before use.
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


def acquisition_window(state, now):
    """Fixed six-month start, advancing closed-hour end; never delete stored bars."""
    end = last_interval('H1', now)[1]
    window = state.get('acquisition_window')
    if window is None:
        window = {'start_utc': (end-pd.DateOffset(months=6)).isoformat(),
                  'end_utc': end.isoformat(), 'period': 'at_least_six_months',
                  'start_fixed': True, 'source': 'Gold-API'}
        state['acquisition_window'] = window
    else:
        window['end_utc'] = max(pd.Timestamp(window['end_utc']), end).isoformat()
    return window


def acquisition_progress(state, now):
    window = acquisition_window(state, now)
    snapshot = dict(state, history_window=window)
    result = history_progress(snapshot)
    result['latest_closed_bar_utc'] = {
        tf: max(state['bars'][tf], default=None) for tf in FRAMES}
    result['oldest_closed_bar_utc'] = {
        tf: min(state['bars'][tf], default=None) for tf in FRAMES}
    result['continuous_coverage_claimed'] = False
    return result


def active_requests(state, now):
    # Persisted reservations survive runner cancellation and include failures.
    return [x for x in state.get('requests', [])
            if (now-pd.Timestamp(x)).total_seconds() < 3605]


def plan(state, now, budget):
    initialize_history(state, now)  # Preserve legacy research metadata.
    window = acquisition_window(state, now)
    windows = {tf: desired_intervals(tf, now) for tf in FRAMES}
    if budget <= 0:
        return [], windows
    budget = min(budget, MAX_CALLS)
    seen = set()
    retries = state.setdefault('retry_after', {})
    def missing(tf, interval):
        key = (tf, interval[1].isoformat())
        retry_key = tf + ':' + key[1]
        if retry_key in retries and pd.Timestamp(retries[retry_key]) > now:
            return False
        if key in seen or key[1] in state['bars'][tf]:
            return False
        seen.add(key)
        return True
    # All newly completed bars first; 4 M15/hour + H1/H4/D1 as due.
    live = [(tf, *interval) for tf in FRAMES
            for interval in windows[tf][:(4 if tf == 'M15' else 1)]
            if missing(tf, interval)]
    # Reserve >=3/10 calls for backfill, even during sustained live gaps.
    live_limit = min(7, max(1, budget-1)) if budget > 1 else 1
    tasks = live[:live_limit]
    # Rotate frame ordering across runs to prevent a small quota starving frames.
    order = list(FRAMES)
    offset = int(state.get('backfill_rotation', 0)) % len(order)
    order = order[offset:]+order[:offset]
    state['backfill_rotation'] = offset+1
    archive = {tf: history_intervals(tf, window) for tf in order}
    for i in range(max(map(len, archive.values()))):
        for tf in order:
            if len(tasks) >= budget:
                return tasks, windows
            if i < len(archive[tf]) and missing(tf, archive[tf][i]):
                tasks.append((tf, *archive[tf][i]))
    # Once backfill catches up, spend remaining quota on outstanding live bars.
    tasks.extend(live[live_limit:live_limit+budget-len(tasks)])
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


def fetch_latest_quote(session, now):
    """Public live-price endpoint, separate from the keyed OHLC/history quota."""
    try:
        response = session.get('https://api.gold-api.com/price/XAU', timeout=30)
        response.raise_for_status()
        data = response.json()
        price = float(data['price'])
        updated = pd.Timestamp(data['updatedAt'])
        if data['symbol'] != 'XAU' or data.get('currency','USD') != 'USD' or not 0 < price < float('inf') or updated.tzinfo is None:
            raise ValueError('Invalid quote')
        age = (now-updated).total_seconds()
        if age < -60:
            raise ValueError('Future quote timestamp')
        return {'source':'Gold-API', 'symbol':'XAU', 'currency':'USD', 'price':price,
                'provider_updated_at_utc':updated.isoformat(), 'observed_at_utc':now.isoformat(),
                'age_seconds':age, 'stale_over_120_seconds':age>120,
                'kind':'point_quote_NOT_OHLC'}
    except (requests.RequestException, ValueError, TypeError, KeyError):
        raise RuntimeError('Gold-API live quote unavailable or invalid') from None


def main():
    Path('output').mkdir(exist_ok=True)
    key = os.getenv('GOLD_API_KEY')
    if not key:
        raise RuntimeError('Missing GOLD_API_KEY repository secret')
    now = pd.Timestamp.now(tz='UTC')
    backend = GitHubState()
    state = backend.load()
    report_only = os.getenv('REPORT_ONLY') == 'true'
    state['requests'] = active_requests(state, now)
    budget = 0 if report_only else max(0, MAX_CALLS - len(state['requests']))
    tasks, windows = plan(state, now, budget)
    # Reserve the entire batch durably BEFORE requests, so killed jobs cannot
    # silently forget quota usage. Unused reservations are conservative.
    reservation_start = len(state['requests'])
    # Future placeholders cover the full job timeout if the runner is killed.
    reserved_until = now+pd.Timedelta(minutes=12)
    state['requests'].extend([reserved_until.isoformat()] * len(tasks))
    backend.save(state)
    errors = []
    with requests.Session() as session:
        for tf, start, end in tasks:
            try:
                candle = fetch_ohlc(session, key, start, end)
                state['bars'][tf][end.isoformat()] = candle
                state.setdefault('retry_after', {}).pop(tf+':'+end.isoformat(), None)
            except RuntimeError as exc:
                errors.append({'timeframe': tf, 'end_utc': end.isoformat(), 'error': str(exc)})
                # Auth/rate-limit failures stop the batch. Interval-specific
                # failures get a cooldown so they cannot block all backfill.
                if any(code in str(exc) for code in ('HTTP 401', 'HTTP 403', 'HTTP 429')):
                    break
                state.setdefault('retry_after', {})[tf+':'+end.isoformat()] = (now+pd.Timedelta(hours=24)).isoformat()
            time.sleep(2)
    # Use completion time for the entire batch: no next run can undercount
    # calls made after the batch's original start timestamp.
    completed_at = pd.Timestamp.now(tz='UTC').isoformat()
    state['requests'][reservation_start:] = [completed_at] * len(tasks)
    backend.save(state)
    report = make_report(state, now, windows)
    if not report_only:
        try:
            with requests.Session() as quote_session:
                observed = pd.Timestamp.now(tz='UTC')
                quote = fetch_latest_quote(quote_session, observed)
            state['latest_quote'] = quote
            backend.save_document('data/quotes/'+observed.strftime('%Y-%m-%d/%H-%M-%S')+'.json', quote)
            backend.save(state)
        except RuntimeError as exc:
            report['live_quote_error'] = str(exc)
    report['latest_quote'] = state.get('latest_quote')
    progress = acquisition_progress(state, now)
    report['history'] = progress
    report['training'] = {'status':'paused_histdata_fetch_gold_api_collection_only', 'source_mixing':False}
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
    backend.save_document('data/gold_collection_latest.json', report)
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
