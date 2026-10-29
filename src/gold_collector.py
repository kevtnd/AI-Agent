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


def acquisition_stages(state, now):
    window = acquisition_window(state, now)
    if 'acquisition_stages' not in state:
        anchor = pd.Timestamp(window['end_utc'])
        month = anchor.normalize().replace(day=1)
        state['acquisition_stages'] = [
            {'name':'october_2026', 'start_utc':pd.Timestamp('2026-10-01T00:00Z').isoformat(),
             'fixed_end_utc':pd.Timestamp('2026-11-01T00:00Z').isoformat()},
            {'name':'three_months', 'start_utc':(anchor-pd.DateOffset(months=3)).isoformat()},
            {'name':'six_months', 'start_utc':window['start_utc']}]
    stages=[]
    for item in state['acquisition_stages']:
        end = pd.Timestamp(window['end_utc'])
        if 'fixed_end_utc' in item:
            end = min(end, pd.Timestamp(item['fixed_end_utc']))
        stages.append(dict(item, end_utc=end.isoformat()))
    # ATH must have a verified dated reference; a local-window maximum is not ATH.
    ath_start = os.getenv('GOLD_ATH_START_UTC')
    if ath_start:
        anchor = pd.Timestamp(ath_start)
        if anchor.tzinfo is None or anchor > pd.Timestamp(window['start_utc']):
            raise ValueError('ATH start must be timezone-aware and no later than six-month start')
        stages.append({'name':'ath_extension', 'start_utc':anchor.tz_convert('UTC').isoformat(),
                       'end_utc':window['end_utc']})
    return stages


def acquisition_progress(state, now):
    stages=acquisition_stages(state, now)
    summaries=[]
    for window in stages:
        result=history_progress(dict(state, history_window=window))
        summaries.append(dict(name=window['name'], **result))
    result=dict(summaries[-1])
    result['stages']=summaries
    result['active_stage']=next((x['name'] for x in summaries if x['missing_requests']), 'all_configured_stages_complete')
    result['ath_extension_status']='configured_verified_reference_required' if os.getenv('GOLD_ATH_START_UTC') else 'pending_verified_ATH_date'
    result['latest_closed_bar_utc']={tf:max(state['bars'][tf],default=None) for tf in FRAMES}
    result['oldest_closed_bar_utc']={tf:min(state['bars'][tf],default=None) for tf in FRAMES}
    result['continuous_coverage_claimed']=False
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
    budget = min(budget, MAX_CALLS * 2)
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
    for stage in acquisition_stages(state, now):
        archive = {tf: history_intervals(tf, stage) for tf in order}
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


def configured_keys(environ):
    keys=[]
    for name in ('GOLD_API_KEY', 'GOLD_API_KEY_2'):
        value=environ.get(name, '').strip()
        if value and value not in [v for _,v in keys]:
            keys.append((name, value))
    if not keys:
        raise RuntimeError('Missing Gold-API repository secrets')
    return keys


def key_budgets(state, keys, now, latest_report=None):
    """Separate-account ledgers, conservatively migrate unknown legacy usage."""
    labels=[label for label,_ in keys]
    if state.get('account_quota_version') != 2:
        legacy=active_requests(state,now)
        ledger={label:list(legacy) for label in labels}
        # The last report identifies keys for the most recent legacy batch.
        report=latest_report or {}
        attempts=report.get('credential_rotation',{}).get('attempts',[])
        batch_size=report.get('requests_reserved',0)
        if legacy and batch_size and len(attempts)==batch_size:
            stamp=max(legacy)
            if legacy.count(stamp)==batch_size:
                unknown=[x for x in legacy if x!=stamp]
                for label in labels:
                    ledger[label]=unknown+[stamp for a in attempts if a.get('key_label')==label]
                state['successful_requests']=[{'at':stamp,'key_label':a['key_label']}
                    for a in attempts if a.get('status')=='ok']
        state['requests_by_key']=ledger
        state['account_quota_version']=2
    ledger=state['requests_by_key']
    for label in labels:
        ledger[label]=active_requests({'requests':ledger.get(label,[])},now)
    return {label:max(0,MAX_CALLS-len(ledger[label])) for label in labels}


def assign_keys(keys, budgets, cursor, count):
    assigned=[];remaining=dict(budgets)
    for _ in range(count):
        for _ in range(len(keys)):
            label=keys[cursor%len(keys)][0];cursor+=1
            if remaining[label]>0:
                assigned.append(label);remaining[label]-=1;break
        else:break
    return assigned


def collect_batch(session, state, tasks, keys, backend, now, assignments=None):
    """Alternate credentials without multiplying an unverified account quota.
    Stop ALL keys on 429 rather than trying another key around a shared limit.
    """
    errors=[];attempts=[]
    cursor=int(state.get('key_cursor',0))
    for i,(tf,start,end) in enumerate(tasks):
        label,key=keys[cursor % len(keys)] if assignments is None else next(k for k in keys if k[0]==assignments[i])
        cursor+=1
        state['key_cursor']=cursor
        # Save cursor before request, so restarts do not always choose key 1.
        backend.save(state)
        try:
            candle=fetch_ohlc(session,key,start,end)
            state['bars'][tf][end.isoformat()]=candle
            state.setdefault('retry_after',{}).pop(tf+':'+end.isoformat(),None)
            attempts.append({'key_label':label,'timeframe':tf,'end_utc':end.isoformat(),'status':'ok'})
            state.setdefault('successful_requests',[]).append({'at':pd.Timestamp.now(tz='UTC').isoformat(),'key_label':label})
        except RuntimeError as exc:
            error=str(exc)
            errors.append({'key_label':label,'timeframe':tf,'end_utc':end.isoformat(),'error':error})
            attempts.append({'key_label':label,'timeframe':tf,'end_utc':end.isoformat(),'status':'failed'})
            if any(code in error for code in ('HTTP 401','HTTP 403','HTTP 429')):
                break
            cooldown=pd.Timedelta(minutes=15) if 'network' in error or 'HTTP 5' in error else pd.Timedelta(hours=24)
            state.setdefault('retry_after',{})[tf+':'+end.isoformat()]=(now+cooldown).isoformat()
        time.sleep(2)
    return errors,attempts


def main():
    Path('output').mkdir(exist_ok=True)
    keys = configured_keys(os.environ)
    now = pd.Timestamp.now(tz='UTC')
    backend = GitHubState()
    state = backend.load()
    report_only = os.getenv('REPORT_ONLY') == 'true'
    previous_report=None
    if state.get('account_quota_version') != 2:
        import base64
        path='data/gold_collection_latest.json'
        # Zero-request reports may overwrite the latest successful batch.
        # Walk its committed history only during migration to recover key labels.
        history=backend.request('GET','/commits',params={'sha':backend.branch,'path':path,'per_page':10})
        if history.status_code==200:
            for commit in history.json():
                response=backend.request('GET','/contents/'+path,params={'ref':commit['sha']})
                if response.status_code!=200:
                    continue
                candidate=json.loads(base64.b64decode(response.json()['content']))
                attempts=candidate.get('credential_rotation',{}).get('attempts',[])
                if attempts and len(attempts)==candidate.get('requests_reserved'):
                    previous_report=candidate
                    break
    budgets=key_budgets(state,keys,now,previous_report)
    state['requests'] = active_requests(state, now)
    budget = 0 if report_only else sum(budgets.values())
    tasks, windows = plan(state, now, budget)
    # Reserve the entire batch durably BEFORE requests, so killed jobs cannot
    # silently forget quota usage. Unused reservations are conservative.
    assignments=assign_keys(keys,budgets,int(state.get('key_cursor',0)),len(tasks))
    tasks=tasks[:len(assignments)]
    reservation_start = len(state['requests'])
    key_starts={label:len(state['requests_by_key'][label]) for label,_ in keys}
    # Future placeholders cover the full job timeout if the runner is killed.
    reserved_until = now+pd.Timedelta(minutes=12)
    state['requests'].extend([reserved_until.isoformat()] * len(tasks))
    for label in assignments:
        state['requests_by_key'][label].append(reserved_until.isoformat())
    backend.save(state)
    with requests.Session() as session:
        errors, attempts = collect_batch(session,state,tasks,keys,backend,now,assignments)
    # Use completion time for the entire batch: no next run can undercount
    # calls made after the batch's original start timestamp.
    completed_at = pd.Timestamp.now(tz='UTC').isoformat()
    state['requests'][reservation_start:] = [completed_at] * len(tasks)
    for label,_ in keys:
        state['requests_by_key'][label][key_starts[label]:]=[completed_at]*assignments.count(label)
    state['successful_requests']=[x for x in state.get('successful_requests',[]) if (pd.Timestamp(completed_at)-pd.Timestamp(x['at'])).total_seconds()<3605]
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
    report['training'] = {'status':'separate_histdata_research_enabled', 'source_mixing':False}
    for tf in FRAMES:
        rows = list(state['bars'][tf].values())
        if rows:
            pd.DataFrame(rows).sort_values('end_utc').to_csv(Path('output') / f'{tf}_source_ohlc.csv', index=False)
    report['credential_rotation']={'configured_distinct_keys':len(keys),'next_key_label':keys[int(state.get('key_cursor',0)) % len(keys)][0],
        'global_hourly_limit':MAX_CALLS*len(keys),'per_account_hourly_limit':MAX_CALLS,
        'quota_scope':'separate_accounts_user_confirmed','independent_capacity_observed':len(state.get('successful_requests',[]))>MAX_CALLS,
        'successful_requests_last_hour':len(state.get('successful_requests',[])),
        'reservations_by_key':{label:len(state['requests_by_key'][label]) for label,_ in keys},'attempts':attempts}
    report.update(requests_reserved=len(tasks), requests_in_quota_window=len(state['requests']), errors=errors)
    report['collection_diagnostics'] = {
        'report_only': report_only,
        'available_budget_by_account': budgets,
        'planned_requests': len(tasks),
        'attempted_requests': len(attempts),
        'idle_reason': ('report_only' if report_only else
                        'account_quota_exhausted' if budget == 0 else
                        'no_eligible_missing_intervals' if not tasks else None),
    }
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
