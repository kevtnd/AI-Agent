"""Real HistData M1 bootstrap; source-separated offline research, never Gold-API data."""
import datetime as dt
import hashlib
import io
import json
import os
import re
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from agent import ny_close_bars
from cloud_run import MIN_COVERAGE, MINUTES, send_telegram
from gold_api_check import last_interval
from gold_collector import FRAMES, history_intervals
from training import run_training

BASE = 'https://www.histdata.com'


def decode_month(payload, year, month):
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        names = [name for name in archive.namelist() if name.lower().endswith('.csv')]
        if len(names) != 1 or not names[0].upper().startswith('DAT_ASCII_XAUUSD_M1_'):
            raise ValueError('Unexpected HistData archive instrument/format')
        data = pd.read_csv(io.BytesIO(archive.read(names[0])), sep=';', header=None,
                           names=['time','open','high','low','close','volume'])
    wall = pd.to_datetime(data.pop('time'), format='%Y%m%d %H%M%S', errors='raise')
    if not ((wall.dt.year == year) & (wall.dt.month == month)).all():
        raise ValueError('HistData returned wrong calendar month')
    # HistData explicitly specifies FIXED EST (UTC-5), not DST-aware New York.
    data.index = pd.DatetimeIndex(wall).tz_localize(dt.timezone(dt.timedelta(hours=-5))).tz_convert('UTC')
    values = data[['open','high','low','close']].astype(float)
    # Some monthly archives repeat an identical hour. Remove only exactly
    # identical records, record the count, and reject conflicting duplicates.
    original_count = len(data)
    data = data.reset_index().drop_duplicates().set_index('time')
    identical_removed = original_count-len(data)
    conflict = data.index.duplicated(keep=False)
    conflict_times = data.index[conflict].unique()
    # Quarantine ALL versions of a conflicting minute; never choose the value
    # that helps a model. Missing minutes remain missing and enter coverage QA.
    data = data.loc[~conflict].sort_index()
    if data.empty:
        raise ValueError('No unambiguous HistData M1 records remain')
    data.attrs['conflicting_minutes_quarantined'] = len(conflict_times)
    data.attrs['conflicting_timestamps_utc'] = [x.isoformat() for x in conflict_times]
    values = data[['open','high','low','close']].astype(float)
    data.attrs['identical_duplicate_rows_removed'] = identical_removed
    if not np.isfinite(values).all().all() or (values <= 0).any().any():
        raise ValueError('Invalid HistData prices')
    if ((values.low > values[['open','close']].min(axis=1)) |
        (values.high < values[['open','close']].max(axis=1))).any():
        raise ValueError('Invalid HistData OHLC ordering')
    data['spread'] = np.nan
    return data


def download_month(session, year, month, cache):
    path = Path(cache) / f'XAUUSD-{year}{month:02d}.zip'
    now = pd.Timestamp.now(tz='UTC')
    stable = (year, month) < (now.year, now.month)
    if stable and path.exists():
        payload = path.read_bytes()
        return decode_month(payload, year, month), hashlib.sha256(payload).hexdigest()
    url = f'{BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/XAUUSD/{year}/{month}'
    page = session.get(url, timeout=30)
    if page.status_code != 200:
        raise RuntimeError(f'HistData month page HTTP {page.status_code}: {year}-{month:02d}')
    form = re.search(r'<form[^>]+id="file_down"[\s\S]*?</form>', page.text)
    if form is None:
        raise RuntimeError(f'HistData download form missing: {year}-{month:02d}')
    fields = dict(re.findall(r'<input[^>]+name="([^"]+)"[^>]+value="([^"]*)"', form.group()))
    if fields.get('fxpair', '').upper() != 'XAUUSD':
        raise RuntimeError('Unexpected download form instrument')
    result = session.post(BASE+'/get.php', data=fields, headers={'Referer':url}, timeout=60)
    if result.status_code != 200 or not result.content.startswith(b'PK'):
        raise RuntimeError(f'HistData download failed HTTP {result.status_code}: {year}-{month:02d}')
    # Never log transient download-form tokens.
    frame = decode_month(result.content, year, month)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(result.content)
    return frame, hashlib.sha256(result.content).hexdigest()


def build_state(m1, now):
    # Select the latest complete NY session represented by the actual archive.
    cutoff = min(pd.Timestamp(now), m1.index.max()+pd.Timedelta(minutes=1))
    _, end = last_interval('D1', cutoff)
    while end.tz_convert('America/New_York').weekday() in (5,6):
        end = (end.tz_convert('America/New_York').tz_localize(None)-pd.Timedelta(days=1)).tz_localize('America/New_York').tz_convert('UTC')
    start = end-pd.DateOffset(years=1)
    if m1.index.min() > start:
        raise RuntimeError('Downloaded history does not cover a complete calendar year')
    window={'start_utc':start.isoformat(),'end_utc':end.isoformat(),'period':'one_calendar_year','frozen':True}
    state={'version':1,'source':'HistData','price_basis':'BID','bars':{tf:{} for tf in FRAMES},
           'requests':[],'history_window':window,'timezone_input':'fixed EST UTC-5; no DST'}
    progress={'window':window,'frames':{}}
    m1=m1[(m1.index>=start)&(m1.index<end)]
    quality={}
    for tf in FRAMES:
        bars=ny_close_bars(m1,tf)
        bars=bars[(bars.index>start)&(bars.index<=end)].copy()
        bars['coverage']=bars.m1_count/MINUTES[tf]
        expected=history_intervals(tf,window)
        expected_ends={e for _,e in expected}
        valid=bars[(bars.coverage>=MIN_COVERAGE[tf]) & bars.index.isin(expected_ends)]
        for stamp,row in valid.iterrows():
            state['bars'][tf][stamp.isoformat()]={k:float(row[k]) for k in ('open','high','low','close')}
            state['bars'][tf][stamp.isoformat()].update(end_utc=stamp.isoformat(),m1_count=int(row.m1_count),coverage=float(row.coverage))
        expected=history_intervals(tf,window)
        present=sum(e.isoformat() in state['bars'][tf] for _,e in expected)
        coverage=present/len(expected)
        # Offline files can have holidays. Expose every missing interval; do not
        # fabricate candles. Gate on high coverage, then drop labels across gaps.
        ready=coverage>=.90
        progress['frames'][tf]={'expected':len(expected),'collected':present,'missing':len(expected)-present,
                                'coverage':coverage,'complete':present==len(expected),'accepted_for_research':ready,
                                'criterion':'research gate: at least 90% expected session bars after per-bar M1 checks; missing bars and holidays are not filled'}
        quality[tf]={'raw_bars':len(bars),'accepted_bars':len(valid),'low_coverage_bars_removed':len(bars)-len(valid),
                     'missing_expected_end_utc':[e.isoformat() for _,e in expected if e.isoformat() not in state['bars'][tf]],
                     'worst_accepted_m1_coverage':float(valid.coverage.min()) if len(valid) else None}
    return state,progress,quality


def main():
    now=pd.Timestamp.now(tz='UTC')
    months=pd.period_range((now-pd.DateOffset(years=1,months=1)).strftime('%Y-%m'), now.strftime('%Y-%m'),freq='M')
    frames=[]
    manifest=[]
    with requests.Session() as session:
        for period in months:
            frame,digest=download_month(session,period.year,period.month,'cache/histdata')
            frames.append(frame)
            manifest.append({'month':str(period),'sha256_zip':digest,'m1_rows':len(frame),'identical_duplicate_rows_removed':frame.attrs.get('identical_duplicate_rows_removed',0),
                             'conflicting_minutes_quarantined':frame.attrs.get('conflicting_minutes_quarantined',0),
                             'conflicting_timestamps_utc':frame.attrs.get('conflicting_timestamps_utc',[]),
                             'first_utc':frame.index.min().isoformat(),'last_utc':frame.index.max().isoformat()})
            print(f'HistData {period}: {len(frame)} real M1 rows',flush=True)
            time.sleep(1)
    m1=pd.concat(frames).sort_index()
    if m1.index.has_duplicates:
        raise RuntimeError('Duplicate M1 timestamps across archives')
    state,progress,quality=build_state(m1,now)
    output=Path('output');output.mkdir(exist_ok=True)
    source_report={'source':'HistData','basis':'BID','files':manifest,'history':progress,'quality':quality,
                   'actual_latest_m1_utc':m1.index.max().isoformat(),'generated_at_utc':now.isoformat(),
                   'not_live_trading':True,'source_mixing':False}
    (output/'history_manifest.json').write_text(json.dumps(source_report,indent=2),encoding='utf-8')
    for tf in FRAMES:
        pd.DataFrame(list(state['bars'][tf].values())).sort_values('end_utc').to_csv(output/f'{tf}_HistData_ohlc.csv',index=False)
    report,model=run_training(state,progress)
    report['history_quality_manifest']='history_manifest.json'
    (output/'training_status.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    if os.getenv('GH_STATE_TOKEN'):
        from state_store import GitHubState
        backend=GitHubState(branch='histdata-research',source='HistData')
        # Initialize branch and previous metadata without mixing previous prices.
        previous=backend.load()
        state['archive_manifest']=manifest
        state['research_training']=report
        backend.save(state)
        if model is not None:
            backend.save_document('models/h1_direction_candidate.json',model)
        backend.save_document('research/history_manifest.json',source_report)
        backend.save_document('research/training_status.json',report)
    print(json.dumps({'history_window':state['history_window'],'coverage':progress['frames'],
                      'training_status':report['status'],'evaluation':report.get('evaluation')},indent=2),flush=True)
    if os.getenv('TELEGRAM_BOT_TOKEN') and os.getenv('TELEGRAM_CHAT_ID'):
        message=f'Forex Agent — offline historical research.\nSource: HistData BID (separate from live Gold-API).\nWindow: {state["history_window"]["start_utc"]} to {state["history_window"]["end_utc"]}\nTraining: {report["status"]}.\nNo live trade or order; see GitHub artifact for held-out metrics.'
        print('Telegram research status:',send_telegram(message,os.getenv('TELEGRAM_BOT_TOKEN'),os.getenv('TELEGRAM_CHAT_ID')))
    return 0 if model is not None else 2


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        Path('output').mkdir(exist_ok=True)
        Path('output/history_error.json').write_text(json.dumps({'status':'failed','error':str(exc),'model_trained':False}),encoding='utf-8')
        print('Historical research failed:',str(exc),file=sys.stderr)
        sys.exit(1)
