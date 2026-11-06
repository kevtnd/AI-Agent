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


def archive_request(session, url):
    page=session.get(url,timeout=30)
    if page.status_code!=200:
        raise RuntimeError(f'HistData page HTTP {page.status_code}')
    form=re.search(r'<form[^>]+id="file_down"[\s\S]*?</form>',page.text)
    if form is None:raise RuntimeError('HistData download form missing')
    fields=dict(re.findall(r'<input[^>]+name="([^\"]+)"[^>]+value="([^\"]*)"',form.group()))
    if fields.get('fxpair','').upper()!='XAUUSD':raise RuntimeError('Unexpected download instrument')
    response=session.post(BASE+'/get.php',data=fields,headers={'Referer':url},timeout=60)
    if response.status_code!=200 or not response.content.startswith(b'PK'):
        raise RuntimeError(f'HistData archive unavailable HTTP {response.status_code}')
    return response.content


def split_year_archive(payload, year, cache):
    """Preserve original annual ZIP; derive deterministic month ZIPs from exact CSV rows."""
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names=[n for n in z.namelist() if n.lower().endswith('.csv')]
        if len(names)!=1 or not names[0].upper().startswith(f'DAT_ASCII_XAUUSD_M1_{year}'):
            raise ValueError('Unexpected HistData annual instrument/archive')
        raw=z.read(names[0])
    groups={}
    for line in raw.splitlines(keepends=True):
        if not line.strip():continue
        if not line.startswith(str(year).encode()) or len(line)<15:
            raise ValueError('Wrong year or invalid annual CSV line')
        month=int(line[4:6])
        if not 1<=month<=12:raise ValueError('Invalid annual month')
        groups.setdefault(month,[]).append(line)
    if not groups:raise ValueError('Empty annual archive')
    cache=Path(cache);cache.mkdir(parents=True,exist_ok=True)
    digest=hashlib.sha256(payload).hexdigest()
    for month,lines in groups.items():
        path=cache/f'XAUUSD-{year}{month:02d}.zip'
        if path.exists():continue  # Never silently change a previously frozen raw snapshot.
        buf=io.BytesIO()
        with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED) as z:
            info=zipfile.ZipInfo(f'DAT_ASCII_XAUUSD_M1_{year}{month:02d}.csv',date_time=(1980,1,1,0,0,0))
            info.compress_type=zipfile.ZIP_DEFLATED
            z.writestr(info,b''.join(lines))
        # Validate before committing a derived monthly source to cache.
        decode_month(buf.getvalue(),year,month)
        path.write_bytes(buf.getvalue())
        path.with_suffix('.provenance.json').write_text(json.dumps({'derived_from_annual_archive':f'XAUUSD-{year}.zip',
            'annual_sha256':digest,'transform':'exact CSV row grouping by calendar month; no prices altered'}))


def download_month(session, year, month, cache):
    path=Path(cache)/f'XAUUSD-{year}{month:02d}.zip'
    now=pd.Timestamp.now(tz='UTC');stable=(year,month)<(now.year,now.month)
    annual=Path(cache)/f'XAUUSD-{year}.zip'
    if stable and not path.exists() and annual.exists():
        split_year_archive(annual.read_bytes(),year,cache)
    if stable and path.exists():
        payload=path.read_bytes()
        return decode_month(payload,year,month),hashlib.sha256(payload).hexdigest()
    url=f'{BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/XAUUSD/{year}/{month}'
    try:
        payload=archive_request(session,url)
        frame=decode_month(payload,year,month)
    except RuntimeError:
        if year>=now.year:raise
        # HistData often serves older years as a full-year ZIP, not monthly ZIPs.
        payload=archive_request(session,f'{BASE}/download-free-forex-historical-data/?/ascii/1-minute-bar-quotes/XAUUSD/{year}')
        annual.parent.mkdir(parents=True,exist_ok=True);annual.write_bytes(payload)
        split_year_archive(payload,year,cache)
        if not path.exists():raise RuntimeError(f'No month {year}-{month:02d} in annual archive')
        payload=path.read_bytes();frame=decode_month(payload,year,month)
    path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(payload)
    return frame,hashlib.sha256(payload).hexdigest()


def research_parameters():
    years=int(os.getenv('HISTDATA_YEARS','3'))
    warmup=int(os.getenv('HISTDATA_WARMUP_MONTHS','12'))
    if not 1<=years<=10 or not 0<=warmup<=24:
        raise ValueError('Unsupported history or warmup length')
    return years,warmup


def download_periods(now):
    years,warmup=research_parameters()
    return pd.period_range((now-pd.DateOffset(years=years,months=warmup+1)).strftime('%Y-%m'),
                           now.strftime('%Y-%m'),freq='M')


def research_window(m1, now, years):
    cutoff=min(pd.Timestamp(now),m1.index.max()+pd.Timedelta(minutes=1))
    _,end=last_interval('D1',cutoff)
    while end.tz_convert('America/New_York').weekday() in (5,6):
        end=(end.tz_convert('America/New_York').tz_localize(None)-pd.Timedelta(days=1)).tz_localize('America/New_York').tz_convert('UTC')
    start=end-pd.DateOffset(years=years)
    if m1.index.min()>start:
        raise RuntimeError('Downloaded history does not cover requested calendar years')
    return {'start_utc':start.isoformat(),'end_utc':end.isoformat(),
            'period':f'{years}_calendar_years','years':years,'frozen':True}


def build_state(m1, now):
    years,_=research_parameters()
    window=research_window(m1,now,years)
    start,end=map(pd.Timestamp,(window['start_utc'],window['end_utc']))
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
    months=download_periods(now)
    frames=[]
    manifest=[]
    deferred_months=[]
    with requests.Session() as session:
        for period in months:
            try:
                frame,digest=download_month(session,period.year,period.month,'cache/histdata')
            except RuntimeError as exc:
                if str(period)==now.strftime('%Y-%m') and str(exc).startswith('HistData archive unavailable HTTP 200') and frames:
                    deferred_months.append({'month':str(period),'reason':str(exc),'status':'unavailable_not_in_coverage'})
                    continue
                raise
            frames.append(frame)
            manifest.append({'month':str(period),'sha256_zip':digest,'m1_rows':len(frame),'identical_duplicate_rows_removed':frame.attrs.get('identical_duplicate_rows_removed',0),
                             'conflicting_minutes_quarantined':frame.attrs.get('conflicting_minutes_quarantined',0),
                             'conflicting_timestamps_utc':frame.attrs.get('conflicting_timestamps_utc',[]),
                             'first_utc':frame.index.min().isoformat(),'last_utc':frame.index.max().isoformat(),
                             'annual_provenance':json.loads(Path(f'cache/histdata/XAUUSD-{period.year}{period.month:02d}.provenance.json').read_text()) if Path(f'cache/histdata/XAUUSD-{period.year}{period.month:02d}.provenance.json').exists() else None})
            print(f'HistData {period}: {len(frame)} real M1 rows',flush=True)
            time.sleep(1)
    m1=pd.concat(frames).sort_index()
    if m1.index.has_duplicates:
        raise RuntimeError('Duplicate M1 timestamps across archives')
    state,progress,quality=build_state(m1,now)
    output=Path('output');output.mkdir(exist_ok=True)
    years,warmup=research_parameters()
    warmup_start=pd.Timestamp(progress['window']['start_utc'])-pd.DateOffset(months=warmup)
    if m1.index.min()>warmup_start:
        raise RuntimeError('Downloaded source does not cover requested warmup start')
    source_report={'warmup':{'start_utc':warmup_start.isoformat(),'end_utc':progress['window']['start_utc'],
                    'months':warmup,'excluded_from_performance':True},'source':'HistData','basis':'BID','files':manifest,'history':progress,'quality':quality,
                   'actual_latest_m1_utc':m1.index.max().isoformat(),'generated_at_utc':now.isoformat(),
                   'deferred_months':deferred_months,'not_live_trading':True,'source_mixing':False}
    (output/'history_manifest.json').write_text(json.dumps(source_report,indent=2),encoding='utf-8')
    for tf in FRAMES:
        pd.DataFrame(list(state['bars'][tf].values())).sort_values('end_utc').to_csv(output/f'{tf}_HistData_ohlc.csv',index=False)
    from research_reuse import cached_training
    report,model=cached_training(run_training,state,progress)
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
        try:
            print('Telegram research status:',send_telegram(message,os.getenv('TELEGRAM_BOT_TOKEN'),os.getenv('TELEGRAM_CHAT_ID')))
        except RuntimeError:
            # Notification transport must not invalidate completed research or cache save.
            warning={'status':'delivery_failed','research_results_preserved':True}
            (output/'notification_status.json').write_text(json.dumps(warning),encoding='utf-8')
            print('Telegram notification failed; research results preserved',file=sys.stderr)
    return 0 if model is not None else 2


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        Path('output').mkdir(exist_ok=True)
        Path('output/history_error.json').write_text(json.dumps({'status':'failed','error':str(exc),'model_trained':False}),encoding='utf-8')
        print('Historical research failed:',str(exc),file=sys.stderr)
        sys.exit(1)
