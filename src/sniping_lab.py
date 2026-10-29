"""Exploratory M5/M15/M30 TP-before-SL model comparison on REAL HistData M1.
Execution costs are scenarios, not observed broker costs. No live inference/orders.
"""
import base64
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from agent import tdi, ny_close_bars
from sessions import session_features

HORIZON_MINUTES = 60
RRS = (3., 5., 8.)
STOP_ATR_FRACTIONS = (.25, .50)
COST_SCENARIOS = (.20, .50, 1.00)  # round-trip USD/oz PRICE cost; not dollars at risk/account PnL
MIN_VALIDATION_TRADES = 100
PROBABILITY_THRESHOLDS = (.15, .20, .25, .30, .40, .50, .60, .70)
MODELS = ('logistic', 'lightgbm', 'catboost')


def features_from_m1(m1, minutes):
    grouped=m1.resample(f'{minutes}min',label='right',closed='left')
    bars=grouped.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'})
    bars['count']=grouped.close.count()
    # Narrow-stop research rejects any entry candle missing a minute.
    bars=bars[bars['count']==minutes].copy()
    bars=tdi(bars)
    previous=bars.close.shift()
    tr=pd.concat([bars.high-bars.low,(bars.high-previous).abs(),(bars.low-previous).abs()],axis=1).max(axis=1)
    bars['atr']=tr.rolling(14).mean()
    data=pd.DataFrame(index=bars.index)
    for name in ('rsi','green','red','yellow'):
        data[name]=bars[name]
    data['green_red']=bars.green-bars.red
    for lag in (1,3,6,12):data[f'return_{lag}']=bars.close.pct_change(lag,fill_method=None)
    data['body_atr']=(bars.close-bars.open)/bars.atr
    data['range_atr']=(bars.high-bars.low)/bars.atr
    data['volatility_12']=bars.close.pct_change(fill_method=None).rolling(12).std()
    # Prior swing levels are strictly lagged; no centered/fractal future information.
    data['distance_prior_high_atr']=(bars.close-bars.high.shift().rolling(12).max())/bars.atr
    data['distance_prior_low_atr']=(bars.close-bars.low.shift().rolling(12).min())/bars.atr
    data=data.join(session_features(data.index))
    for tf in ('H1','H4'):
        higher=ny_close_bars(m1,tf)
        higher=higher[higher.m1_count >= (48 if tf=='H1' else 168)]
        higher=tdi(higher)
        context=pd.DataFrame({f'{tf}_rsi':higher.rsi,f'{tf}_green_red':higher.green-higher.red},index=higher.index)
        data=pd.merge_asof(data,context,left_index=True,right_index=True,direction='backward')
    data['atr_price']=bars.atr
    data=data.replace([np.inf,-np.inf],np.nan).dropna()
    data=data[data.atr_price>0]
    # All features precede the next M1 open at this decision timestamp.
    return data


def label_events(m1, features, stop_fraction, rr, horizon=HORIZON_MINUTES):
    """Exact observed M1 grid only; ambiguous TP/SL minute conservatively loses.
    Neither M1 ordering nor a fixed cost scenario is a broker fill reconstruction.
    """
    if len(m1) < horizon:
        return pd.DataFrame()
    index=m1.index
    times=index.asi8
    positions=index.get_indexer(features.index)
    valid=(positions>=0)&(positions+horizon<=len(m1))
    safe=np.clip(positions,0,max(0,len(m1)-horizon))
    valid &= times[safe+horizon-1]-times[safe] == (horizon-1)*60_000_000_000
    features=features.iloc[np.flatnonzero(valid)].copy()
    positions=positions[valid]
    values={c:m1[c].to_numpy(dtype=float) for c in ('open','high','low','close')}
    events=[]
    for begin in range(0,len(features),3000):
        block=features.iloc[begin:begin+3000]
        pos=positions[begin:begin+len(block)]
        offsets=pos[:,None]+np.arange(horizon)[None,:]
        high,low=values['high'][offsets],values['low'][offsets]
        entry=values['open'][pos]
        width=block.atr_price.to_numpy()*stop_fraction
        for side in (1,-1):
            tp=entry+side*rr*width
            sl=entry-side*width
            stop_hits=low<=sl[:,None] if side==1 else high>=sl[:,None]
            tp_hits=high>=tp[:,None] if side==1 else low<=tp[:,None]
            stop_at=np.where(stop_hits.any(axis=1),stop_hits.argmax(axis=1),horizon)
            tp_at=np.where(tp_hits.any(axis=1),tp_hits.argmax(axis=1),horizon)
            tie=(stop_at==tp_at)&(stop_at<horizon)
            win=tp_at<stop_at
            stop=(stop_at<=tp_at)&(stop_at<horizon)
            exit_offset=np.minimum(np.minimum(stop_at,tp_at),horizon-1)
            # Stops gapped at minute open get the worse observed open; no perfect stop fill.
            stop_open=values['open'][pos+exit_offset]
            stop_fill=np.minimum(sl,stop_open) if side==1 else np.maximum(sl,stop_open)
            exit_price=np.where(win,tp,np.where(stop,stop_fill,values['close'][pos+horizon-1]))
            frame=block.copy()
            frame['side']=side
            frame['entry_utc']=block.index
            frame['exit_utc']=index[pos+exit_offset]+pd.Timedelta(minutes=1)
            frame['label_end']=index[pos+horizon-1]+pd.Timedelta(minutes=1)
            frame['entry_bid_proxy']=entry
            frame['stop_distance_price']=width
            frame['gross_r']=side*(exit_price-entry)/width
            frame['tp_before_sl']=win.astype(int)
            frame['ambiguous_minute']=tie
            frame['timed_out']=~(win|stop)
            events.append(frame)
    if not events:return pd.DataFrame()
    return pd.concat(events).sort_values(['entry_utc','side'],kind='stable').reset_index(drop=True)


def choose_nonoverlapping(events, probability, threshold):
    frame=events.copy()
    frame['probability']=probability
    frame=frame[frame.probability>=threshold]
    # At any entry timestamp choose one side using probability ONLY, never future R.
    frame=frame.sort_values(['entry_utc','probability','side'],ascending=[True,False,False],kind='stable').drop_duplicates('entry_utc')
    selected=[]
    busy_until=None
    for idx,row in frame.iterrows():
        if busy_until is None or row.entry_utc>=busy_until:
            selected.append(idx)
            busy_until=row.exit_utc
    return frame.loc[selected].copy()


def trade_metrics(trades, cost):
    if len(trades)==0:return {'trades':0,'expectancy_r':None,'net_r':0.,'max_drawdown_r':0.,'profit_factor':None}
    r=trades.gross_r.to_numpy()-cost/trades.stop_distance_price.to_numpy()
    equity=np.r_[0.,r.cumsum()]
    positive=r[r>0];negative=r[r<0]
    gains=positive.sum();losses=-negative.sum()
    return {'trades':len(trades),'net_win_rate':float((r>0).mean()),
            'tp_hit_rate':float(trades.tp_before_sl.mean()),'expectancy_r':float(r.mean()),'net_r':float(r.sum()),
            'max_drawdown_r':float((np.maximum.accumulate(equity)-equity).max()),
            'profit_factor':float(gains/losses) if losses>0 else None,
            'realized_average_win_loss_r_ratio':float(positive.mean()/(-negative.mean())) if len(positive) and len(negative) else None,
            'ambiguous_minute_rate':float(trades.ambiguous_minute.mean()),'timeout_rate':float(trades.timed_out.mean()),
            'median_stop_distance_usd_per_oz':float(trades.stop_distance_price.median()),
            'round_trip_cost_usd_per_oz_ASSUMED':cost}


def split_events(events):
    # Unique decision timestamps keep opposing sides in the SAME split.
    times=pd.DatetimeIndex(events.entry_utc.unique()).sort_values()
    cut1,cut2,cut3=times[int(len(times)*.45)],times[int(len(times)*.60)],times[int(len(times)*.80)]
    fitting=events[(events.entry_utc<cut1)&(events.label_end<cut1)]
    calibration=events[(events.entry_utc>=cut1)&(events.entry_utc<cut2)&(events.label_end<cut2)]
    validation=events[(events.entry_utc>=cut2)&(events.entry_utc<cut3)&(events.label_end<cut3)]
    test=events[events.entry_utc>=cut3]
    return fitting,calibration,validation,test


def estimator(name):
    if name=='logistic':
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(),LogisticRegression(C=.1,max_iter=1000,random_state=42))
    if name=='lightgbm':
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=150,num_leaves=15,max_depth=4,min_child_samples=100,
                              learning_rate=.03,reg_lambda=10.,n_jobs=2,random_state=42,verbosity=-1,deterministic=True,force_col_wise=True)
    if name=='catboost':
        from catboost import CatBoostClassifier
        return CatBoostClassifier(iterations=150,depth=4,learning_rate=.03,l2_leaf_reg=10.,
                                  thread_count=2,random_seed=42,verbose=False,allow_writing_files=False)
    raise ValueError('Unknown estimator')


def logit(probability):
    p=np.clip(probability,1e-6,1-1e-6)
    return np.log(p/(1-p)).reshape(-1,1)


def fit_candidate(name, events, features):
    from sklearn.linear_model import LogisticRegression
    fitting,calibration,validation,test=split_events(events)
    for block in (fitting,calibration):
        if len(block)<200 or block.tp_before_sl.nunique()<2:
            return None
    model=estimator(name).fit(fitting[features],fitting.tp_before_sl)
    # Calibration uses a chronologically later training segment, never validation/test.
    calibrator=LogisticRegression(C=1.,max_iter=500).fit(logit(model.predict_proba(calibration[features])[:,1]),calibration.tp_before_sl)
    probability=calibrator.predict_proba(logit(model.predict_proba(validation[features])[:,1]))[:,1]
    best=None
    for threshold in PROBABILITY_THRESHOLDS:
        trades=choose_nonoverlapping(validation,probability,threshold)
        metrics=trade_metrics(trades,.50)
        if metrics['trades']<MIN_VALIDATION_TRADES:continue
        # Prespecified conservative score, not max R:R or test win rate.
        score=metrics['expectancy_r']-.1*metrics['max_drawdown_r']/math.sqrt(metrics['trades'])
        if best is None or score>best['selection_score']:
            best={'threshold':threshold,'validation':metrics,'selection_score':float(score)}
    if best is None:return None
    return dict(best,model=model,calibrator=calibrator,test=test,
                features=features,calibration_rows=len(calibration),fit_rows=len(fitting))


def prepare_real_snapshot():
    import time
    import requests
    from history_bulk import download_month, build_state, download_periods, research_parameters
    now=pd.Timestamp.now(tz='UTC')
    periods=download_periods(now)
    frames=[];files=[]
    with requests.Session() as session:
        for period in periods:
            frame,digest=download_month(session,period.year,period.month,'cache/histdata')
            frames.append(frame)
            files.append({'month':str(period),'sha256_zip':digest,'m1_rows':len(frame)})
            time.sleep(1)
    m1=pd.concat(frames).sort_index()
    if m1.index.has_duplicates:raise RuntimeError('Duplicate M1 across snapshot months')
    state,progress,quality=build_state(m1,now)
    if not all(progress['frames'][tf]['accepted_for_research'] for tf in ('M15','H1','H4')):
        raise RuntimeError('Historical source failed research coverage gate')
    Path('output').mkdir(exist_ok=True)
    _,warmup=research_parameters()
    warmup_start=pd.Timestamp(progress['window']['start_utc'])-pd.DateOffset(months=warmup)
    if m1.index.min()>warmup_start:raise RuntimeError('Source does not cover requested warmup')
    Path('output/history_manifest.json').write_text(json.dumps({'warmup':{'start_utc':warmup_start.isoformat(),
        'end_utc':progress['window']['start_utc'],'months':warmup,'excluded_from_performance':True},'source':'HistData','basis':'BID','files':files,
        'history':progress,'quality':quality,'not_live_trading':True,'source_mixing':False}),encoding='utf-8')


def load_real_m1(include_warmup=False):
    from history_bulk import decode_month
    manifest=json.loads(Path('output/history_manifest.json').read_text())
    frames=[]
    for source in manifest['files']:
        year,month=map(int,source['month'].split('-'))
        payload=Path(f'cache/histdata/XAUUSD-{year}{month:02d}.zip').read_bytes()
        if hashlib.sha256(payload).hexdigest()!=source['sha256_zip']:
            raise RuntimeError('Raw archive does not match the recorded historical snapshot')
        frames.append(decode_month(payload,year,month))
    m1=pd.concat(frames).sort_index()
    window=manifest['history']['window']
    begin=manifest.get('warmup',{}).get('start_utc',window['start_utc']) if include_warmup else window['start_utc']
    m1=m1[(m1.index>=pd.Timestamp(begin))&(m1.index<pd.Timestamp(window['end_utc']))]
    if m1.index.has_duplicates:raise RuntimeError('Duplicate historical minutes')
    return m1,manifest


def main():
    output=Path('output/sniping');output.mkdir(parents=True,exist_ok=True)
    if not Path('output/history_manifest.json').exists():prepare_real_snapshot()
    m1,manifest=load_real_m1()
    leaderboard=[];finalists=[]
    for minutes in (5,15,30):
        data=features_from_m1(m1,minutes)
        names=[c for c in data if c!='atr_price']+['side']
        best=None
        for fraction in STOP_ATR_FRACTIONS:
            for rr in RRS:
                events=label_events(m1,data,fraction,rr)
                if len(events)<2000:continue
                for name in MODELS:
                    candidate=fit_candidate(name,events,names)
                    record={'timeframe':f'M{minutes}','model':name,'stop_atr_fraction':fraction,'nominal_rr':rr}
                    if candidate is None:
                        leaderboard.append(dict(record,status='insufficient_calibration_or_validation_trades'));continue
                    record.update(status='evaluated_on_validation_only',threshold=candidate['threshold'],
                                  selection_score=candidate['selection_score'],**candidate['validation'])
                    leaderboard.append(record)
                    print(json.dumps(record),flush=True)
                    if best is None or candidate['selection_score']>best['selection_score']:
                        best=dict(candidate,configuration=record)
        if best is not None and best['selection_score'] > 0:finalists.append(best)
    pd.DataFrame(leaderboard).to_csv(output/'validation_leaderboard.csv',index=False)
    report={'kind':'exploratory_simulation_on_real_prices_NOT_realized_returns',
            'source':'HistData BID M1','window':manifest['history']['window'],
            'source_coverage':manifest['history']['frames'],
            'source_manifest_sha256':hashlib.sha256(Path('output/history_manifest.json').read_bytes()).hexdigest(),
            'target':'TP before SL within 60 observed M1 minutes','real_broker_execution_verified':False,
            'model_count':len(MODELS),'configuration_count':len(leaderboard),
            'probability_thresholds':PROBABILITY_THRESHOLDS,'maximum_validation_trials':len(MODELS)*3*len(RRS)*len(STOP_ATR_FRACTIONS)*len(PROBABILITY_THRESHOLDS),
            'costs_are_ASSUMED_not_observed':True,'horizon_minutes':HORIZON_MINUTES,
            'stop_atr_fractions_ASSUMED':STOP_ATR_FRACTIONS,'nominal_rr_grid':RRS,
            'selection':'validation only; max expectancy_R - 0.1*drawdown_R/sqrt(n), at least 100 nonoverlapping validation trades',
            'historical_holdout_previously_inspected':True,'auto_trading':False,'production_inference_enabled':False,
            'limitations':['No actual broker ASK/spread/slippage/fees or stop-distance constraints supplied.',
                           'Stops are ATR scenarios, not the user\'s measured stop placement.',
                           'All 60 future minutes must be present; excluded missing windows can bias the sample.',
                           'Intraminute TP/SL order is unknown; ties conservatively lose.',
                           'A fixed round-trip BID proxy cost is NOT bid/ask execution reconstruction.',
                           'Many model/settings trials can overfit validation; no universal highest-win-rate model is established.',
                           'This historical holdout is reused; unseen future validation and tick quotes are required.'],
            'finalists':[]}
    if finalists:
        # Rank before seeing ANY test result. Do not reselect after test metrics.
        finalists.sort(key=lambda x:x['selection_score'],reverse=True)
        report['validation_selected_candidate']=finalists[0]['configuration']
        for rank,candidate in enumerate(finalists):
            test=candidate['test'];proba=candidate['calibrator'].predict_proba(logit(candidate['model'].predict_proba(test[candidate['features']])[:,1]))[:,1]
            trades=choose_nonoverlapping(test,proba,candidate['threshold'])
            config=candidate['configuration']
            trades.to_csv(output/f'{config["timeframe"]}_simulated_test_trades.csv',index=False)
            stem=output/f'{config["timeframe"]}_{config["model"]}_research_candidate'
            model=candidate['model']
            if config['model']=='catboost':model.save_model(str(stem)+'.cbm')
            elif config['model']=='lightgbm':model.booster_.save_model(str(stem)+'.txt')
            else:
                scaler,lr=model.steps[0][1],model.steps[1][1]
                Path(str(stem)+'.json').write_text(json.dumps({'mean':scaler.mean_.tolist(),'scale':scaler.scale_.tolist(),'coef':lr.coef_.tolist(),'intercept':lr.intercept_.tolist()}))
            Path(str(stem)+'_calibration.json').write_text(json.dumps({'features':candidate['features'],
                'calibration_coef':candidate['calibrator'].coef_.tolist(),'calibration_intercept':candidate['calibrator'].intercept_.tolist(),
                'configuration':config,'auto_trading':False,'production_inference_enabled':False}))
            result={'configuration':config,'validation_rank_before_test':rank+1,
                    'test_cost_sensitivity':{str(cost):trade_metrics(trades,cost) for cost in COST_SCENARIOS}}
            report['finalists'].append(result)
        selected=report['finalists'][0]
        result=selected['test_cost_sensitivity']['0.5']
        report['status']='research_candidate_only' if result['expectancy_r'] is not None and result['expectancy_r']>0 else 'no_positive_test_edge_at_assumed_base_cost'
    else:report['status']='no_candidate_passed_positive_validation_score_and_minimum_trade_count'
    (output/'sniping_report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    if os.getenv('GH_STATE_TOKEN'):
        from state_store import GitHubState
        backend=GitHubState(branch='histdata-research',source='HistData');backend.load()
        backend.save_document('research/sniping_report.json',report)
    return 0


if __name__=='__main__':
    try:sys.exit(main())
    except Exception as exc:
        Path('output/sniping').mkdir(parents=True,exist_ok=True)
        Path('output/sniping/error.json').write_text(json.dumps({'status':'failed','error':str(exc),'real_broker_execution_verified':False}))
        raise
