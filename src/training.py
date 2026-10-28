"""Chronological H1 direction baseline; real source data required by production gate."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from agent import tdi

TRAIN_FRAMES = ('H1', 'H4', 'D1')
MIN_SAMPLES = 600


def frame(state, tf, window):
    start, end = pd.Timestamp(window['start_utc']), pd.Timestamp(window['end_utc'])
    records = list(state['bars'][tf].values())
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    df.index = pd.to_datetime(df.end_utc, utc=True)
    df = df.sort_index()
    df = df[(df.index > start) & (df.index <= end)]
    numeric = df[['open','high','low','close']].astype(float)
    if df.index.has_duplicates or not np.isfinite(numeric).all().all() or (numeric <= 0).any().any():
        raise ValueError('Invalid source OHLC or duplicate timestamps')
    if ((numeric.low > numeric[['open','close']].min(axis=1)) |
        (numeric.high < numeric[['open','close']].max(axis=1))).any():
        raise ValueError('Invalid source OHLC ordering')
    return numeric


def build_features(state, window):
    frames = {tf: frame(state, tf, window) for tf in TRAIN_FRAMES}
    if any(x.empty for x in frames.values()):
        return pd.DataFrame(), []
    h1 = tdi(frames['H1'])
    x = pd.DataFrame(index=h1.index)
    features = []
    for tf in TRAIN_FRAMES:
        source = h1 if tf == 'H1' else tdi(frames[tf])
        cols = source[['rsi','green','red','yellow']].copy()
        cols.columns = [f'{tf}_{c}' for c in cols]
        cols[f'{tf}_green_red'] = source.green - source.red
        cols[f'{tf}_observed_end'] = cols.index
        # At time t only candles ending at/before t can enter features.
        x = pd.merge_asof(x, cols, left_index=True, right_index=True, direction='backward')
        observed = x.pop(f'{tf}_observed_end')
        age_key = f'{tf}_age_hours'
        x[age_key] = (pd.Series(x.index, index=x.index) - observed).dt.total_seconds()/3600
        features.extend(c for c in cols.columns if not c.endswith('_observed_end'))
        features.append(age_key)
        max_age = {'H1':0, 'H4':96, 'D1':120}[tf]
        x.loc[x[age_key] > max_age, list(c for c in cols.columns if not c.endswith('_observed_end'))] = np.nan
    for lag in (1, 3, 6, 12, 24):
        key = f'return_{lag}'
        x[key] = h1.close.pct_change(lag, fill_method=None)
        features.append(key)
    x['range_fraction'] = (h1.high-h1.low)/h1.close
    x['body_fraction'] = (h1.close-h1.open)/h1.open
    x['volatility_24'] = h1.close.pct_change(fill_method=None).rolling(24).std()
    features += ['range_fraction','body_fraction','volatility_24']
    local = x.index.tz_convert('America/New_York')
    # Cyclical calendar encoding; no claim of learned annual seasonality from one year.
    for name, values, period in [('hour_ny', local.hour, 24), ('weekday_ny', local.dayofweek, 7),
                                 ('month_ny', local.month-1, 12)]:
        x[name+'_sin'] = np.sin(2*np.pi*values/period)
        x[name+'_cos'] = np.cos(2*np.pi*values/period)
        features += [name+'_sin', name+'_cos']
    x['month_end'] = local.is_month_end.astype(int)
    x['dst_ny'] = [int(t.dst().total_seconds() != 0) for t in local]
    features += ['month_end', 'dst_ny']
    from sessions import session_features
    session_data = session_features(x.index)
    x = x.join(session_data)
    features.extend(session_data.columns)
    next_close = h1.close.shift(-1)
    x['forward_return'] = next_close/h1.close - 1
    x['label_end'] = pd.Series(h1.index, index=h1.index).shift(-1)
    x['target'] = np.where(next_close.notna(), (next_close > h1.close).astype(int), np.nan)
    # Drop labels across missing expected trading H1 intervals (weekends are
    # explicitly skipped by the session calendar). No interpolation of holidays.
    from gold_collector import history_intervals
    expected = sorted(end for _, end in history_intervals('H1', window))
    successors = dict(zip(expected[:-1], expected[1:]))
    expected_next = pd.Series([successors.get(t, pd.NaT) for t in x.index], index=x.index)
    x = x[x.label_end == expected_next]
    x = x.replace([np.inf,-np.inf], np.nan).dropna(subset=features+['target','label_end'])
    return x, features


def chronological_splits(dataset):
    n = len(dataset)
    a, b = int(n*.6), int(n*.8)
    train = dataset.iloc[:a]
    validation = dataset.iloc[a:b]
    test = dataset.iloc[b:]
    # Purge labels that touch or cross the next block's first feature timestamp.
    train = train[train.label_end < validation.index[0]]
    validation = validation[validation.label_end < test.index[0]]
    return train, validation, test


def fit_and_evaluate(dataset, features):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, log_loss, roc_auc_score
    from sklearn.model_selection import TimeSeriesSplit
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    import sklearn
    train, validation, test = chronological_splits(dataset)
    if train.target.nunique() < 2 or train.target.value_counts().min() < 10:
        return {'status': 'blocked', 'reason': 'Insufficient examples in both training classes'}, None
    def estimator():
        return make_pipeline(StandardScaler(), LogisticRegression(C=1., max_iter=1000, random_state=42))
    def scores(y, probability):
        result = {'n':len(y), 'accuracy':float(accuracy_score(y, probability >= .5)),
                  'balanced_accuracy':float(balanced_accuracy_score(y, probability >= .5)) if len(set(y)) == 2 else None,
                  'log_loss':float(log_loss(y, probability, labels=[0,1]))}
        result['roc_auc'] = float(roc_auc_score(y, probability)) if len(set(y)) == 2 else None
        return result
    folds = []
    for i, (tr, va) in enumerate(TimeSeriesSplit(n_splits=3, gap=1).split(train)):
        trdata, vadata = train.iloc[tr], train.iloc[va]
        trdata = trdata[trdata.label_end < vadata.index[0]]
        if trdata.target.nunique() < 2:
            folds.append({'fold':i+1, 'status':'single_class_skipped'})
            continue
        model = estimator().fit(trdata[features], trdata.target.astype(int))
        folds.append({'fold':i+1, 'train_end':trdata.index[-1].isoformat(),
                      'evaluation_start':vadata.index[0].isoformat(),
                      **scores(vadata.target, model.predict_proba(vadata[features])[:,1])})
    fitted = estimator().fit(train[features], train.target.astype(int))
    seasonal_names = ('hour_ny_', 'weekday_ny_', 'month_ny_')
    nonseasonal = [c for c in features if not c.startswith(seasonal_names + ('session_',)) and c not in ('month_end','dst_ny')]
    no_calendar = estimator().fit(train[nonseasonal], train.target.astype(int)) if nonseasonal else None
    without_sessions = [c for c in features if not c.startswith('session_')]
    no_sessions = estimator().fit(train[without_sessions], train.target.astype(int)) if without_sessions else None
    evaluation = {}
    base_rate = float(train.target.mean())
    for name, block in [('validation',validation), ('test',test)]:
        probability = fitted.predict_proba(block[features])[:,1]
        evaluation[name] = {'model':scores(block.target, probability),
                            'training_base_rate_baseline':scores(block.target, np.full(len(block), base_rate))}
        if no_calendar is not None:
            evaluation[name]['without_calendar_features'] = scores(block.target, no_calendar.predict_proba(block[nonseasonal])[:,1])
        if no_sessions is not None:
            evaluation[name]['without_session_features'] = scores(block.target, no_sessions.predict_proba(block[without_sessions])[:,1])
    probability = pd.Series(fitted.predict_proba(test[features])[:,1], index=test.index)
    from sessions import session_features, session_regimes, REPORT_FLAGS, report_specification
    test_sessions = session_features(test.index)
    heldout_sessions = {}
    for flag in REPORT_FLAGS:
        block = test.loc[test_sessions[flag] == 1]
        if len(block):
            result = scores(block.target, probability.loc[block.index].to_numpy())
            result.update(small_sample=len(block)<100,
                          training_rows=int(session_features(train.index)[flag].sum()))
        else:
            result = {'n':0, 'small_sample':True, 'status':'no_test_rows'}
        heldout_sessions[flag.removeprefix('session_')] = result
    regimes = session_regimes(test_sessions)
    heldout_regimes = {name:dict(scores(test.loc[mask].target, probability.loc[mask].to_numpy()), small_sample=int(mask.sum())<100)
                       for name in sorted(regimes.unique()) for mask in [regimes==name]}
    assert sum(v['n'] for v in heldout_regimes.values()) == len(test)
    seasonal = {}
    for month, block in test.groupby(test.index.tz_convert('America/New_York').strftime('%Y-%m')):
        seasonal[month] = scores(block.target, probability.loc[block.index].to_numpy())
    ranges = {name: {'start':block.index[0].isoformat(), 'end':block.index[-1].isoformat(), 'n':len(block)}
              for name, block in [('train',train),('validation',validation),('test',test)]}
    scaler, lr = fitted.steps[0][1], fitted.steps[1][1]
    model = {'kind':'standardized_logistic_regression', 'features':features,
             'mean':scaler.mean_.tolist(), 'scale':scaler.scale_.tolist(),
             'coef':lr.coef_[0].tolist(), 'intercept':float(lr.intercept_[0]), 'classes':lr.classes_.tolist(),
             'sklearn_version':sklearn.__version__, 'auto_trading':False, 'production_inference_enabled':False}
    metrics = {'status':'trained_research_candidate', 'target':'next expected trading H1 close > current H1 close',
               'samples':len(dataset), 'split':'chronological 60/20/20; boundary labels purged',
               'ranges':ranges, 'walk_forward_training_folds':folds, 'evaluation':evaluation,
               'heldout_by_calendar_month_ny':seasonal, 'heldout_by_session':heldout_sessions,
               'heldout_by_disjoint_session_regime':heldout_regimes, 'session_specification':report_specification(),
               'historical_holdout_reused_after_feature_extension':True,
               'decision_threshold':.5,
               'limitations':['One annual cycle cannot validate recurring annual seasonality.',
                              'The historical holdout was reported before this session extension; fresh future confirmation is required.',
                              'Independent session groups overlap and must not be added together.',
                              'Small per-session samples do not establish a stable edge.',
                              'Directional scores are offline historical evaluation, not realized trading results.',
                              'No PnL, transaction costs, slippage, latency or executable entries evaluated.',
                              'Training-set folds are not the independent final test.',
                              'Short/flat moves are not an economic trade target.']}
    return metrics, model


def run_training(state, progress):
    window = state['history_window']
    missing = {tf: progress['frames'][tf]['missing'] for tf in TRAIN_FRAMES if not progress['frames'][tf].get('accepted_for_research', progress['frames'][tf]['complete'])}
    if missing:
        return {'status':'blocked_insufficient_real_history', 'window':window, 'missing_candles':missing,
                'model_trained':False, 'primary_timeframe':'H1',
                'note':'No synthetic prices, filling or training on the seven connection-test candles.'}, None
    digest = hashlib.sha256()
    for tf in TRAIN_FRAMES:
        data = frame(state, tf, window)
        digest.update(data.to_csv().encode())
    for name in ('training.py', 'agent.py', 'sessions.py'):
        digest.update(Path(__file__).with_name(name).read_bytes())
    fingerprint = digest.hexdigest()
    if state.get('training_fingerprint') == fingerprint:
        return dict(state['training_summary'], status='already_trained_same_dataset'), None
    dataset, features = build_features(state, window)
    if len(dataset) < MIN_SAMPLES:
        return {'status':'blocked_insufficient_labeled_samples', 'samples':len(dataset),
                'minimum':MIN_SAMPLES, 'model_trained':False}, None
    Path('output').mkdir(exist_ok=True)
    dataset.to_csv('output/training_dataset_H1.csv', index_label='feature_available_utc')
    metrics, model = fit_and_evaluate(dataset, features)
    if 'heldout_by_session' in metrics:
        pd.DataFrame.from_dict(metrics['heldout_by_session'], orient='index').to_csv('output/session_evaluation.csv', index_label='session')
        pd.DataFrame.from_dict(metrics['heldout_by_disjoint_session_regime'], orient='index').to_csv('output/session_regime_evaluation.csv', index_label='regime')
    metrics.update(window=window, fingerprint=fingerprint, model_trained=model is not None,
                   source=state['source'], primary_timeframe='H1', m15_used_for_model=False,
                   input_quality={tf:progress['frames'][tf] for tf in TRAIN_FRAMES})
    if model is not None:
        model.update(training=metrics, source=state['source'], fingerprint=fingerprint)
        Path('output/h1_direction_candidate.json').write_text(json.dumps(model, indent=2, allow_nan=False), encoding='utf-8')
    return metrics, model
