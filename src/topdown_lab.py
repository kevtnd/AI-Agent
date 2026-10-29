"""Causal D1/H4 -> H1/M30 -> M15/M5 hierarchy on separate HistData BID."""
import json,math,os
from pathlib import Path
import numpy as np
import pandas as pd
from agent import ny_close_bars,tdi
from crow_lab import crow_structure
from smc_lab import setup_features,candidates
from dow_ema_lab import rule_bars
from sniping_lab import load_real_m1,prepare_real_snapshot
from basket_lab import METHODS,evaluate,metrics,account_path,yearly_diagnostics

AGES={'D1':'4D','H4':'8h','H1':'2h','M30':'1h'}


def expected_minutes(end,tf):
    wall=end.tz_convert('America/New_York').tz_localize(None)
    start=(wall-pd.Timedelta(days=1) if tf=='D1' else wall-pd.Timedelta(hours=4))
    start=start.tz_localize('America/New_York',ambiguous=False,nonexistent='shift_forward').tz_convert('UTC')
    ix=pd.date_range(start,end,freq='min',inclusive='left').tz_convert('America/New_York')
    d=ix.dayofweek;h=ix.hour
    return int((((d<=3)&(h!=17))|((d==4)&(h<17))|((d==6)&(h>=18))).sum())


def macro_bars(m1,tf):
    b=ny_close_bars(m1,tf)
    # Exclude incomplete final bucket. Retain invalid rows as invalid context.
    b=b[b.index<=m1.index.max()+pd.Timedelta(minutes=1)].copy()
    expected=np.array([expected_minutes(t,tf) for t in b.index])
    b['coverage']=b.m1_count/np.maximum(expected,1)
    b['quality']=(expected>0)&(b.coverage>=.95)&(b.coverage<=1.)
    valid=b.loc[b.quality,['open','high','low','close','volume']].copy()
    indicator=tdi(valid)
    for n in (34,89):indicator[f'ema{n}']=valid.close.ewm(span=n,adjust=False,min_periods=n).mean()
    b=b.join(indicator[['ema34','ema89','green','red']])
    b.loc[~b.quality,['open','high','low','close']]=np.nan
    return decorate(b,b.quality)


def decorate(b,quality):
    b=b.copy().join(crow_structure(b))
    b['ema_trend']=np.select([(b.ema34>b.ema89)&(b.ema34>b.ema34.shift())&(b.ema89>b.ema89.shift()),
        (b.ema34<b.ema89)&(b.ema34<b.ema34.shift())&(b.ema89<b.ema89.shift())], [1,-1],default=0)
    b['context_valid']=quality & b[['ema34','ema89','close']].notna().all(axis=1)
    b['regime']=b.ema_trend.where(b.ema_trend==b.crow_trend,0).where(b.context_valid,0)
    b['closed_at']=b.index
    return b


def attach_context(times,contexts):
    out=pd.DataFrame(index=pd.DatetimeIndex(times).sort_values())
    for tf,b in contexts.items():
        cols=['regime','crow_trend','ema_trend','context_valid','closed_at']
        right=b[cols].rename(columns={c:tf+'_'+c for c in cols})
        out=pd.merge_asof(out,right,left_index=True,right_index=True,direction='backward',tolerance=pd.Timedelta(AGES[tf]))
    return out


def hierarchy_mask(attached,side,mode):
    side=pd.Series(side,index=attached.index) if np.isscalar(side) else side.reindex(attached.index)
    if mode=='baseline':return pd.Series(True,index=attached.index)
    macro=attached.D1_context_valid.fillna(False)&attached.H4_context_valid.fillna(False)
    if mode=='bias_pullback':
        macro &= attached.D1_ema_trend.eq(side)&attached.H4_crow_trend.eq(side)
    else:
        macro &= attached.D1_regime.eq(side)&attached.H4_regime.eq(side)
    middle=attached.H1_context_valid.fillna(False)&attached.M30_context_valid.fillna(False)
    if mode=='strict':middle &= attached.H1_regime.eq(side)&attached.M30_regime.eq(side)
    elif mode=='pullback':
        # Intermediate EMA may pull back; confirmed structure must still support macro.
        middle &= attached.H1_crow_trend.eq(side)&attached.M30_crow_trend.eq(side)
    elif mode=='bias_pullback':
        middle &= (attached.H1_crow_trend.eq(side)|attached.H1_ema_trend.eq(side))&attached.M30_crow_trend.eq(side)
    else:raise ValueError('Unknown hierarchy mode')
    return macro&middle&side.ne(0)


def main():
    if not Path('output/history_manifest.json').exists():prepare_real_snapshot()
    m1,manifest=load_real_m1(include_warmup=True);out=Path('output/topdown');out.mkdir(parents=True,exist_ok=True)
    entry={n:setup_features(rule_bars(m1,n)) for n in (5,15)}
    middle={tf:setup_features(rule_bars(m1,n)) for tf,n in [('H1',60),('M30',30)]}
    contexts={tf:macro_bars(m1,tf) for tf in ('D1','H4')}
    contexts.update({tf:decorate(b,b.valid) for tf,b in middle.items()})
    start=pd.Timestamp(manifest['history']['window']['start_utc']);end=pd.Timestamp(manifest['history']['window']['end_utc'])
    cuts=[start,start+(end-start)*.6,start+(end-start)*.8,end]
    rows=[];parts_all=[];funnels=[]
    for n,b in entry.items():
        raw=candidates(m1,b,'fvg_ema_tdi')
        raw=raw[(raw.index>=start)&(raw.index<end)]
        attached=attach_context(raw.index,contexts)
        # Audit exactly which CLOSED candles were available at each candidate entry.
        audit=raw.join(attached)
        if len(audit):audit.to_csv(out/f'M{n}_context_audit.csv',index_label='entry_utc')
        controls=attach_context(b.index,contexts)
        own=pd.Series(np.where((b.ema_trend*(b.green-b.red)>0)&b.valid,b.ema_trend,0),index=b.index)
        hedge=pd.Series(np.where(b.valid,np.sign(b.green-b.red).fillna(0),0),index=b.index)
        for mode in ('baseline','strict','pullback','bias_pullback'):
            signals=raw[hierarchy_mask(attached,raw.signal_side,mode)]
            control=own.where(hierarchy_mask(controls,own,mode),0)
            # Hedge reversal remains a local defensive action, not a new directional entry.
            funnels.append(dict(frame=f'M{n}',mode=mode,raw_entry_setups=len(raw),after_hierarchy=len(signals)))
            for cap in (None,3.):
                for method in METHODS:
                    for rr in (3.,5.):
                        parts={};excluded={}
                        for k,split in enumerate(('development','validation','test')):
                            parts[split],excluded[split]=evaluate(m1,signals,hedge if method=='hedge_unhedge' else control,
                                    method,rr,180,cap,.260,cuts[k],cuts[k+1])
                        v=metrics(parts['validation']);score=v['expectancy_r']-.1*v['max_drawdown_r']/math.sqrt(v['trades']) if v['trades']>=100 else None
                        rows.append(dict(mode=mode,frame=f'M{n}',method=method,rr=rr,horizon=180,stop_cap_usd_per_oz=cap,
                            validation=v,selection_score=score,excluded=excluded));parts_all.append(parts)
            print(f'finished {mode} M{n}: {len(signals)}/{len(raw)} raw setups',flush=True)
    eligible=[i for i,r in enumerate(rows) if r['selection_score'] is not None and r['selection_score']>0]
    selected=max(eligible,key=lambda i:rows[i]['selection_score']) if eligible else None
    for i,(r,parts) in enumerate(zip(rows,parts_all)):
        r['all_period_yearly_DIAGNOSTIC']=yearly_diagnostics(parts)
        r['development_DIAGNOSTIC']=metrics(parts['development'])
        r['selected_before_test']=i==selected;r['test_DIAGNOSTIC_REUSED_HISTORY']=metrics(parts['test'])
        r['test_account_fixed_base_005lot']=account_path(parts['test'])
        for split in ('validation','test'):
            if len(parts[split]):parts[split].to_csv(out/f'{i:03d}_{split}_baskets.csv',index=False)
    report=dict(source='HistData_BID',kind='Exploratory_topdown_hierarchy_NOT_live_returns',window=manifest['history']['window'],
        warmup=manifest.get('warmup'),configuration_count=len(rows),qualified_on_validation=len(eligible),selected_before_test=selected,
        status='no_candidate_qualified' if selected is None else 'research_candidate_only',signal_funnels=funnels,
        context_quality={tf:dict(bars=len(b),valid=int(b.context_valid.sum())) for tf,b in contexts.items()},
        rules={'macro':'D1 and H4 EMA34/89 slopes AND close-only Crow N5 structure align with entry direction',
            'strict_middle':'H1 and M30 EMA34/89 and Crow direction both align with macro',
            'pullback_middle':'H1 and M30 confirmed Crow direction align with macro; EMA may retrace',
            'bias_pullback':'D1 EMA bias; H4 Crow confirms; H1 EMA or Crow aligns, M30 Crow aligns; does not require every EMA and swing to agree',
            'entry':'M15/M5 causal FVG rejection + EMA34/89 + TDI alignment',
            'timing':'backward as-of CLOSED context candles, invalid latest context blocks entry; D1/H4 anchored to 17 NY with DST',
            'quality':'D1/H4 >=95% expected tradable minutes; H1/M30 last five candles complete; no missing-minute price fill',
            'management':'reuse bounded basket rules: structural invalidation, net -1R, 180m timeout, <=3 core legs, <=2 hedge cycles; additions require hierarchy alignment',
            'selection':'>=100 validation baskets; positive expectancy-.1*DD/sqrt(n); chronological 60/20/20 and purged horizons'},
        limitations=['128 configurations and reused history; no untouched test or live efficacy claim.',
            'Pre-evaluation HistData warmup initializes D1 EMA89; warmup trades are excluded. Invalid/missing context still blocks entries.',
            'Close-only Crow N5 delays structure; more agreement may produce too few trades.',
            '95% macro coverage permits incomplete OHLC context; quarantine and missing periods remain absent.',
            'BID-only, .260 USD/oz cost per leg; no actual ASK, slippage, swaps, margin or stop-out.',
            'Fixed-base .05 lot uses user approximation 1.20/.260 USD per USD/oz; scale-in thirds are fractional illustrative sizes, broker lot-step feasibility unverified.',
            'Report hierarchy does not change existing Gold-API acquisition frames; no M5/M30 Gold-API coverage claimed.'],
        auto_trading=False,results=rows)
    (out/'topdown_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.json_normalize(rows).to_csv(out/'comparison.csv',index=False)
    if os.getenv('GH_STATE_TOKEN'):
        from state_store import GitHubState
        backend=GitHubState(branch='histdata-research',source='HistData');backend.load();backend.save_document('research/topdown_report.json',report)
    print(json.dumps({k:report[k] for k in ('configuration_count','qualified_on_validation','status')},indent=2))

if __name__=='__main__':main()
