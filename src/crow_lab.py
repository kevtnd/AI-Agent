"""Independent reconstruction of uploaded Crow guide; NOT execution of EX5."""
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from dow_ema_lab import rule_bars
from smc_lab import setup_features,zone_retests
from sniping_lab import load_real_m1,prepare_real_snapshot,label_events,choose_nonoverlapping,trade_metrics
from sessions import session_features,REPORT_FLAGS

STRATEGIES=('bos','choch','choch_ema','trend_fvg','trend_fvg_ema','trend_fvg_ema_tdi')


def crow_structure(b,radius=5):
    """Strict pivots confirmed N bars later; one close break per pivot identity.
    Equal-high handling and incremental history semantics are reconstruction assumptions.
    """
    high=b.high.to_numpy();low=b.low.to_numpy();close=b.close.to_numpy()
    upper=lower=np.nan;used_up=used_down=False;trend=0;records=[]
    for i in range(len(b)):
        j=i-radius
        if j>=radius:
            hs=high[j-radius:j+radius+1];ls=low[j-radius:j+radius+1]
            if np.isfinite(hs).all() and np.all(high[j]>np.delete(hs,radius)):
                upper=high[j];used_up=False
            if np.isfinite(ls).all() and np.all(low[j]<np.delete(ls,radius)):
                lower=low[j];used_down=False
        up=not used_up and np.isfinite(close[i]) and close[i]>upper
        down=not used_down and np.isfinite(close[i]) and close[i]<lower
        code=0
        if up and down:
            # Ambiguous inconsistent active range: consume neither, do not invent ordering.
            pass
        elif up:
            code=2 if trend==-1 else 1;trend=1;used_up=True
        elif down:
            code=-2 if trend==1 else -1;trend=-1;used_down=True
        records.append((code,trend,upper,lower))
    return pd.DataFrame(records,columns=['crow_code','crow_trend','crow_upper','crow_lower'],index=b.index)


def crow_signals(m1,b,context,strategy):
    if 'fvg' in strategy:
        x=zone_retests(b)
        if x.empty:return pd.DataFrame(columns=['atr_price','signal_side'],index=x.index)
        x=x[~x.index.duplicated(keep=False)].copy()
        ctx=pd.merge_asof(pd.DataFrame(index=x.index),context[['crow_trend','valid']],left_index=True,right_index=True,
                          direction='backward',tolerance=pd.Timedelta(minutes=30))
        ok=ctx.valid.fillna(False)&ctx.crow_trend.eq(x.signal_side)
    else:
        wanted=1 if strategy=='bos' else 2
        codes=b.crow_code.where(b.crow_code.abs()==wanted,0)
        x=pd.DataFrame({'signal_side':np.sign(codes),'stop_price':np.where(codes>0,b.crow_lower-.2,b.crow_upper+.2)},index=b.index)
        x=x[(x.signal_side!=0)&b.valid].copy()
        ok=pd.Series(True,index=x.index)
    own=b.reindex(x.index)
    if 'ema' in strategy:ok &= own.ema_trend.eq(x.signal_side)
    if 'tdi' in strategy:ok &= (own.green-own.red)*x.signal_side>0
    x=x[ok].copy();x['atr_price']=x.signal_side*(m1.open.reindex(x.index)-x.stop_price)
    return x.loc[x.atr_price>0,['atr_price','signal_side']].dropna()


def main():
    if not Path('output/history_manifest.json').exists():prepare_real_snapshot()
    m1,manifest=load_real_m1();out=Path('output/crow');out.mkdir(parents=True,exist_ok=True)
    bars={}
    for n in (5,15,30):
        b=setup_features(rule_bars(m1,n));bars[n]=b.join(crow_structure(b))
    start=m1.index.min();end=m1.index.max()+pd.Timedelta(minutes=1)
    cuts=[start,start+(end-start)*.6,start+(end-start)*.8,end];rows=[];all_parts=[]
    for n,b in bars.items():
        context_n={5:15,15:30,30:30}[n]
        for strategy in STRATEGIES:
            raw=crow_signals(m1,b,bars[context_n],strategy)
            for cap in (None,3.):
                # Apply cap BEFORE overlap resolution; independent trading policies.
                x=raw if cap is None else raw[raw.atr_price<=cap]
                for horizon in (60,180):
                    for rr in (3.,5.,8.):
                        events=label_events(m1,x,1.,rr,horizon=horizon)
                        if len(events):events=events[events.side==events.signal_side]
                        parts={}
                        for k,name in enumerate(('development','validation','test')):
                            block=events[(events.entry_utc>=cuts[k])&(events.entry_utc<cuts[k+1])&(events.label_end<cuts[k+1])] if len(events) else events
                            parts[name]=choose_nonoverlapping(block,np.ones(len(block)),.260) if len(block) else block
                        v=trade_metrics(parts['validation'],.260)
                        score=v['expectancy_r']-.1*v['max_drawdown_r']/math.sqrt(v['trades']) if v['trades']>=100 else None
                        rows.append({'strategy':strategy,'frame':f'M{n}','context_frame':f'M{context_n}' if 'fvg' in strategy else f'M{n}',
                          'stop_cap_usd_per_oz':cap,'horizon':horizon,'rr':rr,'raw_signals_before_cap':len(raw),'signals_after_cap':len(x),
                          'eligible_events':len(events),'validation':v,'selection_score':score})
                        all_parts.append(parts)
            print(f'finished M{n} {strategy}: {len(raw)} signals',flush=True)
    qualified=[i for i,r in enumerate(rows) if r['selection_score'] is not None and r['selection_score']>0]
    selected=max(qualified,key=lambda i:rows[i]['selection_score']) if qualified else None
    for i,(r,parts) in enumerate(zip(rows,all_parts)):
        r['selected_before_test']=i==selected;r['test_cost_sensitivity']={str(c):trade_metrics(parts['test'],c) for c in (.260,.5,1.)}
        tr=parts['test']
        if len(tr):
            flags=session_features(pd.DatetimeIndex(tr.entry_utc));flags.index=tr.index
            r['test_sessions_overlapping_DIAGNOSTIC']={c:trade_metrics(tr[flags[c].eq(1)],.260) for c in REPORT_FLAGS}
            tr.to_csv(out/f'{i:03d}_test_trades.csv',index=False)
    report={'kind':'EX5_UNVERIFIED_Python_reconstruction_historical_BID_simulation_NOT_live_returns',
      'ex5_executed':False,'equivalence_to_ex5_verified':False,'source':'HistData XAUUSD BID M1','window':manifest['history']['window'],
      'configuration_count':len(rows),'qualified_on_validation':len(qualified),'selected_before_test':selected,
      'status':'no_candidate_qualified' if selected is None else 'research_candidate_only','auto_trading':False,'live_promotion':False,
      'rules':{'crow':'strict 5-left/5-right pivots; close break, each pivot used once, first break BOS; opposite-trend break CHoCH',
      'direct':'BOS or CHoCH on entry frame, stop opposite active confirmed level + .20 USD/oz',
      'fvg':'Crow trend M15 for M5 entry, M30 for M15 entry, same M30 for M30; first later rejection retest of FVG zone; stop distal edge + .20',
      'ema_tdi':'entry-frame EMA34/89 alignment and both slopes; TDI green/red alignment, not fresh cross',
      'execution':'next observed M1 open BID proxy; TP 3/5/8R, timeout 60/180m, ties lose, gaps adverse, complete horizon required',
      'stop_cap':'uncapped and <=3 USD/oz applied before resolving overlapping positions',
      'selection':'common calendar 60/20/20 with full-horizon purge, validation >=100 trades, expectancy-.1*DD/sqrt(n)>0; lock before test'},
      'limitations':['Not the original EX5; equal-high tie handling, pivot replacement and gap/history initialization unverified.',
      'No MetaTrader runtime/buffer comparison or EX5 repaint verification performed.',
      'BID only, costs .260/.50/1.00 USD/oz assumed, not observed broker ASK/spread/slippage/commission.',
      '216 configurations plus past searches and reused test window imply substantial selection/overfit risk; future unseen quotes required.',
      'Incomplete future horizons excluded, may bias results; N=5 delays swing availability.',
      'Session diagnostics overlap and do not define a selected session policy.'], 'results':rows}
    (out/'crow_report.json').write_text(json.dumps(report,indent=2,allow_nan=False));pd.json_normalize(rows).to_csv(out/'comparison.csv',index=False)
    if os.getenv('GH_STATE_TOKEN'):
        from state_store import GitHubState
        backend=GitHubState(branch='histdata-research',source='HistData');backend.load();backend.save_document('research/crow_report.json',report)

if __name__=='__main__':main()
