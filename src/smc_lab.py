"""Operational FVG/SMC hypotheses, not a claim to infer institutional orders."""
import json
import math
import hashlib
import os
from pathlib import Path
import numpy as np
import pandas as pd
from dow_ema_lab import rule_bars, signals as baseline_signals
from sniping_lab import load_real_m1,prepare_real_snapshot,label_events,choose_nonoverlapping,trade_metrics
from sessions import session_features, REPORT_FLAGS

STRATEGIES=('baseline_dow_ema_tdi','fvg','fvg_ema','fvg_ema_tdi','sweep_bos','sweep_bos_fvg','sweep_bos_fvg_ema','sweep_bos_fvg_ema_tdi_dow','sweep_bos_orderblock_ema')


def setup_features(b):
    b=b.copy()
    prior_hi=b.high.shift().rolling(20).max();prior_lo=b.low.shift().rolling(20).min()
    b['sweep_up']=(b.low<prior_lo)&(b.close>prior_lo)
    b['sweep_down']=(b.high>prior_hi)&(b.close<prior_hi)
    sh=b.swing_high.shift();sl=b.swing_low.shift()
    b['bos_up']=(b.close>sh)&(b.close.shift()<=sh)
    b['bos_down']=(b.close<sl)&(b.close.shift()>=sl)
    b['chain_up']=b.bos_up & b.sweep_up.shift().rolling(6).max().eq(1)
    b['chain_down']=b.bos_down & b.sweep_down.shift().rolling(6).max().eq(1)
    b['recent_chain_up']=b.chain_up.rolling(6).max().eq(1)
    b['recent_chain_down']=b.chain_down.rolling(6).max().eq(1)
    b['fvg_up']=(b.low>b.high.shift(2)) & (b.close.shift()>b.open.shift())
    b['fvg_down']=(b.high<b.low.shift(2)) & (b.close.shift()<b.open.shift())
    return b


def zone_retests(b,kind='fvg'):
    """Newest zone per side, first later touch only; wick invalidation wins ties.
    A gap in observed candles clears all zones. No limit-fill assumption.
    """
    active={1:None,-1:None};rows=[]
    for i,(t,r) in enumerate(b.iterrows()):
        if not np.isfinite(r.close):active={1:None,-1:None};continue
        for side in (1,-1):
            z=active[side]
            if z is not None:
                born,lower,upper,chain=z
                invalid=(r.low<lower if side==1 else r.high>upper)
                if i-born>12 or invalid:active[side]=None
                elif r.low<=upper and r.high>=lower:
                    # Consume first touch even if rejection/filter fails; no cherry picking later retests.
                    active[side]=None
                    reject=(r.close>upper and r.close>r.open) if side==1 else (r.close<lower and r.close<r.open)
                    if reject and r.valid:
                        rows.append({'time':t,'signal_side':side,'stop_price':(lower-.2 if side==1 else upper+.2),'chain':chain})
            if kind=='fvg':
                formed=r.fvg_up if side==1 else r.fvg_down
                if i>=2 and formed:
                    lower=b.high.iloc[i-2] if side==1 else r.high
                    upper=r.low if side==1 else b.low.iloc[i-2]
                    if upper-lower>=.2:
                        active[side]=(i,lower,upper,bool(r.recent_chain_up if side==1 else r.recent_chain_down))
            else:
                formed=r.chain_up if side==1 else r.chain_down
                if formed:
                    # Last opposite candle within 5 completed bars before the BOS.
                    for j in range(i-1,max(-1,i-6),-1):
                        c=b.iloc[j]
                        if not np.isfinite(c.close):break
                        opposite=c.close<c.open if side==1 else c.close>c.open
                        if opposite:
                            active[side]=(i,float(c.low),float(c.high),True);break
    if not rows:return pd.DataFrame(columns=['signal_side','stop_price','chain'],index=pd.DatetimeIndex([],tz=b.index.tz))
    return pd.DataFrame(rows).set_index('time')


def candidates(m1,b,mode):
    if mode=='sweep_bos':
        side=np.select([b.chain_up,b.chain_down],[1,-1],0)
        # Last 7 bars contain prior sweep and subsequent BOS; stop behind local extreme.
        x=pd.DataFrame({'signal_side':side,'stop_price':np.where(side==1,b.low.rolling(7).min()-.2,b.high.rolling(7).max()+.2)},index=b.index)
        x=x[(x.signal_side!=0)&b.valid]
    else:
        x=zone_retests(b,'orderblock' if 'orderblock' in mode else 'fvg')
        if 'sweep_bos' in mode:x=x[x.chain.astype(bool)]
    if x.empty:return pd.DataFrame(columns=['atr_price','signal_side'],index=x.index)
    # One side maximum at a decision; ambiguous simultaneous candidates are dropped.
    x=x[~x.index.duplicated(keep=False)].copy()
    context=b.reindex(x.index)
    ok=pd.Series(True,index=x.index)
    if 'ema' in mode:ok &= context.ema_trend.eq(x.signal_side)
    if 'tdi' in mode:ok &= ((context.green-context.red)*x.signal_side>0)
    if 'dow' in mode:ok &= context.dow.eq(x.signal_side)
    x=x[ok].copy()
    entry=m1.open.reindex(x.index)
    x['atr_price']=x.signal_side*(entry-x.stop_price)
    return x.loc[x.atr_price>0,['atr_price','signal_side']].dropna()


def main():
    if not Path('output/history_manifest.json').exists():prepare_real_snapshot()
    m1,manifest=load_real_m1();out=Path('output/smc');out.mkdir(parents=True,exist_ok=True)
    start=m1.index.min();end=m1.index.max()+pd.Timedelta(minutes=1)
    cuts=[start,start+(end-start)*.6,start+(end-start)*.8,end]
    records=[];parts_all=[]
    for minutes in (5,15,30):
        b=setup_features(rule_bars(m1,minutes))
        for strategy in STRATEGIES:
            x=baseline_signals(m1,{minutes:b},'same',minutes) if strategy.startswith('baseline') else candidates(m1,b,strategy)
            for horizon in (60,180):
                for rr in (3.,5.,8.):
                    events=label_events(m1,x,1.,rr,horizon=horizon)
                    if len(events):events=events[events.side==events.signal_side]
                    parts={}
                    for k,name in enumerate(('development','validation','test')):
                        block=events[(events.entry_utc>=cuts[k])&(events.entry_utc<cuts[k+1])&(events.label_end<cuts[k+1])] if len(events) else events
                        parts[name]=choose_nonoverlapping(block,np.ones(len(block)),.260) if len(block) else block
                    val=trade_metrics(parts['validation'],.260)
                    score=val['expectancy_r']-.1*val['max_drawdown_r']/math.sqrt(val['trades']) if val['trades']>=100 else None
                    row={'strategy':strategy,'frame':f'M{minutes}','horizon':horizon,'rr':rr,'raw_signals':len(x),'eligible_events':len(events),'validation':val,'selection_score':score}
                    records.append(row);parts_all.append(parts)
            print(f'finished M{minutes} {strategy} signals={len(x)}',flush=True)
    qualified=[i for i,r in enumerate(records) if r['selection_score'] is not None and r['selection_score']>0]
    selected=max(qualified,key=lambda i:records[i]['selection_score']) if qualified else None
    for i,(r,parts) in enumerate(zip(records,parts_all)):
        r['selected_before_test']=i==selected
        r['test_cost_sensitivity']={str(c):trade_metrics(parts['test'],c) for c in (.260,.5,1.)}
        # Fixed diagnostic subset, not a second chance for selection or strategy promotion.
        tight=parts['test']
        if len(tight):tight=tight[tight.stop_distance_price<=3.]
        r['test_sl_at_most_3_usd_DIAGNOSTIC']=trade_metrics(tight,.260)
        if len(parts['test']):
            tr=parts['test'].copy();sf=session_features(pd.DatetimeIndex(tr.entry_utc));sf.index=tr.index
            r['test_sessions_overlapping_DIAGNOSTIC']={c:trade_metrics(tr[sf[c].astype(bool)],.260) for c in REPORT_FLAGS}
            tr.to_csv(out/f"{r['strategy']}_{r['frame']}_{r['horizon']}m_{r['rr']}R_test.csv",index=False)
    report={'kind':'exploratory_historical_BID_simulation_NOT_actual_returns','source':'HistData XAUUSD BID M1','window':manifest['history']['window'],
      'manifest_sha256':hashlib.sha256(Path('output/history_manifest.json').read_bytes()).hexdigest(),
      'configuration_count':len(records),'qualified_on_validation':len(qualified),'selected_before_test':selected,
      'status':'no_candidate_qualified' if selected is None else 'research_candidate_only','auto_trading':False,'live_promotion':False,
      'rules':{'FVG':'bull low[t]>high[t-2], middle candle bullish; bearish reverse; minimum .20 USD/oz gap',
      'zones':'newest per side; first later touch only, expires after 12 bars; invalidated by wick beyond distal edge, even if rejection on same bar; no same-bar-creation entry',
      'retest':'intersect zone then candle closes beyond proximal edge in direction, next M1 market-open proxy',
      'sweep':'wick exceeds prior 20-bar extreme and closes back through it',
      'BOS':'close crosses previous confirmed 2-left/2-right swing, no future-pivot access',
      'chain':'sweep in 6 bars BEFORE BOS; FVG created within 6 bars of chain; no claim all textbook SMC variants tested',
      'orderblock':'last opposite candle within 5 bars before sweep-linked BOS, full high-low zone',
      'EMA':'34/89 alignment with both slopes; TDI filter green>red long, reverse short (alignment, not mandatory fresh cross)',
      'Dow':'two rising highs/lows or falling highs/lows; only full combination requires it',
      'stops':'zone distal edge or sweep-chain 7-bar extreme + .20 USD/oz; baseline confirmed swing',
      'exit':'3/5/8R or 60/180-minute timeout; complete future M1 horizon required; ties lose, stop gaps adverse',
      'selection':'common calendar 60/20/20, purge full horizon; at least 100 validation trades and positive expectancy-.1*DD/sqrt(n); lock before test; no test reselection'},
      'limitations':['Fixed assumed costs .260/.50/1.00 USD/oz, not observed broker ASK/spread/fees/slippage.',
      '162 configurations and prior experiments create multiple-testing risk; test period reused, not fresh confirmation.',
      'Missing future minutes excluded, can bias results; no volume/order-flow evidence of institutional trading.',
      'SL<=3 diagnostic is post-selection subset of already nonoverlapping trades, not an independently simulated capped-stop policy.',
      'Session statistics overlap and are diagnostic only; no session filter selected from test.',
      'Operational rules are one measurable interpretation of subjective FVG/SMC concepts.'], 'results':records}
    (out/'smc_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.json_normalize(records).to_csv(out/'comparison.csv',index=False)
    if os.getenv('GH_STATE_TOKEN'):
        from state_store import GitHubState
        backend=GitHubState(branch='histdata-research',source='HistData');backend.load();backend.save_document('research/smc_report.json',report)

if __name__=='__main__':main()
