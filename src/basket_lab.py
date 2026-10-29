"""Bounded M5/M15 hedge/unhedge and scale-in research on separate HistData BID.
Not broker executions. No unlimited averaging, martingale or live orders.
"""
import json
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sniping_lab import load_real_m1, prepare_real_snapshot
from dow_ema_lab import rule_bars
from smc_lab import setup_features, candidates
from crow_lab import crow_structure, crow_signals

METHODS=('single','hedge_unhedge','pyramid','average_pullback')


def simulate_path(ohlc, direction, side, width, method, rr=3., cost=.260):
    """One bounded basket; 1R=width per initial base exposure.
    Management direction is known from CLOSED M5/M15 candles at each minute open.
    Gross leg sizing: single/hedge core=1; scale-in thirds, <=1 total core.
    Hedge <=1 additional gross unit; all methods stop on NET basket -1R.
    Costs charged round trip at every leg OPEN, including hedge round trips.
    Intraminute ambiguity loses; open gaps filled worse; no intraminute management.
    """
    if width<=0 or len(ohlc)==0 or method not in METHODS:
        raise ValueError('Invalid basket input')
    first=float(ohlc[0,0]);legs=[];realized=0.;fees=0.;adds=0;hedge_cycles=0;peak_gross=0.
    def add(kind,sign,size,price):
        nonlocal fees,peak_gross
        legs.append([kind,sign,size,price]);fees+=cost*size/width
        peak_gross=max(peak_gross,sum(x[2] for x in legs))
    def value(price):
        return realized-fees+sum(sign*size*(price-entry)/width for _,sign,size,entry in legs)
    def result(value_r,minute,reason):
        return dict(net_r=float(value_r),exit_offset=int(minute),reason=reason,core_legs=adds+1,
                    hedge_cycles=hedge_cycles,roundtrip_cost_r=fees,peak_gross_units=peak_gross)
    add('core',side,1/3 if method in ('pyramid','average_pullback') else 1.,first)
    for i,(op,hi,lo,cl) in enumerate(ohlc):
        # A gap can breach the basket boundary before a management signal acts.
        start=value(op)
        if start<=-1:return result(start,i,'gap_stop')
        if start>=rr:return result(rr,i,'gap_tp_capped')
        structural=first-side*width
        if side*(op-structural)<=0:return result(start,i,'structure_gap_stop')
        known=int(direction[i])
        if method=='hedge_unhedge':
            hedge=next((x for x in legs if x[0]=='hedge'),None)
            if hedge is not None and known==side:
                realized+=hedge[1]*hedge[2]*(op-hedge[3])/width
                legs.remove(hedge)
            elif hedge is None and known==-side and hedge_cycles<2:
                add('hedge',-side,1.,op);hedge_cycles+=1
        elif method in ('pyramid','average_pullback') and adds<2 and known==side:
            # Add only at a fresh CLOSED control-candle decision (0 otherwise).
            progress=side*(op-first)/width
            level=(.5 if method=='pyramid' else .25)*(adds+1)
            hit=progress>=level if method=='pyramid' else progress<=-level
            if hit:
                add('core',side,1/3,op);adds+=1
        # Transaction costs themselves can trip the same shared basket stop.
        start=value(op)
        if start<=-1:return result(start,i,'cost_stop')
        a,b=value(hi),value(lo)
        worst,best=min(a,b),max(a,b)
        if worst<=-1:return result(-1.,i,'basket_stop')
        # Original setup invalidation remains a hard exit, including while hedged.
        if (lo<=structural if side==1 else hi>=structural):
            return result(value(structural),i,'structure_stop')
        if best>=rr:return result(rr,i,'basket_tp')
    return result(value(ohlc[-1,3]),len(ohlc)-1,'timeout')


def evaluate(m1, signals, control, method, rr, horizon, cap, cost, start, end):
    idx=m1.index;ns=idx.asi8;prices=m1[['open','high','low','close']].to_numpy(float)
    dirs=control.reindex(idx).fillna(0).to_numpy(int)
    rows=[];busy=None;excluded=0
    for t,r in signals.iterrows():
        if t<start or t>=end or (busy is not None and t<busy):continue
        width=float(r.atr_price)
        if cap is not None and width>cap:continue
        p=idx.get_indexer([t])[0]
        if p<0 or p+horizon>len(idx):excluded+=1;continue
        label_end=idx[p+horizon-1]+pd.Timedelta(minutes=1)
        # Reject any missing minute over the COMPLETE horizon and purge split edges.
        if label_end>=end or ns[p+horizon-1]-ns[p]!=(horizon-1)*60_000_000_000:
            excluded+=1;continue
        outcome=simulate_path(prices[p:p+horizon],dirs[p:p+horizon],int(r.signal_side),width,method,rr,cost)
        busy=idx[p+outcome['exit_offset']]+pd.Timedelta(minutes=1)
        rows.append(dict(entry_utc=t.isoformat(),exit_utc=busy.isoformat(),stop_distance_price=width,
                         side=int(r.signal_side),pnl_fixed_base_005lot_usd=outcome['net_r']*width*(1.20/.260),**outcome))
    return pd.DataFrame(rows),excluded


def metrics(trades):
    if trades.empty:return dict(trades=0,expectancy_r=0.,max_drawdown_r=0.,win_rate=0.,profit_factor=None)
    a=trades.net_r.to_numpy();equity=np.r_[0.,a.cumsum()];loss=-a[a<0].sum()
    return dict(trades=len(a),expectancy_r=float(a.mean()),max_drawdown_r=float((np.maximum.accumulate(equity)-equity).max()),
      win_rate=float((a>0).mean()),profit_factor=float(a[a>0].sum()/loss) if loss else None,
      mean_cost_r=float(trades.roundtrip_cost_r.mean()),tp_hits=int(trades.reason.str.contains('tp').sum()),
      timeouts=int(trades.reason.eq('timeout').sum()),mean_core_legs=float(trades.core_legs.mean()),
      mean_hedge_cycles=float(trades.hedge_cycles.mean()),peak_gross_units=float(trades.peak_gross_units.max()))


def yearly_diagnostics(parts):
    blocks=[df.assign(split=split) for split,df in parts.items() if len(df)]
    if not blocks:return {}
    all_trades=pd.concat(blocks,ignore_index=True)
    years=pd.to_datetime(all_trades.entry_utc,utc=True).dt.tz_convert('Asia/Ho_Chi_Minh').dt.year
    return {str(year):dict(metrics(all_trades[years==year]),
        split_counts={k:int(v) for k,v in all_trades.loc[years==year,'split'].value_counts().items()})
        for year in sorted(years.unique())}


def account_path(trades):
    """User approximation: 0.05 lot PnL = 1.20/0.260 USD per price dollar; no leverage/margin/stop-out model."""
    balance=200.;n=0;depleted=None
    for r in trades.itertuples():
        if balance<=0:break
        balance+=r.pnl_fixed_base_005lot_usd;n+=1
        if balance<=0:depleted=r.exit_utc
    return dict(start_usd=200.,balance_after_realized_trades_usd=balance,executed_baskets=n,depleted_at_utc=depleted,
                broker_feasibility_verified=False)


def main():
    if not Path('output/history_manifest.json').exists():prepare_real_snapshot()
    m1,manifest=load_real_m1();out=Path('output/baskets');out.mkdir(parents=True,exist_ok=True)
    bars={n:setup_features(rule_bars(m1,n)) for n in (5,15,30)}
    bars={n:b.join(crow_structure(b)) for n,b in bars.items()}
    start=m1.index.min();end=m1.index.max()+pd.Timedelta(minutes=1)
    cuts=[start,start+(end-start)*.6,start+(end-start)*.8,end]
    summaries=[];parts_all=[]
    for n in (5,15):
        b=bars[n]
        # Only expose decisions at actual control-candle closes, never forward-filled.
        control=pd.Series(np.where((b.ema_trend*(b.green-b.red)>0)&b.valid,b.ema_trend,0),index=b.index)
        hedge_control=pd.Series(np.where(b.valid,np.sign(b.green-b.red).fillna(0),0),index=b.index)
        for setup in ('fvg_ema_tdi','crow_fvg_ema_tdi'):
            signals=(candidates(m1,b,'fvg_ema_tdi') if setup=='fvg_ema_tdi' else
                     crow_signals(m1,b,bars[15 if n==5 else 30],'trend_fvg_ema_tdi'))
            for cap in (None,3.):
                for method in METHODS:
                    for rr in (3.,5.):
                        for horizon in (60,180):
                            parts={};excluded={}
                            for k,split in enumerate(('development','validation','test')):
                                parts[split],excluded[split]=evaluate(m1,signals,hedge_control if method=='hedge_unhedge' else control,method,rr,horizon,cap,.260,cuts[k],cuts[k+1])
                            v=metrics(parts['validation'])
                            score=v['expectancy_r']-.1*v['max_drawdown_r']/math.sqrt(v['trades']) if v['trades']>=100 else None
                            summaries.append(dict(setup=setup,frame=f'M{n}',method=method,rr=rr,horizon=horizon,
                              stop_cap_usd_per_oz=cap,validation=v,selection_score=score,excluded_horizon_or_split=excluded))
                            parts_all.append(parts)
            print(f'finished {setup} M{n}: {len(signals)} raw entries',flush=True)
    eligible=[i for i,r in enumerate(summaries) if r['selection_score'] is not None and r['selection_score']>0]
    selected=max(eligible,key=lambda i:summaries[i]['selection_score']) if eligible else None
    for i,(r,parts) in enumerate(zip(summaries,parts_all)):
        r['all_period_yearly_DIAGNOSTIC']=yearly_diagnostics(parts)
        r['development_DIAGNOSTIC']=metrics(parts['development'])
        r['selected_before_test']=i==selected
        r['test_DIAGNOSTIC_REUSED_HISTORY']=metrics(parts['test'])
        r['test_account_fixed_base_005lot']=account_path(parts['test'])
        for split in ('validation','test'):
            if len(parts[split]):parts[split].to_csv(out/f'{i:03d}_{split}_baskets.csv',index=False)
    report=dict(kind='Exploratory_HistData_BID_basket_simulation_NOT_broker_returns',source='HistData',
        window=manifest['history']['window'],configuration_count=len(summaries),qualified_on_validation=len(eligible),
        selected_before_test=selected,status='no_candidate_qualified' if selected is None else 'research_candidate_only',
        rules={'entry':'causal FVG+EMA34/89+TDI; optionally Crow higher-timeframe trend; M5/M15 only',
          'hedge':'full opposite hedge on closed control candle TDI green/red reversal, remove on TDI realignment; at most two hedge cycles',
          'pyramid':'initial 1/3 base size, add 1/3 at +0.5R then +1R only on aligned closed candle, max three core legs',
          'average_pullback':'initial 1/3 base size, add 1/3 at -0.25R then -0.5R only on aligned closed candle, max three core legs; no martingale',
          'basket_exit':'original setup structural stop also hard-closes basket; net -1R including assumed round-trip fees or +3/+5R, 60/180-minute timeout; SL wins intraminute ties',
          'cost':'0.260 USD/oz round-trip per opened leg, including every hedge; BID-only proxy',
          'risk':'1R same width*base exposure per candidate entry across methods; gross hedge may double exposure; no unlimited adds',
          'selection':'60/20/20 calendar splits, full horizon purge, >=100 validation baskets and expectancy-.1*DD/sqrt(n)>0'},
        limitations=['Reused test interval and 128 configurations imply selection bias; no fresh out-of-sample confirmation.',
          'Unhedging and scaling rules are provisional interpretations, not user-confirmed discretionary rules.',
          'BID OHLC lacks observed ASK, broker spreads, commissions, swaps, margin and stop-out; 0.05 lot uses user approximation 1.20/0.260 USD per USD/oz; margin ignored, stop-out unverified.',
          'Basket thresholds are simplified cash-equivalent exits, not server-side guaranteed multi-leg fills.',
          'Hedge locks exposure while open; costs continue, and no-profit hedge is not a recovered loss.',
          'Primary cost assumption only; no promotion without spread/slippage stress testing and independent future quotes.',
          'Fixed-lot account paths can fail before basket stop through margin or intratrade equity; negative balance is a deficit indicator.'],
        auto_trading=False,results=summaries)
    (out/'basket_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.json_normalize(summaries).to_csv(out/'comparison.csv',index=False)
    if os.getenv('GH_STATE_TOKEN'):
        from state_store import GitHubState
        backend=GitHubState(branch='histdata-research',source='HistData');backend.load()
        backend.save_document('research/basket_report.json',report)
    print(json.dumps({k:report[k] for k in ('configuration_count','qualified_on_validation','status')},indent=2))

if __name__=='__main__':main()
