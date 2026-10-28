"""Prespecified Dow/EMA34/89/TDI rule comparison; historical BID simulation only."""
import json
import hashlib
import math
import os
from pathlib import Path
import numpy as np
import pandas as pd
from agent import tdi
from sniping_lab import load_real_m1, prepare_real_snapshot, label_events, choose_nonoverlapping, trade_metrics


def confirmed_swings(bars, radius=2):
    """Strict local extrema become available radius completed bars AFTER pivot."""
    high=bars.high; low=bars.low
    hi=pd.Series(True,index=bars.index);lo=hi.copy()
    for k in range(1,radius+1):
        hi &= (high>high.shift(k)) & (high>high.shift(-k))
        lo &= (low<low.shift(k)) & (low<low.shift(-k))
    # Return confirmation-time series, never pivot-time forward fill.
    h=high.where(hi).shift(radius);l=low.where(lo).shift(radius)
    out=pd.DataFrame(index=bars.index)
    for name,series in (('swing_high',h),('swing_low',l)):
        out[name]=series.ffill()
        previous=series.dropna().shift()
        out['previous_'+name]=previous.reindex(bars.index).ffill()
    out['dow']=np.select([(out.swing_high>out.previous_swing_high)&(out.swing_low>out.previous_swing_low),
                         (out.swing_high<out.previous_swing_high)&(out.swing_low<out.previous_swing_low)],[1,-1],default=0)
    return out


def rule_bars(m1,minutes):
    grouped=m1.resample(f'{minutes}min',label='right',closed='left')
    b=grouped.agg({'open':'first','high':'max','low':'min','close':'last','volume':'sum'})
    count=grouped.close.count()
    # Keep missing slots so rolling windows cannot bridge missing candles.
    b.loc[count!=minutes,['open','high','low','close']]=np.nan
    complete=b.dropna(subset=['close'])
    indicators=tdi(complete)
    for span in (34,89):
        indicators[f'ema{span}']=complete.close.ewm(span=span,adjust=False,min_periods=span).mean()
    b=b.join(indicators[['green','red','ema34','ema89']])
    b=b.join(confirmed_swings(b))
    valid=count.eq(minutes).rolling(5).sum().eq(5)
    b['ema_trend']=np.select([(b.ema34>b.ema89)&(b.ema34>b.ema34.shift())&(b.ema89>b.ema89.shift()),
                             (b.ema34<b.ema89)&(b.ema34<b.ema34.shift())&(b.ema89<b.ema89.shift())],[1,-1],default=0)
    b['touch']=((b.low<=b[['ema34','ema89']].max(axis=1))&(b.high>=b[['ema34','ema89']].min(axis=1)))
    b['recent_touch']=b.touch.shift().rolling(3).max().eq(1)
    up=(b.green>b.red)&(b.green.shift()<=b.red.shift())
    down=(b.green<b.red)&(b.green.shift()>=b.red.shift())
    b['trigger']=np.select([up&(b.close>b.high.shift().rolling(3).max()),down&(b.close<b.low.shift().rolling(3).min())],[1,-1],default=0)
    b['valid']=valid & b[['green','red','ema89','swing_high','swing_low']].notna().all(axis=1)
    return b


def signals(m1,bars,mode,minutes):
    b=bars[minutes].copy()
    if mode=='multi':
        dow=bars[30][['dow','valid']].rename(columns={'dow':'context_dow','valid':'dow_valid'})
        ema=bars[15][['ema_trend','recent_touch','valid']].rename(columns={'ema_trend':'context_ema','recent_touch':'context_touch','valid':'ema_valid'})
        b=pd.merge_asof(b,dow,left_index=True,right_index=True,direction='backward',tolerance=pd.Timedelta(minutes=30))
        b=pd.merge_asof(b,ema,left_index=True,right_index=True,direction='backward',tolerance=pd.Timedelta(minutes=15))
        ok=b.valid & b.dow_valid.fillna(False) & b.ema_valid.fillna(False) & b.context_touch.fillna(False)
        direction=b.context_dow.where(b.context_dow==b.context_ema,0)
    else:
        ok=b.valid & b.recent_touch
        direction=b.dow.where(b.dow==b.ema_trend,0)
    direction=direction.where(ok & (direction==b.trigger),0)
    entry=m1.open.reindex(b.index)
    # Swing stop + fixed .20 USD/oz buffer, set before seeing future candles.
    stop=np.where(direction==1,b.swing_low-.20,b.swing_high+.20)
    width=direction*(entry-stop)
    out=pd.DataFrame({'atr_price':width,'signal_side':direction},index=b.index)
    return out[(out.signal_side!=0)&(out.atr_price>0)].dropna()


def main():
    if not Path('output/history_manifest.json').exists():prepare_real_snapshot()
    m1,manifest=load_real_m1()
    bars={n:rule_bars(m1,n) for n in (5,15,30)}
    out=Path('output/dow_ema');out.mkdir(parents=True,exist_ok=True)
    start=m1.index.min();end=m1.index.max()+pd.Timedelta(minutes=1)
    cut1=start+(end-start)*.6;cut2=start+(end-start)*.8
    records=[];payload=[]
    for mode,minutes in [('multi',5),('same',5),('same',15),('same',30)]:
        x=signals(m1,bars,mode,minutes)
        for rr in (3.,5.,8.):
            events=label_events(m1,x,1.,rr)
            if len(events):events=events[events.side==events.signal_side]
            row={'mode':mode,'entry_frame':f'M{minutes}','rr':rr,'raw_signals':len(x),'eligible_events':len(events)}
            partitions={}
            for name,left,right in [('development',start,cut1),('validation',cut1,cut2),('test',cut2,end)]:
                block=events[(events.entry_utc>=left)&(events.entry_utc<right)&(events.label_end<right)] if len(events) else events
                selected=choose_nonoverlapping(block,np.ones(len(block)),.5) if len(block) else block
                partitions[name]=selected
            v=trade_metrics(partitions['validation'],.5)
            score=(v['expectancy_r']-.1*v['max_drawdown_r']/math.sqrt(v['trades'])) if v['trades']>=100 else None
            row.update(validation=v,selection_score=score)
            records.append(row);payload.append(partitions)
    # Lock selection from validation before computing any test metrics.
    eligible=[i for i,r in enumerate(records) if r['selection_score'] is not None and r['selection_score']>0]
    selected=max(eligible,key=lambda i:records[i]['selection_score']) if eligible else None
    for i,(row,parts) in enumerate(zip(records,payload)):
        row['development']=trade_metrics(parts['development'],.5)
        row['test_cost_sensitivity']={str(c):trade_metrics(parts['test'],c) for c in (.2,.5,1.)}
        row['selected_before_test']=i==selected
        for name,trades in parts.items():trades.to_csv(out/f"{row['mode']}_{row['entry_frame']}_rr{row['rr']}_{name}.csv",index=False)
    report={'kind':'real_historical_BID_prices_with_hypothetical_execution_NOT_live_returns',
      'window':manifest['history']['window'],'source_manifest_sha256':hashlib.sha256(Path('output/history_manifest.json').read_bytes()).hexdigest(),
      'rules':{'dow':'two successively higher/lower confirmed highs AND lows; strict 2-left/2-right fractals, available after 2 bars',
      'ema':'34 above/below 89; both slope in trend direction',
      'pullback':'one of 3 prior candles intersects EMA zone; M15 for multi mode',
      'trigger':'TDI green/red cross AND close breaks prior 3 candle high/low on same completed candle',
      'multi':'Dow M30 + EMA/pullback M15 + TDI/break M5; stop confirmed M5 swing',
      'same':'all conditions on M5, M15, or M30 respectively',
      'stop':'last confirmed entry-frame swing plus assumed .20 USD/oz buffer; reject wrong-side stops',
      'entry':'next M1 open BID proxy','exit':'fixed 3R/5R/8R or 60 minute timeout; ties lose, stop gaps worse',
      'split':'common calendar 60/20/20, labels purged at boundaries; no fitting',
      'selection':'validation score expectancy-.1*DD/sqrt(n)>0, minimum 100 validation trades; lock before test'},
      'configuration_count':len(records),'selected_index_before_test':selected,'auto_trading':False,
      'status':'no_candidate_qualified' if selected is None else 'research_candidate_only',
      'limitations':['BID only, no measured broker ASK/spread/commission/slippage.',
      'Costs .20/.50/1.00 USD per oz and stop buffer are assumed price distances.',
      'Historical test period was inspected in earlier experiments; reused test is exploratory, not untouched confirmation.',
      'All 60 future M1 minutes required; exclusion may bias samples.',
      'Five consecutive complete candles required for trigger/swing confirmation; indicators update only on complete observed candles.',
      'Swing stop and TDI settings are operational interpretations, not confirmed user rules.',
      'Fixed RR targets do not model discretionary structure targets.'], 'results':records}
    (out/'dow_ema_report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.json_normalize(records).to_csv(out/'comparison.csv',index=False)
    print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    if os.getenv('GH_STATE_TOKEN'):
        from state_store import GitHubState
        backend=GitHubState(branch='histdata-research',source='HistData');backend.load()
        backend.save_document('research/dow_ema_report.json',report)

if __name__=='__main__':main()
