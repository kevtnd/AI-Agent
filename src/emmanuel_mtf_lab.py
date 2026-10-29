"""Emmanuel-inspired hypotheses, NOT a faithful replica or broker execution."""
import hashlib,json,math
from pathlib import Path
import numpy as np
import pandas as pd

FRAMES=(5,15,30,60,240,1440)
SOURCES=['https://www.forexfactory.com/thread/post/13478447',
 'https://www.forexfactory.com/thread/291622-trading-made-simple?page=6227']

def indicators(b):
    b=b.copy()
    low=b.low.rolling(8,min_periods=8).min();high=b.high.rolling(8,min_periods=8).max()
    raw=100*(b.close-low)/(high-low).replace(0,np.nan)
    b['k']=raw.rolling(3,min_periods=3).mean();b['d']=b.k.rolling(3,min_periods=3).mean()
    # MT4-style price EMA difference, SMA signal; alternative platform smoothing is not assumed equivalent.
    for fast,slow,sig,name in [(2,13,7,'macd'),(3,5,5,'timing')]:
        line=b.close.ewm(span=fast,adjust=False,min_periods=slow).mean()-b.close.ewm(span=slow,adjust=False,min_periods=slow).mean()
        b[name]=line;b[name+'_signal']=line.rolling(sig,min_periods=sig).mean()
        b[name+'_side']=np.sign(line-b[name+'_signal']).fillna(0)
    b['tdi_side']=np.sign(b.green-b.red).fillna(0)
    b['slope']=b.green.diff();b['separation']=(b.green-b.red).diff()
    b['cross']=np.select([(b.green>b.red)&(b.green.shift()<=b.red.shift()),
                         (b.green<b.red)&(b.green.shift()>=b.red.shift())],[1,-1],0)
    b['support']=b.low.shift().rolling(20,min_periods=20).min()
    b['resistance']=b.high.shift().rolling(20,min_periods=20).max()
    b['rejection']=np.select([(b.close>b.open)&((b.close-b.low)>=(b.high-b.low)*.65),
                             (b.close<b.open)&((b.high-b.close)>=(b.high-b.low)*.65)],[1,-1],0)
    b['timing_cross']=b.timing_side.where(b.timing_side!=b.timing_side.shift(),0)
    # No unclosed candles or absent indicator inputs can generate an entry.
    b['ready']=b.valid&b[['k','d','slope','separation','macd_signal','support','resistance']].notna().all(axis=1)
    return b

def macro_indicators(macro):
    # Scheduled closures and quarantined low-quality days are not zero-price candles.
    # Compute over observed quality macro bars; invalid latest closes remain blocking rows.
    b=macro.loc[macro.quality].copy()
    b['valid']=b.context_valid
    out=indicators(b).reindex(macro.index)
    out.loc[~macro.quality,'ready']=False
    return out

def attach_context(base,context,minutes):
    cols=['ema_trend','tdi_side','k','d','macd_side','ready','slope']
    right=context[cols].copy();right['context_close']=right.index
    prefix='tf'+str(minutes)+'_';right=right.rename(columns=lambda c:prefix+c)
    return pd.merge_asof(base.sort_index(),right.sort_index(),left_index=True,right_index=True,
      direction='backward',tolerance=pd.Timedelta(minutes=minutes*2))

def signals(m1,frames,n,mode,slope_min):
    b=frames[n].copy()
    for tf in FRAMES:b=attach_context(b,frames[tf],tf)
    side=b.cross.copy()
    stoch=(b.k-b.d)*side>0
    slope=(b.slope*side>slope_min)&(b.separation*side>0)
    macd=b.macd_side==side
    if mode=='macd_stoch':side=np.select([(b.macd_side==1)&(b.macd_side.shift()!=1),
                                        (b.macd_side==-1)&(b.macd_side.shift()!=-1)],[1,-1],0);side=pd.Series(side,index=b.index);stoch=(b.k-b.d)*side>0
    ok=b.ready&(side!=0)&stoch&(b.rejection==side)
    if mode!='macd_stoch':ok &= slope
    if mode in ('combined','strict'):ok &= macd
    # S/R hold is a prespecified operational hypothesis, not a quoted exact author rule.
    ran=(b.high-b.low).rolling(14,min_periods=14).mean()
    ok &= pd.Series(np.where(side==1,(b.low<=b.support+.5*ran)&(b.close>b.support),
                            (b.high>=b.resistance-.5*ran)&(b.close<b.resistance)),index=b.index)
    available=pd.Series(True,index=b.index)
    for tf in FRAMES:available &= b['tf'+str(tf)+'_ready'].eq(True)
    if mode=='strict':
        for tf in FRAMES:
            p='tf'+str(tf)+'_';ok &= (b[p+'ema_trend']==side)&(b[p+'tdi_side']==side)&((b[p+'k']-b[p+'d'])*side>0)&(b[p+'macd_side']==side)
    else:
        ok &= (b.tf1440_ema_trend!=-side)&(b.tf240_ema_trend==side)&(b.tf60_ema_trend==side)&(b.tf30_ema_trend!=-side)
    ok &= available
    entry=m1.open.reindex(b.index)
    stop=pd.Series(np.where(side==1,b.support-.2,b.resistance+.2),index=b.index)
    width=side*(entry-stop)
    selected=ok&(width>0)&(width<=10)
    x=pd.DataFrame({'signal_side':side,'atr_price':width},index=b.index).loc[selected].dropna()
    audit=b.loc[x.index,[c for c in b if c.endswith('context_close') or c in ('slope','separation','cross','k','d','macd_side','timing_cross')]].copy()
    for c in audit:
        if c.endswith('context_close') and (audit[c]>audit.index).any():raise RuntimeError('Future context')
    return x,audit,{'raw_crosses':int((side!=0).sum()),'all_context_available':int(available.sum()),'after_filters':len(x)}

def main():
    from sniping_lab import load_real_m1
    from dow_ema_lab import rule_bars
    from topdown_lab import macro_bars
    from basket_lab import evaluate,metrics
    m1,manifest=load_real_m1(include_warmup=True)
    out=Path('output/emmanuel_mtf');out.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(Path('output/history_manifest.json').read_bytes()+Path(__file__).read_bytes()+b'v1-003-10-single').hexdigest()
    if (out/'report.json').exists() and json.loads((out/'report.json').read_text()).get('fingerprint')==fingerprint:
        print('Unchanged snapshot/code/config; skipped');return
    frames={n:indicators(rule_bars(m1,n)) for n in FRAMES if n<240}
    for n,tf in ((240,'H4'),(1440,'D1')):
        macro=macro_bars(m1,tf)
        frames[n]=macro_indicators(macro)
    start=pd.Timestamp(manifest['history']['window']['start_utc']);end=pd.Timestamp(manifest['history']['window']['end_utc'])
    cuts=[start,start+(end-start)*.6,start+(end-start)*.8,end];results=[];payload=[]
    for n in (5,15):
      for mode in ('tdi_stoch','macd_stoch','combined','strict'):
       for slope_min in ((0.,) if mode=='macd_stoch' else (0.,.5)):
        x,audit,counts=signals(m1,frames,n,mode,slope_min)
        audit.to_csv(out/f'audit_M{n}_{mode}_{slope_min}.csv')
        for rr in (2.,3.,5.):
         for horizon in (60,180):
          parts={};stats={};excluded={}
          for k,split in enumerate(('development','validation','test')):
            df,excluded[split]=evaluate(m1,x,pd.Series(0,index=x.index),'single',rr,horizon,10.,.260,cuts[k],cuts[k+1])
            stats[split]=metrics(df)
            balance=200.;executed=[]
            for row in df.to_dict('records'):
                if balance<=0:break
                row['pnl_usd']=row['pnl_fixed_base_005lot_usd']*.6;balance+=row['pnl_usd'];row['balance_usd']=balance;executed.append(row)
            eq=np.r_[200.,[r['balance_usd'] for r in executed]]
            stats[split]['account_003']=dict(balance_usd=balance,executed_baskets=len(executed),depleted=balance<=0,max_realized_dd_usd=float((np.maximum.accumulate(eq)-eq).max()))
            parts[split]=executed
          v=stats['validation'];score=v['expectancy_r']-.1*v['max_drawdown_r']/math.sqrt(v['trades']) if v['trades']>=100 else None
          results.append(dict(entry_frame=n,mode=mode,slope_points_per_bar=slope_min,rr=rr,horizon=horizon,filter_audit=counts,excluded=excluded,selection_score=score,**stats));payload.append(parts)
    eligible=[i for i,r in enumerate(results) if r['selection_score'] is not None and r['selection_score']>0]
    selected=max(eligible,key=lambda i:results[i]['selection_score']) if eligible else None
    for i,(r,parts) in enumerate(zip(results,payload)):
        r['selected_on_validation']=i==selected
        for split,rows in parts.items():pd.DataFrame(rows).to_csv(out/f'{i:03d}_{split}.csv',index=False)
    report=dict(fingerprint=fingerprint,sources=SOURCES,source='HistData BID only',window=manifest['history']['window'],configurations=len(results),selected=selected,qualified=len(eligible),results=results,
      limitations=['Emmanuel-inspired formalization, not faithful original indicator/EA parity.','TDI from existing causal implementation; on-screen clock angle replaced by RSI points/bar.','Stochastic uses rawK SMA3 SMA3; broker low/high smoothing parity unverified.','MACD EMA2-EMA13 / SMA7; MACD3/5/5 recorded for audit only, not an enabled timing rule in v1.','D1/H4 use NY17-close with DST and >=95% expected trading-minute coverage; intraday UTC bins retained.','Warmup included only in features, never performance. Test period reused; no fresh temporal holdout.','Single 0.03 lot entry screening only. New shared-stop scale-in and martingale hedge NOT implemented here.','Account DD is realized, not full intraminute equity; margin excluded; gaps may exceed planned SL risk.'],auto_trading=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps({'emmanuel_configurations':len(results),'qualified':len(eligible),'selected':selected,'fingerprint':fingerprint}),flush=True)
if __name__=='__main__':main()
