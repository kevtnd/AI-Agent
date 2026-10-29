"""Exploratory SR/trend daily-loss-budget lab; no orders or original-TMS equivalence."""
import hashlib,json,math,os
from pathlib import Path
import numpy as np
import pandas as pd
from sniping_lab import load_real_m1,prepare_real_snapshot
from dow_ema_lab import rule_bars
from smc_lab import setup_features
from basket_lab import simulate_path,metrics,yearly_diagnostics

COST=.260
PNL=1.20/COST
DAY_LOSS=5*PNL

def feature(b):
    b=setup_features(b)
    e34=b.close.ewm(span=34,adjust=False,min_periods=34).mean()
    e89=b.close.ewm(span=89,adjust=False,min_periods=89).mean()
    b['trend']=np.where((b.close>e34)&(e34>e89)&(e34.diff()>0),1,
                 np.where((b.close<e34)&(e34<e89)&(e34.diff()<0),-1,0))
    b['support']=b.low.shift().rolling(20).min()
    b['resistance']=b.high.shift().rolling(20).max()
    ran=(b.high-b.low).rolling(14).mean()
    b['support_touch']=b.low<=b.support+.5*ran
    b['resistance_touch']=b.high>=b.resistance-.5*ran
    low=b.low.rolling(8).min();high=b.high.rolling(8).max()
    k=(100*(b.close-low)/(high-low).replace(0,np.nan)).rolling(3).mean()
    b['stoch']=np.sign(k-k.rolling(3).mean())
    mac=b.close.ewm(span=12,adjust=False).mean()-b.close.ewm(span=26,adjust=False).mean()
    b['macd']=np.sign(mac-mac.ewm(span=9,adjust=False).mean())
    b['tdi']=np.sign(b.green-b.red).fillna(0)
    b['bounce']=np.where((b.tdi==1)&(b.green.diff()>0)&(b.close>b.open),1,
                  np.where((b.tdi==-1)&(b.green.diff()<0)&(b.close<b.open),-1,0))
    return b

# Reuse the audited minute stop engine; only change the bounded core ladder.
import inspect
_src=inspect.getsource(simulate_path).replace("def simulate_path(","def simulate_martingale(")
_src=_src.replace("method not in METHODS","method not in ('martingale',)")
_src=_src.replace("1/3 if method in ('pyramid','average_pullback') else 1.","1/7")
_src=_src.replace("elif method in ('pyramid','average_pullback') and adds<2 and known==side:","elif method=='martingale' and adds<2 and known==side:")
_src=_src.replace("level=(.5 if method=='pyramid' else .25)*(adds+1)","level=.25*(adds+1)")
_src=_src.replace("hit=progress>=level if method=='pyramid' else progress<=-level","hit=progress<=-level")
_src=_src.replace("add('core',side,1/3,op);adds+=1","add('core',side,(2 if adds==0 else 4)/7,op);adds+=1")
exec(_src,globals())

def evaluate(m1,signals,control,method,rr,horizon,fraction,start,end):
    idx=m1.index;prices=m1[['open','high','low','close']].to_numpy(float)
    dirs=control.reindex(idx).fillna(0).to_numpy(int)
    rows=[];balance=200.;busy=None;day=None;loss_used=0.;skipped=0
    for t,r in signals.iterrows():
        if t<start or t>=end or (busy is not None and t<busy):continue
        today=t.tz_convert('Asia/Ho_Chi_Minh').date()
        if day!=today:day=today;loss_used=0.
        remaining=DAY_LOSS-loss_used
        if remaining<=1e-8 or balance<=0:skipped+=1;continue
        p=idx.get_indexer([t])[0]
        if p<0 or p+horizon>len(idx):continue
        finish=idx[p+horizon-1]+pd.Timedelta(minutes=1)
        # Same-day baskets: budget timezone is fixed and explicit.
        if finish>=end or finish.tz_convert('Asia/Ho_Chi_Minh').date()!=today:continue
        if idx[p+horizon-1]-idx[p]!=pd.Timedelta(minutes=horizon-1):continue
        width=float(r.width)
        # Costs charged at opening; reserve both width risk and <=3 roundtrips.
        cash_risk=min(DAY_LOSS*fraction,remaining,balance)
        units=min(1.,cash_risk/((width+3*COST)*PNL))
        fn=simulate_martingale if method=='martingale' else simulate_path
        result=fn(prices[p:p+horizon],dirs[p:p+horizon],int(r.side),width,method,rr,COST)
        pnl=result['net_r']*width*PNL*units
        loss_used+=max(0.,-pnl) # profits never replenish daily loss allowance
        balance+=pnl
        busy=idx[p+result['exit_offset']]+pd.Timedelta(minutes=1)
        rows.append(dict(entry_utc=t.isoformat(),exit_utc=busy.isoformat(),pnl_usd=pnl,
          balance_usd=balance,base_lots=.05*units,day_gross_loss_usd=loss_used,
          daily_budget_breached=loss_used>DAY_LOSS+1e-6,**result))
    df=pd.DataFrame(rows);q=metrics(df)
    eq=np.r_[200.,df.pnl_usd.cumsum()+200.] if len(df) else np.array([200.])
    q.update(balance_usd=balance,max_realized_drawdown_usd=float((np.maximum.accumulate(eq)-eq).max()),
      daily_budget_breaches=int(df.daily_budget_breached.sum()) if len(df) else 0,
      depleted=balance<=0,skipped_daily_budget_or_depletion=skipped,
      max_base_lots=float(df.base_lots.max()) if len(df) else 0.)
    return df,q

def main():
    if not Path('output/history_manifest.json').exists():prepare_real_snapshot()
    m1,manifest=load_real_m1()
    out=Path('output/daily_risk');out.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256((Path('output/history_manifest.json').read_bytes()+Path(__file__).read_bytes())).hexdigest()
    higher=feature(rule_bars(m1,60))
    cuts=[m1.index.min(),m1.index.min()+(m1.index.max()-m1.index.min())*.6,
          m1.index.min()+(m1.index.max()-m1.index.min())*.8,m1.index.max()]
    results=[];allparts=[]
    for n in (5,15):
        b=feature(rule_bars(m1,n))
        h=higher.trend.reindex(b.index,method='ffill')
        # Block stale H1 context; never use an unclosed or future context.
        stamps=pd.Series(higher.index,index=higher.index).reindex(b.index,method='ffill')
        fresh=(pd.Series(b.index,index=b.index)-stamps)<=pd.Timedelta(hours=2)
        align=(b.trend==h)&fresh&b.valid
        for confirm in ('tdi','tdi_stoch','tdi_macd_stoch'):
            valid=align&(b.bounce==b.trend)&(b.trend!=0)
            if 'stoch' in confirm:valid &= b.stoch==b.trend
            if 'macd' in confirm:valid &= b.macd==b.trend
            sr=np.where(b.trend==1,b.support_touch,b.resistance_touch)
            valid &= sr
            width=np.where(b.trend==1,b.close-b.support+.2,b.resistance-b.close+.2)
            sig=pd.DataFrame({'side':b.trend,'width':width},index=b.index)
            sig=sig[valid&(sig.width>0)]
            for method in ('single','pyramid','average_pullback','hedge_unhedge','martingale'):
                # Hedge at opposing S/R plus contrary TDI; unhedge on trend resumption.
                same=np.where((b.bounce==b.trend)&align,b.trend,0)
                opposite=np.where((b.trend==1)&b.resistance_touch&(b.tdi==-1),-1,
                           np.where((b.trend==-1)&b.support_touch&(b.tdi==1),1,0))
                ctrl=pd.Series(np.where(opposite!=0,opposite,same) if method=='hedge_unhedge'
                               else np.where(sr,same,0),index=b.index)
                for fraction in (.5,1.):
                    parts={};stats={}
                    for k,split in enumerate(('development','validation','test')):
                        parts[split],stats[split]=evaluate(m1,sig,ctrl,method,3.,180,fraction,cuts[k],cuts[k+1])
                    v=stats['validation']
                    score=v['expectancy_r']-.1*v['max_drawdown_r']/math.sqrt(v['trades']) if v['trades']>=100 else None
                    results.append(dict(frame=n,confirmation=confirm,method=method,
                      daily_fraction_per_basket=fraction,raw_signals=len(sig),selection_score=score,**stats))
                    allparts.append(parts)
    eligible=[i for i,r in enumerate(results) if r['selection_score'] is not None and r['selection_score']>0]
    chosen=max(eligible,key=lambda i:results[i]['selection_score']) if eligible else None
    for i,(r,parts) in enumerate(zip(results,allparts)):
        r['selected_on_validation']=i==chosen
        for split,df in parts.items():
            if len(df):df.to_csv(out/f'{i:03d}_{split}.csv',index=False)
    report=dict(snapshot_fingerprint=fingerprint,source='HistData BID',window=manifest['history']['window'],
      daily_loss_budget_usd=DAY_LOSS,cost_price=COST,configurations=len(results),selected=chosen,
      interpretation='5 price dollars at .05 base lot = 23.0769 USD gross losing trades/day; profits do not replenish; lot sizes reduce to budget',
      sources=['https://www.forexfactory.com/thread/291622-trading-made-simple',
               'https://www.forexfactory.com/thread/917569-trading-made-simpler'],
      limitations=['Research interpretation, not faithful original TMS/TMS(r) templates.',
        'Reused time test; no untouched holdout. H1 EMA trend, rolling prior 20-bar SR, TDI bounce on closed bars.',
        'MACD12/26/9 and Stoch8/3/3 are explicit hypotheses; no claim original TMS uses MACD.',
        'Same-day baskets only. Daily budget measured by losing realized baskets; gap losses can exceed it and are reported.',
        'Equity intraminute and broker lot steps unverified; fractional lots illustrative; margin ignored.',
        'Martingale capped 1:2:4 within three core legs with total <=base exposure, hard structural/net stop; not unlimited doubling.'],
      results=results,auto_trading=False)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    pd.json_normalize(results).to_csv(out/'comparison.csv',index=False)
    print(json.dumps({'daily_risk_configurations':len(results),'selected':chosen,'fingerprint':fingerprint}))
if __name__=='__main__':main()
