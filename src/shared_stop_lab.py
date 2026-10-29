"""Bounded shared structural-stop research; hypothetical BID fills, no orders."""
import json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd

SPREAD=.260
USD_PER_PRICE_LOT=(1.20/.260)/.05

def simulate_shared(ohlc,control,side,width,add_lot=0.,gap=5.,hedge_lot=0.,rr=3.,risk_matched=False):
    """control contains fresh closed-candle decisions only. Stop wins ambiguous bars.
    One add, two hedge cycles, gross<=.12; hard original stop and net cash loss cap.
    Intrabar equity extrema/DD are conservative OHLC bounds, not tick chronology.
    """
    p=np.asarray(ohlc,float);control=np.asarray(control,int)
    if not 0<width<=10 or side not in (-1,1) or not len(p) or len(p)!=len(control):raise ValueError('Invalid shared-stop input')
    if add_lot not in (0.,.02,.03) or hedge_lot not in (0.,.03,.06) or gap not in (5.,6.):raise ValueError('Unsupported ladder')
    first=float(p[0,0]);stop=first-side*width
    base_risk=(.03*width+SPREAD*.03)*USD_PER_PRICE_LOT
    planned=(.03*width+add_lot*max(0.,width-gap)+SPREAD*(.03+add_lot+2*hedge_lot))*USD_PER_PRICE_LOT
    scale=base_risk/planned if risk_matched else 1.
    cap=planned*scale;target=rr*base_risk*scale
    legs=[];fees=0.;realized=0.;added=False;cycles=0;gross=0.;netmax=0.;mae=0.;mfe=0.;peak=0.;dd_bound=0.;events=[]
    def value(price):return realized-fees+sum(s*l*(price-e)*USD_PER_PRICE_LOT for _,s,l,e in legs)
    def opening(kind,sign,lots,price,i):
        nonlocal fees,gross,netmax
        lots*=scale
        if sum(x[2] for x in legs)+lots>.12+1e-10:return False
        legs.append((kind,sign,lots,price));fees+=SPREAD*lots*USD_PER_PRICE_LOT
        gross=max(gross,sum(x[2] for x in legs));netmax=max(netmax,abs(sum(x[1]*x[2] for x in legs)))
        events.append(dict(minute=i,event='open_'+kind,side=sign,lots=lots,price=price,shared_stop=stop));return True
    def finish(pnl,i,reason):
        return dict(pnl_usd=float(pnl),net_r=float(pnl/base_risk/scale),exit_offset=i,reason=reason,core_legs=1+int(added),hedge_cycles=cycles,
          fees_usd=fees,peak_gross_lots=gross,peak_abs_net_lots=netmax,planned_loss_cap_usd=cap,initial_lots=.03*scale,
          shared_stop=stop,mae_ohlc_bound_usd=max(mae,-pnl,0.),mfe_ohlc_bound_usd=max(mfe,pnl,0.),max_intrabar_dd_bound_usd=max(dd_bound,peak-pnl),events=events)
    opening('core',side,.03,first,0)
    for i,(op,hi,lo,cl) in enumerate(p):
        v=value(op)
        if side*(op-stop)<=0:return finish(v,i,'structure_gap')
        if v<=-cap:return finish(v,i,'cash_gap')
        if v>=target:return finish(v,i,'target_gap_actual')
        known=int(control[i])
        h=next((x for x in legs if x[0]=='hedge'),None)
        if h is not None and known==side:
            realized+=h[1]*h[2]*(op-h[3])*USD_PER_PRICE_LOT;legs.remove(h)
            events.append(dict(minute=i,event='close_hedge',side=h[1],lots=h[2],price=op))
        elif h is None and hedge_lot and known==-side and cycles<2:
            if opening('hedge',-side,hedge_lot,op,i):cycles+=1
        if add_lot and not added and known==side and side*(op-first)<=-gap and side*(op-stop)>0:
            # Preserve absolute stop and reject cost/planned-stop risk beyond original cap.
            risk_at_stop=value(stop)-SPREAD*add_lot*scale*USD_PER_PRICE_LOT+side*add_lot*scale*(stop-op)*USD_PER_PRICE_LOT
            if risk_at_stop>=-cap-1e-8:
                added=opening('core',side,add_lot,op,i)
        v=value(op)
        if v<=-cap:return finish(v,i,'fee_stop')
        structural_hit=lo<=stop if side==1 else hi>=stop
        a,b=value(hi),value(lo);worst,best=min(a,b),max(a,b)
        # Bound excursions up to reachable exits; do not count price beyond a closed position.
        worst=max(worst,-cap) if not structural_hit else min(v,value(stop))
        best=min(best,target)
        mae=max(mae,-min(v,worst,0.));mfe=max(mfe,best,0.);dd_bound=max(dd_bound,peak-min(v,worst));peak=max(peak,best,v)
        if min(a,b)<=-cap:return finish(-cap,i,'cash_stop')
        if structural_hit:return finish(value(stop),i,'shared_structure_stop')
        if max(a,b)>=target:return finish(target,i,'basket_target')
    return finish(value(p[-1,3]),len(p)-1,'timeout')

def evaluate(m1,signals,control,config,start,end):
    idx=m1.index;prices=m1[['open','high','low','close']].to_numpy(float);dirs=control.reindex(idx).fillna(0).to_numpy(int)
    rows=[];busy=None;balance=200.;excluded=0;h=config['horizon']
    for t,r in signals.iterrows():
        if t<start or t>=end or (busy is not None and t<busy) or balance<=0:continue
        p=idx.get_indexer([t])[0]
        if p<0 or p+h>len(idx) or idx[p+h-1]+pd.Timedelta(minutes=1)>=end or idx[p+h-1]-idx[p]!=pd.Timedelta(minutes=h-1):excluded+=1;continue
        q=simulate_shared(prices[p:p+h],dirs[p:p+h],int(r.signal_side),float(r.atr_price),**{k:v for k,v in config.items() if k!='horizon'})
        busy=idx[p+q['exit_offset']]+pd.Timedelta(minutes=1);balance+=q['pnl_usd'];q.pop('events')
        rows.append(dict(entry_utc=t.isoformat(),exit_utc=busy.isoformat(),balance_usd=balance,**q))
    a=np.array([r['pnl_usd'] for r in rows]);eq=np.r_[200.,200.+a.cumsum()];loss=-a[a<0].sum()
    return rows,dict(trades=len(a),pnl_usd=float(a.sum()),balance_usd=balance,win_rate=float((a>0).mean()) if len(a) else 0.,
      profit_factor=float(a[a>0].sum()/loss) if loss else None,max_realized_dd_usd=float((np.maximum.accumulate(eq)-eq).max()),depleted=balance<=0,excluded_horizon=excluded)

def main():
    from sniping_lab import load_real_m1
    from dow_ema_lab import rule_bars
    from topdown_lab import macro_bars
    from emmanuel_mtf_lab import indicators,signals,macro_indicators
    m1,manifest=load_real_m1(include_warmup=True);frames={n:indicators(rule_bars(m1,n)) for n in (5,15,30,60)}
    for n,tf in ((240,'H4'),(1440,'D1')):
        b=macro_bars(m1,tf);frames[n]=macro_indicators(b)
    out=Path('output/shared_stop');out.mkdir(parents=True,exist_ok=True)
    fingerprint=hashlib.sha256(Path('output/history_manifest.json').read_bytes()+Path(__file__).read_bytes()+Path('src/emmanuel_mtf_lab.py').read_bytes()).hexdigest()
    start=pd.Timestamp(manifest['history']['window']['start_utc']);end=pd.Timestamp(manifest['history']['window']['end_utc']);cuts=[start,start+(end-start)*.6,start+(end-start)*.8,end]
    results=[]
    for n in (5,15):
      x,audit,counts=signals(m1,frames,n,'tdi_stoch',0.)
      b=frames[n];ran=(b.high-b.low).rolling(14).mean()
      same=(b.ready&(b.rejection==b.tdi_side)&(b.tdi_side!=0)&pd.Series(np.where(b.tdi_side==1,b.low<=b.support+.5*ran,b.high>=b.resistance-.5*ran),index=b.index))
      # Local opposing S/R rejection: pullback hedge hypothesis, not confirmed macro reversal.
      ctrl=b.tdi_side.where(same,0)
      for add,gap,hedge in [(0.,5.,0.),(.02,5.,0.),(.03,5.,0.),(.02,6.,0.),(.03,6.,0.),(0.,5.,.03),(0.,5.,.06)]:
       for matched in (False,True):
        for rr in (2.,3.):
         for horizon in (60,180):
          config=dict(add_lot=add,gap=gap,hedge_lot=hedge,rr=rr,risk_matched=matched,horizon=horizon);stats={};parts={}
          for k,split in enumerate(('development','validation','test')):parts[split],stats[split]=evaluate(m1,x,ctrl,config,cuts[k],cuts[k+1])
          v=stats['validation'];score=(v['pnl_usd']-.1*v['max_realized_dd_usd']) if v['trades']>=100 and not v['depleted'] else None
          i=len(results);results.append(dict(frame=n,config=config,filter_audit=counts,selection_score=score,**stats))
          for split,rows in parts.items():pd.DataFrame(rows).to_csv(out/f'{i:03d}_{split}.csv',index=False)
    eligible=[i for i,r in enumerate(results) if r['selection_score'] is not None and r['selection_score']>0]
    selected=max(eligible,key=lambda i:results[i]['selection_score']) if eligible else None
    report=dict(fingerprint=fingerprint,configurations=len(results),qualified=len(eligible),selected=selected,window=manifest['history']['window'],results=results,auto_trading=False,
      limitations=['User-lot shared-stop research, not original TMS/Emmanuel EA.','One add only, max2 hedge cycles, gross<=.12. Reversal-classified hedge and structure trailing NOT implemented in v1.','Control is provisional closed local rejection/TDI; no discretionary reversal certainty.','Costs charged once per opened leg; BID proxy, no spread history, slippage, lot-step or margin model.','Intrabar extrema/DD are OHLC bounds, not exact tick-order equity.','No new daily loss budget assumed; net per-basket cap declared, gaps can exceed it.','Fixed-lot and risk-matched cases separate; reused time test, no fresh holdout.'])
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False));print(json.dumps({'shared_stop_configurations':len(results),'qualified':len(eligible),'selected':selected,'fingerprint':fingerprint}),flush=True)
if __name__=='__main__':main()
