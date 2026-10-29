"""Source-inspired ENTRY SCREEN, not native EA reproduction or original performance.
Uses common 3R/180m exits, no trailing/news/multi-position emulation.
"""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0,'src')
import ast,io,zipfile,datetime as dt
from zoneinfo import ZoneInfo
NY=ZoneInfo('America/New_York')
HORIZON_MINUTES=60
# Load only audited pure functions; importing the research entrypoints would
# unnecessarily import network collectors and optional training dependencies.
src=Path('src')
for filename,names in [('agent.py',['ny_close_bars']),('history_bulk.py',['decode_month']),('sniping_lab.py',['label_events','choose_nonoverlapping','trade_metrics'])]:
    tree=ast.parse((src/filename).read_text())
    for node in tree.body:
        if isinstance(node,ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(src/filename),'exec'),globals())
def load_real_m1(include_warmup=True):
    manifest=json.loads(Path('output/history_manifest.json').read_text());frames=[]
    for s in manifest['files']:
        y,mo=map(int,s['month'].split('-'));payload=Path(f'cache/histdata/XAUUSD-{y}{mo:02d}.zip').read_bytes()
        assert hashlib.sha256(payload).hexdigest()==s['sha256_zip']
        frames.append(decode_month(payload,y,mo))
    m=pd.concat(frames).sort_index();w=manifest['history']['window'];begin=manifest.get('warmup',{}).get('start_utc',w['start_utc'])
    m=m[(m.index>=pd.Timestamp(begin))&(m.index<pd.Timestamp(w['end_utc']))]
    assert not m.index.has_duplicates
    return m,manifest

def bars(m,n):
    g=m.resample(f'{n}min',label='right',closed='left')
    b=g.agg({'open':'first','high':'max','low':'min','close':'last'})
    return b[g.close.count()==n].copy()

def features(b):
    b=b.copy();prev=b.close.shift()
    tr=pd.concat([b.high-b.low,(b.high-prev).abs(),(b.low-prev).abs()],axis=1).max(axis=1)
    b['atr']=tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    for n in (34,50,89,200):b[f'e{n}']=b.close.ewm(span=n,adjust=False,min_periods=n).mean()
    return b

def context(b,h,prefix,age):
    h=h.copy();h[prefix+'_context_time']=h.index
    h=h.rename(columns={c:prefix+'_'+c for c in h if c!=prefix+'_context_time'})
    out=pd.merge_asof(b,h,left_index=True,right_index=True,direction='backward',tolerance=pd.Timedelta(hours=age))
    time=out[prefix+'_context_time'].dropna()
    assert (time<=time.index).all()
    return out

def main():
    m,manifest=load_real_m1(include_warmup=True)
    higher={}
    for tf,min_count in [('H1',60),('H4',168),('D1',1000)]:
        h=ny_close_bars(m,tf);higher[tf]=features(h[h.m1_count>=min_count])
    h1,h4,d=[higher[k] for k in ['H1','H4','D1']]
    d['slope']=d.e50.diff()
    b5=features(bars(m,5));b15=features(bars(m,15));signals=[]
    # Nyao-inspired simplified trend score; no claim of exact source score normalization.
    b=context(b5,d[['close','e50','slope']], 'd',30)
    direction=np.sign((b.close-b.e200)+(b.close-b.close.shift(192)))
    side=np.where((b.d_close>b.d_e50*1.005)&(b.d_slope>0)&(direction>0),1,np.where((b.d_close<b.d_e50*.995)&(b.d_slope<0)&(direction<0),-1,0))
    signals.append(('Nyao-inspired M5 ENTRY PROXY',b,side,pd.Series(20.,index=b.index)))
    # CLMCA v1 inspired closed-bar signal, EMA ADX as in public core.
    b=context(context(b15,h1[['close','e34','e89']],'h1',2),h4[['close','e34','e89']],'h4',6)
    eh=b.high.ewm(span=34,adjust=False).mean();el=b.low.ewm(span=34,adjust=False).mean()
    up=b.high.diff();dn=-b.low.diff();p=up.where((up>dn)&(up>0),0).ewm(span=14,adjust=False).mean();q=dn.where((dn>up)&(dn>0),0).ewm(span=14,adjust=False).mean()
    adx=(100*(p-q).abs()/(p+q+1e-9)).ewm(span=14,adjust=False).mean()
    ok=(b.h1_close>b.h1_e34)&(b.h1_close>b.h1_e89)&(b.h4_close>b.h4_e34)&(b.h4_close>b.h4_e89)&(adx>=22)&((eh-el)>=.7646233157450126*b.atr)&((b.e34-b.e34.shift(3))>=.1592965241135443*b.atr)&((b.low.shift()<=eh.shift())|(b.low.shift()<=b.e89.shift()))&(b.close>b.open)&(b.close>eh)&(b.close>b.e89)
    width=m.open.reindex(b.index)-b.e89+.9557791446812658*b.atr
    signals.append(('CLMCA-inspired M15 ENTRY PROXY',b,np.where(ok,1,0),width))
    # FVG-inspired market entry after zone rejection, deliberately not original limit/scoring logic.
    b=context(b15,h1[['e50','e200']],'h1',2)
    bull=(b.low.shift()>b.high.shift(3))&(b.low<=b.low.shift())&(b.close>b.low.shift())&(b.h1_e50>b.h1_e200)
    bear=(b.high.shift()<b.low.shift(3))&(b.high>=b.high.shift())&(b.close<b.high.shift())&(b.h1_e50<b.h1_e200)
    side=np.select([bull,bear],[1,-1],0)
    entry=m.open.reindex(b.index);stop=np.where(side==1,b.high.shift(3)-3.,b.low.shift(3)+3.)
    signals.append(('FvgGold-inspired M15 ENTRY PROXY',b,side,pd.Series(side*(entry-stop),index=b.index)))
    start=pd.Timestamp(manifest['history']['window']['start_utc']);end=pd.Timestamp(manifest['history']['window']['end_utc']);cuts=[start,start+(end-start)*.6,start+(end-start)*.8,end]
    out=Path('output/external_ea_screen');out.mkdir(exist_ok=True)
    records=[]
    for i,(name,b,side,width) in enumerate(signals):
        x=pd.DataFrame({'signal_side':side,'atr_price':width},index=b.index);x=x[(x.signal_side!=0)&(x.atr_price>0)].dropna();x=x[(x.index>=start)&(x.index<end)]
        ev=label_events(m,x,1.,3.,horizon=180)
        if len(ev):ev=ev[ev.side==ev.signal_side]
        rec={'name':name,'raw_signals':len(x),'parts':{}}
        for k,part in enumerate(['development','validation','test']):
            z=ev[(ev.entry_utc>=cuts[k])&(ev.entry_utc<cuts[k+1])&(ev.label_end<cuts[k+1])] if len(ev) else ev
            z=choose_nonoverlapping(z,np.ones(len(z)),.5) if len(z) else z
            metrics=trade_metrics(z,.260)
            # Fixed 0.05 lot illustration; stop entries when balance <=0, no margin model.
            balance=200.;peak=200.;dd=0.;trades=[]
            for _,t in z.iterrows():
                if balance<=0:break
                pnl=(t.gross_r*t.stop_distance_price-.260)*(1.20/.260);balance+=pnl;peak=max(peak,balance);dd=max(dd,peak-balance)
                trades.append({'entry_utc':str(t.entry_utc),'exit_utc':str(t.exit_utc),'pnl_usd':pnl,'balance_usd':balance,'base_lots':.05,'core_legs':1,'hedge_cycles':0,'reason':'common_3R_180m_exit','net_r':t.gross_r-.260/t.stop_distance_price})
            pd.DataFrame(trades).to_csv(out/f'{i:03d}_{part}.csv',index=False)
            rec['parts'][part]={'all_signal_metrics':metrics,'executed_baskets':len(trades),'balance_usd':balance,'max_realized_dd_usd':dd,'depleted':balance<=0}
        records.append(rec);print(name,rec['parts'],flush=True)
    report={'status':'ENTRY_PROXY_SCREEN_ONLY_NOT_NATIVE_EA_BACKTEST','source_run':'40836042871','window':manifest['history']['window'],'cuts':[str(c) for c in cuts],'manifest_sha256':hashlib.sha256(Path('output/history_manifest.json').read_bytes()).hexdigest(),'selected':None,'results':records,'limitations':['No MT5 runtime available. Not original EA performance.','Common 3R/180m exits replace native trailing/ladder/checkpoint exits.','Nyao simplified score; no news/pause/checkpoint logic. CLMCA single-position UTC alignment approximation. FvgGold has no exact quality score, OB or limit execution.','No new optimization or selection. Existing test reused.','Fixed spread .260; calibrated USD conversion; margin omitted; realized DD only.']}
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
if __name__=='__main__':main()
