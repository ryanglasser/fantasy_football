"""Phase 3: public utilization data and shared GRU training optimization.
Offline research only; no changes to production forecasts.
"""
import argparse, io, json, time, copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import update as u
import phase2 as p2

KEY=['game_id','player_id']
SNAP=['offense_snaps','offense_pct']
PLAY=['rz_targets','rz_carries','rz_pass_attempts','inside10_targets','inside10_carries','inside5_carries','third_down_targets','third_down_carries','air_yards_per_target','deep_targets','rz_target_share','rz_carry_share']
DERIVED=['targets_per_snap','carries_per_snap','opportunities_per_snap']
UTIL=SNAP+PLAY+DERIVED
MASK=['snap_available','pbp_available']
EXTRA=UTIL+MASK

def download(path,cols):
    return pd.read_parquet(io.BytesIO(u.fetch(u.BASE+path).content),columns=cols)

def snap_summary(s,ids):
    ids=ids[['gsis_id','pfr_id']].dropna().drop_duplicates()
    # Refuse ambiguous IDs rather than matching players by similar names.
    ids=ids[~ids.pfr_id.duplicated(False)&~ids.gsis_id.duplicated(False)]
    s=s.merge(ids,left_on='pfr_player_id',right_on='pfr_id',how='inner',validate='many_to_one').rename(columns={'gsis_id':'player_id'})
    s=s[KEY+SNAP].drop_duplicates()
    s=s[~s.duplicated(KEY,False)]
    s['offense_pct']=pd.to_numeric(s.offense_pct,errors='coerce')
    # Source uses fractions; handle explicit 0–100 percentages conservatively.
    if s.offense_pct.max()>1.01:s['offense_pct']/=100.
    s['offense_pct']=s.offense_pct.where(s.offense_pct.between(0,1))
    return s

def play_summary(df):
    df=df[df.season_type.eq('REG')&df.play_type.isin(['run','pass'])&df.two_point_attempt.fillna(0).eq(0)].copy()
    df['posteam']=df.posteam.map(u.norm_team)
    df=df.drop_duplicates(['game_id','play_id'])
    rz=df.yardline_100.between(1,20);ten=df.yardline_100.between(1,10);five=df.yardline_100.between(1,5)
    passes=df.pass_attempt.eq(1);runs=df.rush_attempt.eq(1)
    targets=passes&df.receiver_player_id.notna()
    carries=runs&df.rusher_player_id.notna()
    parts=[]
    for col,role,counts in [
        ('receiver_player_id',targets,{'rz_targets':rz,'inside10_targets':ten,'third_down_targets':df.down.eq(3),'deep_targets':df.air_yards.ge(20)}),
        ('rusher_player_id',carries,{'rz_carries':rz,'inside10_carries':ten,'inside5_carries':five,'third_down_carries':df.down.eq(3)}),
        ('passer_player_id',passes&df.passer_player_id.notna(),{'rz_pass_attempts':rz})]:
        q=df.loc[role,['game_id','posteam',col]].rename(columns={col:'player_id','posteam':'team'})
        for k,v in counts.items():q[k]=v.loc[role].astype(int)
        if col=='receiver_player_id':
            q['air_sum']=df.loc[role,'air_yards'].fillna(0);q['air_count']=df.loc[role,'air_yards'].notna().astype(int)
        parts.append(q.groupby(KEY+['team'],as_index=False).sum(numeric_only=True))
    p=pd.concat(parts,ignore_index=True).groupby(KEY+['team'],as_index=False).sum(numeric_only=True)
    p['air_yards_per_target']=p.air_sum.div(p.air_count.where(p.air_count>0))
    # Shares of identified team red-zone opportunities, not all NFL plays.
    for count,name in [('rz_targets','rz_target_share'),('rz_carries','rz_carry_share')]:
        denom=p.groupby(['game_id','team'])[count].transform('sum')
        p[name]=p[count].div(denom.where(denom>0)).fillna(0)
    covered=df[['game_id','posteam']].drop_duplicates().rename(columns={'posteam':'team'})
    return p[KEY+['team']+PLAY],covered

def enrich(raw):
    h=raw.copy();years=sorted(int(v) for v in h.season.unique());current=max(years)
    ids=None;notes=[];snaps=[];plays=[];covered=[]
    for year in years:
        sp=u.STATE/f'phase3-snap-v1-{year}.parquet'
        pp=u.STATE/f'phase3-play-v1-{year}.parquet'
        cp=u.STATE/f'phase3-covered-v1-{year}.parquet'
        try:
            if year<current and sp.exists():s=pd.read_parquet(sp)
            else:
                if ids is None:ids=download('players/players.parquet',['gsis_id','pfr_id'])
                s=snap_summary(download(f'snap_counts/snap_counts_{year}.parquet',['game_id','pfr_player_id','offense_snaps','offense_pct']),ids)
                s.to_parquet(sp,index=False)
            snaps.append(s)
        except Exception as e:
            notes.append(f'Snap counts {year}: {e}')
            if sp.exists():snaps.append(pd.read_parquet(sp))
        try:
            if year<current and pp.exists() and cp.exists():p=pd.read_parquet(pp);c=pd.read_parquet(cp)
            else:
                p,c=play_summary(download(f'pbp/play_by_play_{year}.parquet',['game_id','play_id','season_type','play_type','two_point_attempt','posteam','yardline_100','pass_attempt','rush_attempt','receiver_player_id','rusher_player_id','passer_player_id','down','air_yards']))
                p.to_parquet(pp,index=False);c.to_parquet(cp,index=False)
            plays.append(p);covered.append(c)
        except Exception as e:
            notes.append(f'Play-by-play {year}: {e}')
            if pp.exists() and cp.exists():plays.append(pd.read_parquet(pp));covered.append(pd.read_parquet(cp))
    if snaps:h=h.merge(pd.concat(snaps).drop_duplicates(KEY),on=KEY,how='left',validate='many_to_one')
    else:
        for c in SNAP:h[c]=np.nan
    if plays:
        h=h.merge(pd.concat(covered).drop_duplicates().assign(pbp_available=1.),on=['game_id','team'],how='left',validate='many_to_one')
        h=h.merge(pd.concat(plays).drop_duplicates(KEY+['team']),on=KEY+['team'],how='left',validate='many_to_one')
        for c in PLAY:
            if c!='air_yards_per_target':h.loc[h.pbp_available.eq(1),c]=h.loc[h.pbp_available.eq(1),c].fillna(0)
    else:
        h['pbp_available']=0.
        for c in PLAY:h[c]=np.nan
    h['pbp_available']=h.pbp_available.fillna(0)
    h['snap_available']=h.offense_pct.notna().astype(float)
    for c,n in [('targets_per_snap',h.targets),('carries_per_snap',h.carries),('opportunities_per_snap',h.targets+h.carries)]:
        h[c]=n.div(h.offense_snaps.where(h.offense_snaps>0))
    coverage={str(year):{'rows':int(len(g)),'snap_pct':round(100*float(g.snap_available.mean()),2),'pbp_pct':round(100*float(g.pbp_available.mean()),2)} for year,g in h.groupby('season')}
    print('Phase3 utilization coverage',json.dumps(coverage),flush=True)
    for n in notes:print('Phase3 data warning',n,flush=True)
    return h,coverage,notes

def features(h):
    h=h.sort_values(['player_id','period']).reset_index(drop=True)
    d,s,ctx=p2.features(h)
    g=h.groupby('player_id',sort=False)
    seq=[]
    # Keep unknown measurements as NaN until train-only imputation; padding
    # and feed availability are distinct. All utilization features are lagged.
    for lag in range(p2.MAX_WINDOW,0,-1):
        seq.append(g[EXTRA].shift(lag).reindex(d.index).to_numpy(dtype=np.float32))
    ext=np.stack(seq,axis=1)
    for c in EXTRA:
        for w in (3,8):
            ctx[f'{c}_{w}']=g[c].transform(lambda v:v.shift(1).rolling(w,min_periods=1).mean()).reindex(d.index)
    return d,np.concatenate([s[:,:,:-1],ext,s[:,:,-1:]],axis=-1),ctx

def tensors(s,x,y,train,expanded):
    if not expanded:
        s=np.concatenate([s[:,:,:25],s[:,:,-1:]],axis=-1);x=x[:,:69]
    s=s[:,-8:];mask=s[:,:,-1:];v=s[:,:,:-1]
    observed=v[train][mask[train,:,0]>0]
    med=np.nan_to_num(np.nanmedian(observed,axis=0),nan=0.,posinf=0.,neginf=0.)
    observed=np.where(np.isfinite(observed),observed,med)
    ss=StandardScaler().fit(observed)
    v=np.where(np.isfinite(v),v,med)
    s=np.concatenate([ss.transform(v.reshape(-1,v.shape[-1])).reshape(v.shape)*mask,mask],axis=-1).astype(np.float32)
    med=np.nan_to_num(np.nanmedian(x[train],axis=0),nan=0.,posinf=0.,neginf=0.)
    x=np.where(np.isfinite(x),x,med);x=StandardScaler().fit(x[train]).transform(x).astype(np.float32)
    ys=StandardScaler().fit(y[train])
    return torch.from_numpy(s),torch.from_numpy(x),torch.from_numpy(ys.transform(y).astype(np.float32)),ys

def balanced(y,p,pos):
    return float(np.mean([np.abs(y[pos==k]-p[pos==k]).mean() for k in u.POS if (pos==k).any()]))

def train_model(s,x,y,pos,train,stop,eval_ids,cfg,seed=42):
    start=time.monotonic();torch.manual_seed(seed);rng=np.random.default_rng(seed)
    st,xt,yt,ys=tensors(s,x,y,train,cfg['util'])
    model=p2.Shared(p2.config('GRU',hidden=32,dropout=.2,loss='mae'),st.shape[-1],xt.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.01)
    scheduler=None
    if cfg['schedule']=='cosine':scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=cfg['epochs'],eta_min=.0001)
    if cfg['schedule']=='plateau':scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=3,min_lr=.0001)
    best=float('inf');state=None;best_epoch=0;curve=[]
    def predict(ids):
        model.eval()
        with torch.no_grad():
            return np.maximum(0,ys.inverse_transform(model(st[ids],xt[ids]).numpy()))
    for epoch in range(1,cfg['epochs']+1):
        model.train()
        for ids in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/512)))):
            opt.zero_grad();pred=model(st[ids],xt[ids]);loss=(pred-yt[ids]).abs().mean()
            loss.backward();nn.utils.clip_grad_norm_(model.parameters(),2.);opt.step()
        error=balanced(y[stop],predict(stop),pos[stop])
        curve.append(round(error,5))
        if error<best-.0001:
            best=error;state=copy.deepcopy(model.state_dict());best_epoch=epoch
        if scheduler is not None:
            if cfg['schedule']=='plateau':scheduler.step(error)
            else:scheduler.step()
        if cfg['patience'] and epoch-best_epoch>=cfg['patience']:break
    if cfg['patience']:model.load_state_dict(state)
    result=predict(eval_ids)
    if not np.isfinite(result).all():raise ValueError('nonfinite predictions')
    return result,{'epochs_run':epoch,'chosen_epoch':best_epoch if cfg['patience'] else epoch,'early_stop_best_mae':round(best,4),'parameters':sum(p.numel() for p in model.parameters()),'context_features':xt.shape[-1],'sequence_channels':st.shape[-1],'seconds':round(time.monotonic()-start,2),'curve':curve}

def benchmark(h,coverage,notes):
    d,s,ctx=features(h);x=ctx.to_numpy(dtype=np.float32);y=u.targets(d).astype(np.float32);pos=d.position.to_numpy();period=d.period.to_numpy();weeks=np.unique(period)
    if len(weeks)<45:raise ValueError('Not enough completed weeks')
    # Separate chronological partitions: fit, early-stopping/scheduler,
    # configuration selection, and retrospective final test.
    stop_start=weeks[-20];val_start=weeks[-16];test_start=weeks[-8]
    train=np.flatnonzero(period<stop_start);stop=np.flatnonzero((period>=stop_start)&(period<val_start));val=np.flatnonzero((period>=val_start)&(period<test_start));test=np.flatnonzero(period>=test_start)
    base=np.maximum(0,u.baseline(d))
    configs=[]
    def add(name,util,epochs,schedule='constant',patience=0):configs.append(dict(name=name,util=util,epochs=epochs,schedule=schedule,patience=patience))
    add('Phase 2 control',False,12);add('Utilization only',True,12)
    for use in (False,True):
        label='Utilization' if use else 'Original'
        for epochs in (24,48):add(f'{label} {epochs} epochs',use,epochs)
        add(f'{label} cosine + early stop',use,48,'cosine',7)
        add(f'{label} plateau + early stop',use,48,'plateau',7)
        add(f'{label} constant + early stop',use,48,'constant',7)
    rows=[]
    for c in configs:
        pred,info=train_model(s,x,y,pos,train,stop,val,c)
        ev=p2.evaluate(d,y,pred,val,base)
        rows.append({'config':c,'training':info,'validation':ev})
        print('Phase3 validation',c['name'],ev['balanced_mae'],json.dumps(info),flush=True)
    chosen=min(rows,key=lambda r:r['validation']['balanced_mae'])
    finalists=[rows[0],rows[1],chosen]
    for use in (False,True):
        best=min((r for r in rows if r['config']['util']==use),key=lambda r:r['validation']['balanced_mae'])
        if best not in finalists:finalists.append(best)
    tests={}
    for r in finalists:
        c=r['config'];p,info=train_model(s,x,y,pos,train,stop,test,c)
        tests[c['name']]=p2.evaluate(d,y,p,test,base)
    winner=chosen['config']['name']
    report={'generated':u.timestamp(),'status':'research only; production unchanged','coverage':coverage,'warnings':notes,'candidate_count':len(rows),'train_rows':len(train),'stop_rows':len(stop),'validation_rows':len(val),'test_rows':len(test),'stop_start':int(stop_start),'validation_start':int(val_start),'test_start':int(test_start),'through':int(weeks[-1]),'winner':chosen['config'],'training':chosen['training'],'candidates':rows,'test_finalists':tests,'selected_test':tests[winner],'control_test':tests['Phase 2 control'],'gain':round(tests['Phase 2 control']['balanced_mae']-tests[winner]['balanced_mae'],4),'utilization_features':EXTRA,'caveat':'Retrospective test reused from earlier phases; all models conditional on recorded appearances. Prior-game utilization only; missing data explicitly masked. No historical injury adjustments or external forecasts. Production unchanged.'}
    print('Phase3 result',json.dumps({k:report[k] for k in ['winner','training','gain','coverage','selected_test','control_test','test_finalists']}),flush=True)
    return report

def smoke():
    q=pd.DataFrame([dict(game_id='g',play_id=i,season_type='REG',play_type=t,two_point_attempt=0,posteam='NO',yardline_100=y,pass_attempt=int(t=='pass'),rush_attempt=int(t=='run'),receiver_player_id='WR' if t=='pass' else None,rusher_player_id='RB' if t=='run' else None,passer_player_id='QB' if t=='pass' else None,down=3,air_yards=12) for i,(t,y) in enumerate([('pass',15),('run',4),('pass',30)])])
    p,c=play_summary(q);p=p.set_index('player_id')
    assert p.loc['WR','rz_targets']==1 and p.loc['RB','inside5_carries']==1 and p.loc['QB','rz_pass_attempts']==1
    rng=np.random.default_rng(2);s=rng.normal(size=(80,16,45)).astype(np.float32);s[:,:,-1]=1;x=rng.normal(size=(80,107)).astype(np.float32);y=rng.normal(size=(80,3)).astype(np.float32);pos=np.resize(np.array(u.POS),80)
    for use in (False,True):
        pred,info=train_model(s,x,y,pos,np.arange(40),np.arange(40,56),np.arange(56,80),dict(util=use,epochs=2,schedule='plateau',patience=1))
        assert pred.shape==(24,3) and np.isfinite(pred).all()
    print('Phase3 smoke passed',flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');args=a.parse_args()
    if args.smoke:smoke();return
    data=json.loads((u.SITE/'data.json').read_text());h=pd.read_parquet(u.STATE/'history.parquet')
    if data.get('week'):h=h[h.period<data['season']*100+data['week']]
    h,coverage,notes=enrich(h)
    if h.snap_available.mean()<.5 or h.pbp_available.mean()<.5:
        raise ValueError('Utilization coverage below 50%; do not publish misleading comparison')
    report=benchmark(h,coverage,notes);u.write_json(u.STATE/'phase3.json',report)
    print('Phase3 completed; production unchanged',flush=True)
if __name__=='__main__':main()
