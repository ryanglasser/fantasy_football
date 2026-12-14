"""Temporary offline ranking-loss and feature ablation research. No deployment."""
import argparse, io, json, time, copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import update as u
import gru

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

def metrics(y,p,period,pos,base):
    """Pair decisions use prior baseline to select plausible weekly starters.
    Actual ties excluded; prediction ties get half credit and half regret."""
    e=p-y
    out={'mae':round(float(np.abs(e).mean()),4),'rmse':round(float(np.sqrt((e*e).mean())),4),
         'bias':round(float(e.mean()),4),'samples':int(len(y))}
    credit=regret=0.;n=0
    # Same-position comparisons, plus RB/WR/TE flex in a separate metric.
    def pairs(group):
        total=correct=lost=0.
        for wk in np.unique(period):
            ids=np.flatnonzero((period==wk)&np.isin(pos,group))
            limit=24 if group in (['QB'],['TE']) else 48 if len(group)==1 else 72
            ids=ids[np.argsort(-base[ids],kind='stable')[:limit]]
            i,j=np.triu_indices(len(ids),1);a,b=ids[i],ids[j]
            # Comparable prior projected scores (within 5 fantasy points).
            keep=(np.abs(base[a]-base[b])<=5)&(np.abs(y[a]-y[b])>1e-8)
            a,b=a[keep],b[keep];delta=y[a]-y[b];decision=p[a]-p[b]
            c=np.where(np.abs(decision)<=1e-8,.5,(delta*decision>0).astype(float))
            correct+=c.sum();lost+=((1-c)*np.abs(delta)).sum();total+=len(c)
        return total,correct,lost
    for k in u.POS:
        a,b,c=pairs([k]);n+=a;credit+=b;regret+=c
    out.update(start_sit_accuracy=round(100*credit/n,3) if n else None,
               regret=round(regret/n,4) if n else None,pairs=int(n))
    n,c,r=pairs(['RB','WR','TE'])
    out.update(flex_accuracy=round(100*c/n,3) if n else None,flex_regret=round(r/n,4) if n else None,flex_pairs=int(n))
    out['weekly_mae']={str(int(w)):round(float(np.abs(e[period==w]).mean()),4) for w in np.unique(period)}
    return out

def evaluate(d,y,p,ids,base):
    pos=d.position.to_numpy()[ids];period=d.period.to_numpy()[ids]
    result={}
    for i,f in enumerate(u.FORMATS):
        result[f]=metrics(y[ids,i],p[:,i],period,pos,base[ids,i])
        result[f]['positions']={k:metrics(y[ids,i][pos==k],p[:,i][pos==k],period[pos==k],pos[pos==k],base[ids,i][pos==k]) for k in u.POS}
    result['balanced_mae']=round(float(np.mean([result[f]['positions'][k]['mae'] for f in u.FORMATS for k in u.POS])),4)
    return result


GROUPS={
    'snap':SNAP+['snap_available'],
    'red_zone':['rz_targets','rz_carries','rz_pass_attempts','inside10_targets','inside10_carries','inside5_carries','rz_target_share','rz_carry_share','pbp_available'],
    'per_snap':DERIVED+['snap_available'],
    'third_down':['third_down_targets','third_down_carries','pbp_available'],
    'air_yards':['air_yards_per_target','deep_targets','pbp_available'],
    'role_change':['snap_delta','target_delta','carry_delta','gap_days','team_changed','qb_changed','snap_available']
}
def feature_data(h):
    h=h.sort_values(['player_id','period']).reset_index(drop=True).copy()
    d,s,ctx=gru.features(h);g=h.groupby('player_id',sort=False)
    h['snap_delta']=h.offense_pct-g.offense_pct.shift(1)
    h['target_delta']=h.targets-g.targets.shift(1);h['carry_delta']=h.carries-g.carries.shift(1)
    h['gap_days']=g.kickoff.diff().dt.total_seconds().div(86400).clip(0,365)
    h['team_changed']=(h.team!=g.team.shift(1)).astype(float).where(g.team.shift(1).notna())
    # Most pass attempts identifies historical primary passer, not a forecast
    # of who will start the upcoming game. Only lagged team changes are used.
    qb=h[h.position.eq('QB')].sort_values(['attempts','player_id']).drop_duplicates(['team','period'],keep='last')
    qb=qb.sort_values('period').copy()
    prev=qb.groupby('team').player_id.shift(1)
    qb['qb_changed']=(qb.player_id!=prev).astype(float).where(prev.notna())
    lookup=qb.set_index(['team','period']).qb_changed
    h['qb_changed']=lookup.reindex(pd.MultiIndex.from_frame(h[['team','period']])).to_numpy()
    g=h.groupby('player_id',sort=False)
    cols=list(dict.fromkeys(k for group in GROUPS.values() for k in group))
    ext=np.stack([g[cols].shift(lag).reindex(d.index).to_numpy(dtype=np.float32) for lag in range(8,0,-1)],axis=1)
    extra={}
    for c in cols:
        for w in (3,8):
            extra[f'{c}_{w}']=g[c].transform(lambda v:v.shift(1).rolling(w,min_periods=1).mean()).reindex(d.index)
    return d,s,ctx,cols,ext,pd.DataFrame(extra,index=d.index)

def select_data(data,groups):
    d,s,x,cols,ext,ctx=data
    names=list(dict.fromkeys(c for g in groups for c in GROUPS[g]))
    if names:
        s=np.concatenate([s[:,:,:-1],ext[:,:,[cols.index(c) for c in names]],s[:,:,-1:]],axis=-1)
        x=pd.concat([x,ctx[[f'{c}_{w}' for c in names for w in (3,8)]]],axis=1)
    return s,x.to_numpy(dtype=np.float32)

class Candidate(nn.Module):
    def __init__(self,channels,context):
        super().__init__()
        self.encoder=nn.GRU(channels,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(32+context,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,s,x):
        return self.head(torch.cat([self.encoder(s)[1][-1],x],dim=1))

def tensors(s,x,y,ids):
    mask=s[:,:,-1:];v=s[:,:,:-1]
    observed=v[ids][mask[ids,:,0]>0]
    med=np.nan_to_num(np.nanmedian(observed,axis=0),nan=0.,posinf=0.,neginf=0.)
    observed=np.where(np.isfinite(observed),observed,med);ss=StandardScaler().fit(observed)
    v=np.where(np.isfinite(v),v,med)
    s=np.concatenate([ss.transform(v.reshape(-1,v.shape[-1])).reshape(v.shape)*mask,mask],axis=-1).astype(np.float32)
    med=np.nan_to_num(np.nanmedian(x[ids],axis=0),nan=0.,posinf=0.,neginf=0.)
    x=np.where(np.isfinite(x),x,med);x=StandardScaler().fit(x[ids]).transform(x).astype(np.float32)
    ys=StandardScaler().fit(y[ids])
    return torch.from_numpy(s),torch.from_numpy(x),torch.from_numpy(ys.transform(y).astype(np.float32)),ys

def pairs_for_train(ids,period,pos,base):
    # Compare plausible starters within each week and position, plus flex.
    # Pair membership is based only on lagged baseline, not actual outcomes.
    groups=[([k],24 if k in ('QB','TE') else 48) for k in u.POS]+[(['RB','WR','TE'],72)]
    pairs=[]
    for w in np.unique(period[ids]):
        week=ids[period[ids]==w]
        for group,limit in groups:
            z=week[np.isin(pos[week],group)]
            z=z[np.argsort(-base[z,2],kind='stable')[:limit]]
            a,b=np.triu_indices(len(z),1);a=z[a];b=z[b]
            keep=np.abs(base[a,2]-base[b,2])<=5
            if len(group)>1:keep&=pos[a]!=pos[b]
            pairs.append(np.column_stack([a[keep],b[keep]]))
    return np.concatenate(pairs,axis=0)

def rank_loss(pa,pb,ya,yb):
    delta=ya-yb;mask=delta.abs()>1e-6
    if not mask.any():return (pa-pb).sum()*0
    return nn.functional.softplus(-(pa-pb)*delta.sign())[mask].mean()

def train(s,x,y,pos,period,base,tr,stop,ev,weight,seed):
    torch.manual_seed(seed);rng=np.random.default_rng(seed);pair_rng=np.random.default_rng(seed+1000)
    st,xt,yt,ys=tensors(s,x,y,tr)
    net=Candidate(st.shape[-1],xt.shape[-1]);opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    sched=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=3,min_lr=.0001)
    pairs=pairs_for_train(tr,period,pos,base) if weight else None
    best=float('inf');best_epoch=0;state=None
    def predict(ids):
        net.eval()
        with torch.no_grad():return np.maximum(0,ys.inverse_transform(net(st[ids],xt[ids]).numpy()))
    for epoch in range(1,49):
        net.train()
        for batch in np.array_split(rng.permutation(tr),max(1,int(np.ceil(len(tr)/512)))):
            opt.zero_grad();pred=net(st[batch],xt[batch]);loss=(pred-yt[batch]).abs().mean()
            if weight and len(pairs):
                a,b=pairs[pair_rng.integers(len(pairs),size=len(batch))].T
                pred_pair=net(st[np.r_[a,b]],xt[np.r_[a,b]])
                pa,pb=pred_pair.chunk(2)
                loss=loss+weight*rank_loss(pa,pb,yt[a],yt[b])
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        pred=predict(stop)
        score=float(np.mean([np.abs(y[stop][pos[stop]==k]-pred[pos[stop]==k]).mean() for k in u.POS if (pos[stop]==k).any()]))
        if score<best-.0001:best=score;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
        sched.step(score)
        if epoch-best_epoch>=7:break
    net.load_state_dict(state)
    p=predict(ev)
    if not np.isfinite(p).all():raise ValueError('Nonfinite prediction')
    return p,dict(epoch=best_epoch,epochs_run=epoch,parameters=sum(z.numel() for z in net.parameters()),context_features=int(x.shape[1]),sequence_channels=int(s.shape[-1]),training_pairs=int(len(pairs)) if weight else 0)

def summary(e):
    return {'balanced_mae':e['balanced_mae'],'mean_mae':float(np.mean([e[f]['mae'] for f in u.FORMATS])),'regret':float(np.mean([e[f]['regret'] for f in u.FORMATS])),'flex_regret':float(np.mean([e[f]['flex_regret'] for f in u.FORMATS])),'accuracy':float(np.mean([e[f]['start_sit_accuracy'] for f in u.FORMATS])),'flex_accuracy':float(np.mean([e[f]['flex_accuracy'] for f in u.FORMATS])),'formats':{f:{k:e[f][k] for k in ['mae','rmse','bias','start_sit_accuracy','regret','flex_accuracy','flex_regret','samples','pairs','flex_pairs']} for f in u.FORMATS}}

def average(results):
    keys=['balanced_mae','mean_mae','regret','flex_regret','accuracy','flex_accuracy']
    return {k:round(float(np.mean([r[k] for r in results])),5) for k in keys}
def objective(r):
    return .5*(r['regret']+r['flex_regret'])

def research(h,coverage,notes):
    data=feature_data(h);d=data[0];y=u.targets(d).astype(np.float32);base=np.maximum(0,u.baseline(d));pos=d.position.to_numpy();period=d.period.to_numpy();weeks=np.unique(period)
    if len(weeks)<40:raise ValueError('Insufficient weeks')
    # Two expanding historical validation folds, separate stopping blocks.
    # Last eight weeks reserved for retrospective confirmation only.
    def split(end):
        start=end-8;st=start-4
        return (np.flatnonzero(period<weeks[st]),np.flatnonzero((period>=weeks[st])&(period<weeks[start])),np.flatnonzero((period>=weeks[start])&(period<weeks[end]) if end<len(weeks) else period>=weeks[start]))
    folds=[split(len(weeks)-16),split(len(weeks)-8)]
    test=split(len(weeks))
    configs=[];results=[]
    def run(name,groups,weight,seed=42):
        s,x=select_data(data,groups);scores=[];infos=[]
        for tr,stop,ev in folds:
            p,info=train(s,x,y,pos,period,base,tr,stop,ev,weight,seed);scores.append(summary(evaluate(d,y,p,ev,base)));infos.append(info)
        r=dict(name=name,groups=groups,weight=weight,seed=seed,validation=average(scores),folds=scores,training=infos)
        results.append(r);print('Research validation',json.dumps({k:r[k] for k in ['name','groups','weight','seed','validation','training']}),flush=True)
        return r
    control=run('Control',[],0.)
    for group in GROUPS:run(group,[group],0.)
    run('Snap + red zone',['snap','red_zone'],0.)
    run('All utilization',list(GROUPS),0.)
    # Select using decision regret with balanced MAE guard, not test outcomes.
    limit=control['validation']['balanced_mae']*1.01
    eligible=lambda r:r['validation']['balanced_mae']<=limit
    pick=lambda rows:min([r for r in rows if eligible(r)] or rows,key=lambda r:(objective(r['validation']),r['validation']['balanced_mae']))
    feature=pick(results)
    for weight in [.05,.1,.25,.5,1.]:
        run(f'Ranking {weight} / control',[],weight)
        if feature['groups']:run(f'Ranking {weight} / {feature["name"]}',feature['groups'],weight)
    winner=pick(results)
    # Repeat control, best feature-only and ranking finalist with another seed.
    finalists=[]
    for r in [control,feature,winner]:
        if r not in finalists:finalists.append(r)
    checks=[]
    for r in finalists:
        second=run(r['name'],r['groups'],r['weight'],seed=137)
        avg=average([r['validation'],second['validation']])
        checks.append(dict(name=r['name'],groups=r['groups'],weight=r['weight'],validation=avg))
    control2=checks[0];guard=control2['validation']['balanced_mae']*1.01
    selected=min([r for r in checks if r['validation']['balanced_mae']<=guard],key=lambda r:(objective(r['validation']),r['validation']['balanced_mae']))
    tr,stop,ev=test;tests={}
    for r in checks:
        s,x=select_data(data,r['groups']);scores=[];details=[]
        for seed in [42,137]:
            p,info=train(s,x,y,pos,period,base,tr,stop,ev,r['weight'],seed)
            scores.append(summary(evaluate(d,y,p,ev,base)));details.append(info)
        tests[r['name']]=dict(mean=average(scores),seeds=scores,training=details)
    report={'generated':u.timestamp(),'coverage':coverage,'warnings':notes,'validation_results':results,'two_seed_validation':checks,'selected':selected,'test_results':tests,'test_start':int(weeks[-8]),'through':int(weeks[-1]),'test_rows':len(ev),'caveat':'Retrospective, recent test weeks were examined previously. Selection uses validation only; no production promotion. Results average independent training runs, not an ensemble. Conditional on observed appearances; closing lines, no historical injury or external forecasts.'}
    print('Research result',json.dumps({k:report[k] for k in ['selected','two_seed_validation','test_results','test_start','through','test_rows']}),flush=True)
    return report

def smoke():
    a=torch.tensor([[2.,3.,4.]],requires_grad=True);b=torch.tensor([[0.,0.,0.]],requires_grad=True);y=torch.tensor([[4.,4.,4.]]);z=torch.tensor([[1.,1.,1.]])
    good=rank_loss(a,b,y,z);bad=rank_loss(b,a,y,z)
    assert good<bad
    good.backward();assert a.grad is not None and torch.isfinite(a.grad).all()
    rng=np.random.default_rng(1);s=rng.normal(size=(80,8,26)).astype(np.float32);s[:,:,-1]=1;x=rng.normal(size=(80,69)).astype(np.float32);y=rng.normal(size=(80,3)).astype(np.float32);pos=np.resize(np.array(u.POS),80);period=np.repeat(np.arange(10),8);base=np.ones_like(y)
    ids=np.arange(48);pairs=pairs_for_train(ids,period,pos,base)
    assert len(pairs) and np.all(period[pairs[:,0]]==period[pairs[:,1]]) and np.isin(pairs,ids).all()
    print('Research smoke passed',flush=True)

def main():
    a=argparse.ArgumentParser();a.add_argument('--smoke',action='store_true');args=a.parse_args()
    if args.smoke:smoke();return
    if not (u.STATE/'history.parquet').exists() or not (u.STATE/'games.parquet').exists():u.refresh_daily({})
    h=pd.read_parquet(u.STATE/'history.parquet');games=pd.read_parquet(u.STATE/'games.parquet')
    sy,w=u.weekly.target_week(games,u.NOW)
    if w is not None:h=h[h.period<sy*100+w]
    h,coverage,notes=enrich(h)
    if h.snap_available.mean()<.9 or h.pbp_available.mean()<.9:raise ValueError('Insufficient utilization coverage')
    report=research(h,coverage,notes);u.write_json(u.STATE/'ranking-feature-report.json',report)
    print('Research completed; main and production unchanged',flush=True)
if __name__=='__main__':main()
