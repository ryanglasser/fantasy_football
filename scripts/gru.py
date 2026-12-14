"""Production single shared GRU, Phase 3 validation-winning configuration."""
import copy
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import update as u
torch.set_num_threads(2)
SEED=42
MAX_WINDOW=8
TRAIN_EPOCHS=100
EARLY_STOP_PATIENCE=7
MIN_IMPROVEMENT=.0001
EXTRA=['target_share','carry_share','pass_share','opportunity_share','yards_per_target','yards_per_carry','days_since_game','team_points','team_targets','team_carries','team_attempts']
# The team-context columns below are shifted by team, not player.
TEAM=['team_points','team_targets','team_carries','team_attempts']
def divide(a,b):
    return np.divide(a,b,out=np.zeros(len(a),dtype=float),where=np.asarray(b)>0)

def features(raw):
    h=raw.sort_values(['player_id','period']).reset_index(drop=True).copy()
    d=u.historical_features(h)
    # Past game opportunity share based on recorded QB/RB/WR/TE stats.
    sums=h.groupby(['team','period'])[['targets','carries','attempts']].transform('sum')
    h['target_share']=divide(h.targets,sums.targets)
    h['carry_share']=divide(h.carries,sums.carries)
    h['pass_share']=divide(h.attempts,sums.attempts)
    h['opportunity_share']=divide(h.targets+h.carries,sums.targets+sums.carries)
    h['yards_per_target']=divide(h.receiving_yards,h.targets)
    h['yards_per_carry']=divide(h.rushing_yards,h.carries)
    h['days_since_game']=h.groupby('player_id').kickoff.diff().dt.total_seconds().div(86400).clip(0,365).fillna(7)
    h['team_points']=np.where(h.home==1,h.home_score,h.away_score)
    h['team_targets']=sums.targets;h['team_carries']=sums.carries;h['team_attempts']=sums.attempts
    # Historical per-game stats are never directly included for target week.
    g=h.groupby('player_id',sort=False)
    cols=u.STATS+EXTRA
    steps=[]
    for lag in range(MAX_WINDOW,0,-1):
        prior=g[cols].shift(lag).reindex(d.index)
        mask=prior.notna().any(axis=1).to_numpy(dtype=np.float32)
        steps.append(np.column_stack([prior.fillna(0).to_numpy(dtype=np.float32),mask]))
    seq=np.stack(steps,axis=1)
    ctx=d[u.FEATURES].copy()
    ctx['days_since_last_game']=h['days_since_game'].reindex(d.index)
    for w in (3,8):
        for c in EXTRA[:6]:
            ctx[f'{c}_{w}']=g[c].transform(lambda x:x.shift(1).rolling(w,min_periods=1).mean()).reindex(d.index)
    # Team offensive context from prior team games, even if player changed team.
    team=h[['team','period']+TEAM].drop_duplicates(['team','period']).sort_values('period')
    for c in TEAM:
        for w in (3,8):
            t=team.groupby('team')[c].transform(lambda x:x.shift(1).rolling(w,min_periods=1).mean())
            lookup=pd.Series(t.to_numpy(),index=pd.MultiIndex.from_frame(team[['team','period']]))
            ctx[f'offense_{c}_{w}']=lookup.reindex(pd.MultiIndex.from_frame(d[['team','period']])).to_numpy()
    # Positional defensive allowance trend: previous 3 vs previous 8 observed games.
    tab=u.defense_table(h)
    def recent(t,p,k,w):
        periods,vals=tab.get((t,p),(np.array([]),np.array([])))
        i=np.searchsorted(periods,k,side='left')
        return float(vals[max(0,i-w):i].mean()) if i else np.nan
    ctx['def_allowed_3']=[recent(t,p,k,3) for t,p,k in zip(d.opponent_team,d.position,d.period)]
    ctx['def_allowed_trend']=ctx['def_allowed_3']-ctx['def_allowed']
    # NaN means unavailable; missing values filled from training medians only.
    return d,seq,ctx


class SharedGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder=nn.GRU(26,32,batch_first=True)
        self.head=nn.Sequential(nn.Linear(101,64),nn.ReLU(),nn.Dropout(.2),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,s,x):
        return self.head(torch.cat([self.encoder(s)[1][-1],x],dim=1))

def normalize(s,x,sc):
    mask=s[:,:,-1:];raw=s[:,:,:-1]
    raw=np.where(np.isfinite(raw),raw,sc['sequence_mean'])
    s=np.concatenate([(raw-sc['sequence_mean'])/sc['sequence_scale']*mask,mask],axis=-1)
    x=(np.where(np.isfinite(x),x,sc['context_median'])-sc['context_mean'])/sc['context_scale']
    return torch.from_numpy(s.astype(np.float32)),torch.from_numpy(x.astype(np.float32))

def fit_scalers(s,x,y,ids):
    raw=s[ids,:,:-1][s[ids,:,-1]>0]
    ss=StandardScaler().fit(raw)
    med=np.nan_to_num(np.nanmedian(x[ids],axis=0),nan=0.)
    xs=StandardScaler().fit(np.where(np.isfinite(x[ids]),x[ids],med));ys=StandardScaler().fit(y[ids])
    return {k:np.asarray(v,dtype=np.float32) for k,v in dict(sequence_mean=ss.mean_,sequence_scale=ss.scale_,context_median=med,context_mean=xs.mean_,context_scale=xs.scale_,target_mean=ys.mean_,target_scale=ys.scale_).items()}

def train(s,x,y,pos,ids,stop=None,replay=None):
    torch.manual_seed(SEED);rng=np.random.default_rng(SEED)
    sc=fit_scalers(s,x,y,ids);st,xt=normalize(s,x,sc)
    yt=torch.from_numpy(((y-sc['target_mean'])/sc['target_scale']).astype(np.float32))
    net=SharedGRU();opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,factor=.5,patience=3,min_lr=.0001)
    best=float('inf');best_epoch=0;state=None;lrs=[]
    if replay is not None and not 1<=len(replay)<=TRAIN_EPOCHS:raise ValueError('Invalid selected learning-rate schedule')
    if stop is None and replay is None:raise ValueError('Training requires validation or a selected schedule')
    for epoch in range(1,(TRAIN_EPOCHS if replay is None else len(replay))+1):
        if replay is not None:
            for g in opt.param_groups:g['lr']=replay[epoch-1]
        lrs.append(float(opt.param_groups[0]['lr']));net.train()
        for batch in np.array_split(rng.permutation(ids),max(1,int(np.ceil(len(ids)/512)))):
            opt.zero_grad();loss=(net(st[batch],xt[batch])-yt[batch]).abs().mean()
            loss.backward();nn.utils.clip_grad_norm_(net.parameters(),2.);opt.step()
        if stop is not None:
            net.eval()
            with torch.no_grad():pred=np.maximum(0,net(st[stop],xt[stop]).numpy()*sc['target_scale']+sc['target_mean'])
            score=float(np.mean([np.abs(y[stop][pos[stop]==k]-pred[pos[stop]==k]).mean() for k in u.POS if (pos[stop]==k).any()]))
            if not np.isfinite(score):raise ValueError('Nonfinite GRU validation loss')
            if score<best-MIN_IMPROVEMENT:
                best=score;best_epoch=epoch;state=copy.deepcopy(net.state_dict())
            scheduler.step(score)
            if epoch-best_epoch>=EARLY_STOP_PATIENCE:break
    # Chronological validation selects the epoch and adaptive LR schedule.
    # Never deploy the last (possibly overfit) validation checkpoint.
    if stop is not None:
        if state is None:raise ValueError('GRU validation failed')
        net.load_state_dict(state);lrs=lrs[:best_epoch]
        print(f'GRU early stopping: ran {epoch}/{TRAIN_EPOCHS} epochs, selected {best_epoch}, best validation MAE {best:.5f}, final attempted MAE {score:.5f}',flush=True)
    else:print(f'GRU refit: {len(lrs)} selected epochs completed',flush=True)
    net.eval();return net,sc,lrs

def predict(net,sc,s,x):
    st,xt=normalize(s,x,sc);net.eval()
    with torch.no_grad():out=net(st,xt).numpy()*sc['target_scale']+sc['target_mean']
    if not np.isfinite(out).all():raise ValueError('Nonfinite GRU projection')
    return np.maximum(0,out)

def load(path):
    obj=torch.load(path,map_location='cpu',weights_only=True)
    net=SharedGRU();net.load_state_dict(obj['weights']);net.eval()
    return net,{k:v.numpy() for k,v in obj['scalers'].items()}

def fit(h,state,meta):
    d,s,ctx=features(h);x=ctx.to_numpy(dtype=np.float32);y=u.targets(d).astype(np.float32)
    pos=d.position.to_numpy();period=d.period.to_numpy();weeks=np.unique(period)
    if len(weeks)<13:raise ValueError('Insufficient GRU training history')
    cutoff=weeks[-8];stop_start=weeks[-12]
    tr=np.flatnonzero(period<stop_start);stop=np.flatnonzero((period>=stop_start)&(period<cutoff));te=np.flatnonzero(period>=cutoff)
    _,_,lr=train(s,x,y,pos,tr,stop)
    net,sc,_=train(s,x,y,pos,np.flatnonzero(period<cutoff),replay=lr)
    pred=predict(net,sc,s[te],x[te]);actual=y[te];base=u.baseline(d.iloc[te]);metrics={}
    for k in u.POS:
        m=pos[te]==k
        if not m.any():raise ValueError('Missing position in holdout')
        metrics[k]={}
        for i,f in enumerate(u.FORMATS):
            e=actual[m,i]-pred[m,i]
            metrics[k][f]={'neural_mae':round(float(np.abs(e).mean()),2),'baseline_mae':round(float(np.abs(actual[m,i]-base[m,i]).mean()),2),'neural_rmse':round(float(np.sqrt((e*e).mean())),2),'bias':round(float(-e.mean()),2),'selected':'GRU','samples':int(m.sum()),'residual_q10':float(np.quantile(e,.1)),'residual_q90':float(np.quantile(e,.9))}
    final_stop=weeks[-4]
    _,_,lr=train(s,x,y,pos,np.flatnonzero(period<final_stop),np.flatnonzero(period>=final_stop))
    net,sc,_=train(s,x,y,pos,np.arange(len(d)),replay=lr)
    torch.save({'weights':net.state_dict(),'scalers':{k:torch.from_numpy(v) for k,v in sc.items()}},state/'gru.pt')
    meta['architecture']={'kind':'GRU','networks':1,'sequence_games':8,'sequence_channels':int(s.shape[-1]),'context_features':int(x.shape[-1]),'recurrent_units':32,'recurrent_layers':1,'dense':[64,32],'outputs':3,'dropout':.2,'optimizer':'AdamW','loss':'MAE','parameters':sum(p.numel() for p in net.parameters()),'epochs':len(lr),'schedule':'ReduceLROnPlateau'}
    meta['trained']=meta['evaluated']=u.timestamp()
    u.write_json(state/'metrics.json',{'cutoff':int(cutoff),'through':int(weeks[-1]),'training_rows':len(d),'metrics':metrics})
    import expert
    expert.fit(d,s,x,y,state,meta)
    meta['architecture'].update(max_epochs=TRAIN_EPOCHS,early_stopping=True,early_stop_patience=EARLY_STOP_PATIENCE,expert_epochs=20 if meta['expert_training']['enabled'] else 0,expert_hidden=16,expert_inputs=21,expert_outputs=6,expert_parameters=454,expert_enabled=bool(meta['expert_training']['enabled']),external_cap=.20,external_points_cap=2.)
    meta['architecture']['parameters']+=454 if meta['architecture']['expert_enabled'] else 0
    print('Production GRU architecture:',meta['architecture'],flush=True)

def forecast(net,sc,past,requests,period):
    # Same feature builder as training; target-game stats are placeholders,
    # never used as inputs. All actual history precedes the target week.
    if not requests:return {}
    rows=[]
    for player,team,pos,game,opp,home in requests:
        row={k:getattr(game,k,None) for k in ['kickoff','total_line','spread_line','home_rest','away_rest','roof','game_id']}
        row.update({k:0. for k in u.STATS})
        row.update(home_score=np.nan,away_score=np.nan,player_id=player,team=team,position=pos,opponent_team=opp,home=home,period=period,season=period//100,week=period%100)
        rows.append(row)
    d,s,x=features(pd.concat([past,pd.DataFrame(rows)],ignore_index=True))
    mask=d.period.to_numpy()==period
    p=predict(net,sc,s[mask],x.to_numpy(dtype=np.float32)[mask])
    result=dict(zip(d.loc[mask,'player_id'].astype(str),p))
    if len(result)!=len(requests):raise ValueError('GRU feature parity: missing requested player')
    return result
