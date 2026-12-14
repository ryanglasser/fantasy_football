"""Phase 2: shared-weight, position-aware models; offline benchmark only."""
import argparse, json, time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler
import update as u

torch.set_num_threads(2)
SEED=42
MAX_WINDOW=16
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

class Shared(nn.Module):
    def __init__(self,cfg,channels,context):
        super().__init__()
        self.kind=cfg['kind'];self.window=cfg['window']
        hidden=cfg['hidden'];layers=cfg['layers'];drop=cfg['dropout']
        if self.kind=='GRU':
            self.encoder=nn.GRU(channels,hidden,num_layers=layers,batch_first=True,dropout=drop if layers>1 else 0)
            width=hidden
        elif self.kind=='CNN':
            blocks=[];c=channels
            for _ in range(layers):
                blocks.extend([nn.Conv1d(c,hidden,3,padding=1),nn.ReLU()]);c=hidden
            self.encoder=nn.Sequential(*blocks);width=hidden*self.window
        else:
            self.encoder=None;width=0
        self.head=nn.Sequential(nn.Linear(width+context,64),nn.ReLU(),nn.Dropout(drop),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,3))
    def forward(self,s,x):
        if self.kind=='GRU':
            z=self.encoder(s)[1][-1];x=torch.cat([z,x],dim=1)
        elif self.kind=='CNN':
            z=self.encoder(s.transpose(1,2)).flatten(1);x=torch.cat([z,x],dim=1)
        return self.head(x)

def config(name,kind='GRU',window=8,hidden=24,layers=1,dropout=0.,lr=.002,loss='huber',balanced=False,expanded=True):
    return dict(name=name,kind=kind,window=window,hidden=hidden,layers=layers,dropout=dropout,lr=lr,loss=loss,balanced=balanced,expanded=expanded)

def prepare(s,x,y,train,cfg):
    if not cfg['expanded']:
        s=np.concatenate([s[:,:,:len(u.STATS)],s[:,:,-1:]],axis=-1)
        x=x[:,:len(u.FEATURES)]
    s=s[:,-cfg['window']:]
    mask=s[:,:,-1:];raw=s[:,:,:-1]
    ss=StandardScaler().fit(raw[train][mask[train,:,0]>0])
    s=np.concatenate([ss.transform(raw.reshape(-1,raw.shape[-1])).reshape(raw.shape)*mask,mask],axis=-1).astype(np.float32)
    med=np.nanmedian(x[train],axis=0);med=np.nan_to_num(med,nan=0.,posinf=0.,neginf=0.)
    x=np.where(np.isfinite(x),x,med)
    xs=StandardScaler().fit(x[train]);x=xs.transform(x).astype(np.float32)
    ys=StandardScaler().fit(y[train]);target=ys.transform(y).astype(np.float32)
    return s,x,target,ys,{'sequence_mean':ss.mean_.tolist(),'sequence_scale':ss.scale_.tolist(),'context_median':med.tolist(),'context_mean':xs.mean_.tolist(),'context_scale':xs.scale_.tolist(),'target_mean':ys.mean_.tolist(),'target_scale':ys.scale_.tolist()}

def train_predict(cfg,s,x,y,pos,train,eval_ids,epochs=12,seed=SEED,return_model=False):
    start=time.monotonic();torch.manual_seed(seed);rng=np.random.default_rng(seed)
    s,x,target,ys,scalers=prepare(s,x,y,train,cfg)
    st,xt,yt=map(torch.from_numpy,(s,x,target))
    model=Shared(cfg,s.shape[-1],x.shape[-1])
    opt=torch.optim.AdamW(model.parameters(),lr=cfg['lr'],weight_decay=.01)
    weight=np.ones(len(pos),dtype=np.float32)
    if cfg['balanced']:
        for p in u.POS:
            n=np.sum(pos[train]==p)
            if n:weight[pos==p]=len(train)/(len(u.POS)*n)
    wt=torch.from_numpy(weight)
    model.train()
    for _ in range(epochs):
        for ids in np.array_split(rng.permutation(train),max(1,int(np.ceil(len(train)/512)))):
            opt.zero_grad()
            pred=model(st[ids],xt[ids])
            if cfg['loss']=='mae':loss=(pred-yt[ids]).abs()
            elif cfg['loss']=='mse':loss=(pred-yt[ids]).square()
            else:loss=nn.functional.smooth_l1_loss(pred,yt[ids],reduction='none')
            (loss.mean(dim=1)*wt[ids]).mean().backward()
            nn.utils.clip_grad_norm_(model.parameters(),2.)
            opt.step()
    model.eval()
    with torch.no_grad():
        pred=np.maximum(0,ys.inverse_transform(model(st[eval_ids],xt[eval_ids]).numpy()))
    if not np.isfinite(pred).all():raise ValueError('Nonfinite model output')
    info={'parameters':sum(p.numel() for p in model.parameters()),'seconds':round(time.monotonic()-start,2),'sequence_channels':int(s.shape[-1]),'context_features':int(x.shape[-1]),'epochs':epochs}
    if return_model:return pred,info,model,scalers
    return pred,info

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

def benchmark(raw,epochs=12):
    d,s,ctx=features(raw);x=ctx.to_numpy(dtype=np.float32);y=u.targets(d).astype(np.float32)
    p=d.position.to_numpy();period=d.period.to_numpy();weeks=np.unique(period)
    if len(weeks)<40:raise ValueError('Need at least 40 observed weeks')
    val_start=weeks[-16];test_start=weeks[-8]
    train=np.flatnonzero(period<val_start);val=np.flatnonzero((period>=val_start)&(period<test_start));test=np.flatnonzero(period>=test_start)
    base=np.maximum(0,u.baseline(d))
    # Stage 1: compact reference and one-factor variations. Stage 2: tune
    # best validation configuration in learning rate and loss, never using test.
    configs=[config('Shared MLP',kind='MLP'),config('Shared CNN',kind='CNN',hidden=16,layers=2),
             config('GRU original inputs',expanded=False),config('GRU 8/24'),
             config('GRU 4/32',window=4,hidden=32),config('GRU 12/32',window=12,hidden=32),
             config('GRU 16/32',window=16,hidden=32),config('GRU 8/64',hidden=64),
             config('GRU 8/64x2',hidden=64,layers=2,dropout=.1),config('GRU 8/32 balanced',hidden=32,balanced=True),
             config('GRU 8/32 dropout',hidden=32,dropout=.2)]
    results=[];validation={}
    def try_cfg(c):
        pred,info=train_predict(c,s,x,y,p,train,val,epochs)
        ev=evaluate(d,y,pred,val,base);row={'config':c,'validation':ev,'architecture':info}
        results.append(row);validation[c['name']]=pred
        print('Phase2 validation',c['name'],ev['balanced_mae'],info,flush=True)
        return row
    for c in configs:try_cfg(c)
    best=min((r for r in results if r['config']['kind']=='GRU'),key=lambda r:r['validation']['balanced_mae'])['config']
    for name,change in [('low LR',{'lr':.0005}),('medium LR',{'lr':.001}),('MAE',{'loss':'mae'}),('MSE',{'loss':'mse'})]:
        try_cfg({**best,**change,'name':best['name']+' '+name})
    winner=min(results,key=lambda r:r['validation']['balanced_mae'])
    # Fit position-specific incumbent on identical train split, select
    # MLP or rolling baseline using validation only.
    iv=base[val].copy();it=base[test].copy()
    for k in u.POS:
        tr=train[p[train]==k];v=np.flatnonzero(p[val]==k);t=np.flatnonzero(p[test]==k)
        m=u.new_model().fit(d.iloc[tr][u.FEATURES],y[tr])
        a=np.maximum(0,m.predict(d.iloc[val[v]][u.FEATURES]));b=np.maximum(0,m.predict(d.iloc[test[t]][u.FEATURES]))
        for i in range(3):
            if np.abs(a[:,i]-y[val[v],i]).mean()<=np.abs(iv[v,i]-y[val[v],i]).mean():
                iv[v,i]=a[:,i];it[t,i]=b[:,i]
    incumbent=evaluate(d,y,it,test,base)
    # Freeze architecture selection before test. Reproduce exact training
    # split/seed for winner so comparison with incumbent is matched.
    finalists=[winner]
    for kind in ['MLP','CNN','GRU']:
        candidate=min((r for r in results if r['config']['kind']==kind),key=lambda r:r['validation']['balanced_mae'])
        if candidate not in finalists:finalists.append(candidate)
    test_results={}
    for row in finalists:
        cfg=row['config'];pred,info=train_predict(cfg,s,x,y,p,train,test,epochs)
        test_results[cfg['name']]=evaluate(d,y,pred,test,base)
    selected=test_results[winner['config']['name']]
    # A second earlier chronological backtest of the already selected
    # architecture; retrospective sensitivity, not a fresh untouched test.
    old_test_start=weeks[-24];old_train=np.flatnonzero(period<old_test_start)
    old_test=np.flatnonzero((period>=old_test_start)&(period<val_start))
    old_pred,_=train_predict(winner['config'],s,x,y,p,old_train,old_test,epochs)
    older=evaluate(d,y,old_pred,old_test,base)
    report={'generated':u.timestamp(),'status':'benchmark only; production unchanged','train_rows':len(train),'validation_rows':len(val),'test_rows':len(test),
            'validation_start':int(val_start),'test_start':int(test_start),'through':int(weeks[-1]),'earlier_test_start':int(old_test_start),
            'selection_metric':'position-balanced MAE across three formats','candidate_count':len(results),'candidates':results,
            'winner':winner['config'],'architecture':winner['architecture'],'selected_test':selected,'test_finalists':test_results,
            'incumbent_test':incumbent,'baseline_test':evaluate(d,y,base[test],test,base),'earlier_test':older,
            'balanced_gain':round(incumbent['balanced_mae']-selected['balanced_mae'],4),
            'context_names':list(ctx.columns),'sequence_names':u.STATS+EXTRA+['mask'],
            'caveat':'Latest eight weeks were inspected in Phase 1; retrospective, not a fresh prospective test. Conditional on recorded appearances; historical closing lines, no injuries/external forecasts. Production unchanged.'}
    print('Phase2 result',json.dumps({k:report[k] for k in ['winner','architecture','balanced_gain','selected_test','incumbent_test']}),flush=True)
    return report

def smoke():
    rng=np.random.default_rng(1)
    s=rng.normal(size=(80,16,26)).astype(np.float32);s[:,:,-1]=1
    x=rng.normal(size=(80,69)).astype(np.float32);y=rng.normal(size=(80,3)).astype(np.float32)
    pos=np.resize(np.array(u.POS),80)
    for kind in ['GRU','MLP','CNN']:
        p,_=train_predict(config(kind,kind=kind),s,x,y,pos,np.arange(60),np.arange(60,80),epochs=1)
        assert p.shape==(20,3) and np.isfinite(p).all()
    a=np.array([1.,3.,5.]);b=np.array([1.,4.,6.]);m=metrics(a,b,np.array([1,1,1]),np.array(['WR']*3),a)
    assert m['start_sit_accuracy']==100 and m['regret']==0 and m['pairs']==3
    print('Phase2 smoke passed',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');args=ap.parse_args()
    if args.smoke:smoke();return
    data=json.loads((u.SITE/'data.json').read_text());h=pd.read_parquet(u.STATE/'history.parquet')
    if data.get('week'):h=h[h.period<data['season']*100+data['week']]
    report=benchmark(h);u.write_json(u.STATE/'phase2.json',report)
    print('Phase2 completed; production unchanged',flush=True)
if __name__=='__main__':main()
