"""Production bounded expert layer. Free DynastyProcess FantasyPros data.
Rank-derived points are calibrated estimates, not official point projections.
Sleeper is separately monitored; combined influence is capped.
"""
import io, json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.isotonic import IsotonicRegression
import update as u
ROOT='https://raw.githubusercontent.com/dynastyprocess/data/master/files/'
CAP=.20
CAP_POINTS=2.
def crosswalk():
    cross=pd.read_csv(io.BytesIO(u.fetch(ROOT+'db_playerids.csv').content),dtype=str,usecols=['fantasypros_id','gsis_id']).dropna().drop_duplicates()
    return cross[~cross.fantasypros_id.duplicated(False)&~cross.gsis_id.duplicated(False)]
def fantasypros(d):
    cross=crosswalk()
    a=pd.read_parquet(io.BytesIO(u.fetch(ROOT+'db_fpecr.parquet').content))
    # Require an explicitly weekly ranking. Never use preseason/dynasty/ROS.
    w=pd.Series(False,index=a.index)
    for c in ('page_type','ecr_type','fp_page'):
        if c in a:
            v=a[c].astype(str).str.lower()
            w|=v.str.contains(r'(^w[pof]$|week|weekly)',regex=True)
    a=a[w].copy()
    if 'page_type' in a:
        page=a.page_type.astype(str).str.lower()
        # Position-specific only, exclude flex/overall and dynasty.
        a=a[~page.str.contains('flex|overall|dynasty|ros|rest.of.season')]
    if 'id' not in a and 'fantasypros_id' in a:a=a.rename(columns={'fantasypros_id':'id'})
    for c in ('id','pos','team','ecr','scrape_date'):
        if c not in a:raise ValueError('Missing FantasyPros column '+c)
    a=a[a.pos.isin(u.POS)]
    # Avoid mixing overall/superflex ranks with position-specific ranks.
    a=a[a.page_type.astype(str).str.lower().eq('weekly-'+a.pos.str.lower())]
    a['id']=a.id.astype(str).str.replace(r'\.0$','',regex=True)
    a=a.merge(cross,left_on='id',right_on='fantasypros_id',how='inner',validate='many_to_one')
    a['team']=a.team.map(u.norm_team)
    a['rank']=pd.to_numeric(a.ecr,errors='coerce')
    a=a[a['rank'].between(1,200)]
    a['sd']=pd.to_numeric(a['sd'],errors='coerce') if 'sd' in a else np.nan
    a['source_date']=pd.to_datetime(a.scrape_date,utc=True,errors='coerce').dt.normalize()
    # Archived date has no intraday timestamp. Use Friday snapshots only,
    # conservatively deem them available Saturday noon UTC. Match the
    # subsequent Saturday/Sunday/Monday game and exact player/team/position.
    a=a[a.source_date.dt.dayofweek.eq(4)].copy()
    a['available']=a.source_date+pd.Timedelta(hours=36)
    k=d[['player_id','team','position','period','kickoff']].copy()
    k['row']=np.arange(len(k));k['player_id']=k.player_id.astype(str)
    k['kickoff']=pd.to_datetime(k.kickoff,utc=True)
    # Derive that game's preceding Friday (Sunday/Monday/Saturday only).
    dow=k.kickoff.dt.dayofweek
    k['source_date']=k.kickoff.dt.normalize()-pd.to_timedelta((dow-4)%7,unit='D')
    k=k[dow.isin([0,5,6])]
    a=a.rename(columns={'gsis_id':'player_id','pos':'position'})
    keys=['player_id','team','position','source_date']
    # Ambiguous alternative scoring-page ranks: average consensus ranks,
    # not point estimates, only within same explicitly weekly snapshot.
    a=a.groupby(keys,as_index=False).agg(rank=('rank','mean'),sd=('sd','mean'),available=('available','max'))
    m=k.merge(a,on=keys,how='inner',validate='many_to_one')
    m=m[m.available<m.kickoff]
    r=np.full(len(d),np.nan,dtype=np.float32);sd=r.copy()
    r[m.row]=m['rank'];sd[m.row]=m.sd
    print('FantasyPros matched pregame ranks',len(m),'weeks',m.period.nunique(),flush=True)
    return r,sd


def rank_maps(rank,pos,y,ids):
    maps={}
    for k in u.POS:
        tr=ids[(pos[ids]==k)&np.isfinite(rank[ids])]
        if len(tr)<100:continue
        maps[k]=[]
        for j in range(3):
            m=IsotonicRegression(increasing=False,out_of_bounds='clip').fit(rank[tr],y[tr,j])
            maps[k].append([m.X_thresholds_.tolist(),m.y_thresholds_.tolist()])
    return maps

def rank_points(r,pos,maps):
    points=np.full((len(r),3),np.nan,dtype=np.float32)
    for k,curves in maps.items():
        ix=np.flatnonzero((pos==k)&np.isfinite(r))
        for j,(xx,yy) in enumerate(curves):points[ix,j]=np.interp(r[ix],xx,yy)
    return points

class ExpertGate(nn.Module):
    """Learned bounded residual head of the shared GRU; same architecture
    as research, with dormant Sleeper slot masked until qualified."""
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(21,16),nn.ReLU(),nn.Linear(16,6))
        nn.init.zeros_(self.gate[-1].weight);nn.init.constant_(self.gate[-1].bias,-2.)
    def forward(self,base,fp,aux,mean,scale):
        ext=torch.stack([fp,torch.full_like(fp,float('nan'))],dim=1)
        available=torch.isfinite(ext);safe=torch.where(available,ext,base[:,None,:])
        features=torch.cat([(base-mean)/scale,((safe-base[:,None,:])/scale).flatten(1),available.float().flatten(1),aux],dim=1)
        raw=self.gate(features).reshape(-1,2,3)
        w=torch.softmax(torch.cat([torch.zeros_like(raw[:,:1]),raw.masked_fill(~available,-1e9)],dim=1),dim=1)[:,1:]*CAP
        delta=(w*(safe-base[:,None,:])).sum(dim=1).clamp(-CAP_POINTS,CAP_POINTS)
        return torch.clamp(base+delta,min=0),w[:,0,:]

def aux_data(r,sd,pos):
    return np.column_stack([np.nan_to_num(np.log1p(r),nan=0.)/5,np.nan_to_num(sd,nan=0.)/30,*[(pos==k).astype(float) for k in u.POS]]).astype(np.float32)

def fit(d,s,x,y,state,meta):
    import gru
    path=state/'expert.pt'
    # Fail closed on missing source or insufficient valid records. Do not
    # silently use stale parameters with a new core model.
    path.unlink(missing_ok=True)
    meta['expert_training']={'enabled':False,'reason':'Insufficient eligible historical ranks'}
    pos=d.position.to_numpy();period=d.period.to_numpy();weeks=np.unique(period)
    if len(weeks)<40:return
    try:
        r,sd=fantasypros(d)
        stop_start=weeks[-28];gate_start=weeks[-24];val_start=weeks[-16];test_start=weeks[-8]
        tr=np.flatnonzero(period<stop_start);stop=np.flatnonzero((period>=stop_start)&(period<gate_start));cal=np.flatnonzero((period>=gate_start)&(period<val_start));val=np.flatnonzero((period>=val_start)&(period<test_start));te=np.flatnonzero(period>=test_start)
        maps=rank_maps(r,pos,y,tr);fp=rank_points(r,pos,maps)
        def coverage(ids):
            m=np.isfinite(fp[ids]).all(axis=1)
            return {'rows':int(m.sum()),'total':len(ids),'weeks':len(np.unique(period[ids][m]))}
        cover={k:coverage(ids) for k,ids in [('train',tr),('gate',cal),('validation',val),('holdout',te)]}
        meta['expert_training']['coverage']=cover
        if any(cover[k]['rows']<100 or cover[k]['weeks']<3 for k in ['gate','validation','holdout']):return
        _,_,lr=gru.train(s,x,y,pos,tr,stop)
        core,sc,_=gru.train(s,x,y,pos,np.r_[tr,stop],replay=lr)
        base=gru.predict(core,sc,s,x)
        bt=torch.from_numpy(base.astype(np.float32));ft=torch.from_numpy(fp);at=torch.from_numpy(aux_data(r,sd,pos));yt=torch.from_numpy(y)
        mean=torch.from_numpy(sc['target_mean']);scale=torch.from_numpy(sc['target_scale'])
        torch.manual_seed(42);rng=np.random.default_rng(42);gate=ExpertGate()
        opt=torch.optim.AdamW(gate.parameters(),lr=.003,weight_decay=.02)
        for epoch in range(20):
            gate.train()
            for batch in np.array_split(rng.permutation(cal),max(1,int(np.ceil(len(cal)/256)))):
                opt.zero_grad();p,w=gate(bt[batch],ft[batch],at[batch],mean,scale)
                loss=((p-yt[batch]).abs()/scale).mean()+.02*w.mean();loss.backward();opt.step()
        gate.eval()
        def evaluate(ids):
            with torch.no_grad():p,w=gate(bt[ids],ft[ids],at[ids],mean,scale)
            pred=p.numpy();b=base[ids];actual=y[ids]
            return {'core_mae':round(float(np.abs(b-actual).mean()),5),'enhanced_mae':round(float(np.abs(pred-actual).mean()),5),
                    'core_balanced_mae':float(np.mean([np.abs(b[pos[ids]==k]-actual[pos[ids]==k]).mean() for k in u.POS])),
                    'enhanced_balanced_mae':float(np.mean([np.abs(pred[pos[ids]==k]-actual[pos[ids]==k]).mean() for k in u.POS])),
                    'mean_weight':float(w.mean()),'max_weight':float(w.max()),'mean_adjustment':float(np.abs(pred-b).mean())}
        v=evaluate(val);t=evaluate(te)
        # Selection on validation only. Holdout is reported, not selected on.
        enabled=v['enhanced_balanced_mae']<v['core_balanced_mae']
        meta['expert_training']={'enabled':enabled,'reason':None if enabled else 'Expert gate did not improve validation; core-only fallback','coverage':cover,'validation':v,'holdout':t,'holdout_start':int(test_start),'through':int(weeks[-1]),'trained':u.timestamp()}
        if enabled:
            torch.save({'gate':gate.state_dict(),'maps':maps,'mean':mean,'scale':scale},path)
        print('Production expert training:',json.dumps(meta['expert_training']),flush=True)
    except Exception as e:
        meta['expert_training']={'enabled':False,'reason':'Expert training unavailable; core-only fallback: '+str(e)}
        print('Expert training warning:',e,flush=True)

def load(state):
    path=state/'expert.pt'
    if not path.exists():return None
    obj=torch.load(path,map_location='cpu',weights_only=True)
    gate=ExpertGate();gate.load_state_dict(obj['gate']);gate.eval()
    return gate,obj['maps'],obj['mean'],obj['scale']

def live_ranks(games,roster,season,week,meta):
    """Match current rank by player ID, position, team and scheduled kickoff.
    Capture before kickoff; never reuse ranks for a different week."""
    try:
        cross=crosswalk()
        a=pd.read_csv(io.BytesIO(u.fetch(ROOT+'fp_latest_weekly.csv').content),dtype={'fantasypros_id':str})
        fetched=pd.Timestamp.now(tz='UTC')
        a=a[a.pos.isin(u.POS)&a.page_pos.eq(a.pos)].copy()
        a=a[a.page.astype(str).str.lower().str.match(r'^(qb|rb|wr|te)([-_/].*)?$')]
        a=a.merge(cross,on='fantasypros_id',how='inner',validate='many_to_one')
        a['team']=a.team.map(u.norm_team)
        a['rank']=pd.to_numeric(a.ecr,errors='coerce')
        a['sd']=pd.to_numeric(a.sd,errors='coerce')
        a['source_date']=pd.to_datetime(a.scrape_date,utc=True,errors='coerce')
        a['kickoff']=pd.to_datetime(pd.to_numeric(a.player_game_kickoff_ts,errors='coerce'),unit='s',utc=True,errors='coerce')
        a=a[a['rank'].between(1,200)&a.source_date.notna()&(a.source_date<=fetched)&(a.source_date>=fetched-pd.Timedelta(days=4))&(a.kickoff>fetched)]
        match={r['id']:r for r in roster}
        current=games[(games.season==season)&(games.week==week)]
        kick={t:g.kickoff for g in current.itertuples() for t in [g.home_team,g.away_team]}
        found={}
        for row in a.itertuples():
            p=match.get(row.gsis_id);k=kick.get(row.team)
            if not p or p['position']!=row.pos or p['team']!=row.team or pd.isna(k) or k<=fetched:continue
            if abs((k-row.kickoff).total_seconds())>1800:continue
            found.setdefault(row.gsis_id,[]).append((float(row.rank),float(row.sd) if pd.notna(row.sd) else 0.))
        out={id:{'rank':float(np.mean([v[0] for v in vals])),'sd':float(np.mean([v[1] for v in vals])),'captured':fetched.isoformat()} for id,vals in found.items()}
        meta['fantasypros_count']=len(out);meta['fantasypros_updated']=fetched.isoformat();meta['fantasypros_warning']=None if out else 'No matching upcoming FantasyPros rankings; core fallback.'
        print('Matched upcoming FantasyPros rankings:',len(out),flush=True)
        return out
    except Exception as e:
        meta['fantasypros_count']=0;meta['fantasypros_warning']='FantasyPros feed unavailable; core fallback.'
        print('FantasyPros live warning:',e,flush=True);return {}

def apply(model,raw,position,rank):
    if model is None or rank is None:return raw,np.zeros(3),[None]*3
    gate,maps,mean,scale=model
    r=np.array([rank['rank']],dtype=np.float32);sd=np.array([rank['sd']],dtype=np.float32);pos=np.array([position])
    fp=rank_points(r,pos,maps);base=torch.from_numpy(np.asarray(raw,dtype=np.float32).reshape(1,3))
    with torch.no_grad():p,w=gate(base,torch.from_numpy(fp),torch.from_numpy(aux_data(r,sd,pos)),mean,scale)
    return p.numpy()[0],w.numpy()[0],[float(v) if np.isfinite(v) else None for v in fp[0]]

def bounded_blend(core,enhanced,fp_weight,sleeper,requested):
    """One combined budget: (1-s)*f+s <= .20, total shift <= 2."""
    fp_weight=max(0.,min(CAP,float(fp_weight)))
    s=max(0.,min(.10,float(requested),(CAP-fp_weight)/(1-fp_weight))) if sleeper is not None else 0.
    v=(1-s)*enhanced+s*sleeper if s else enhanced
    v=max(0.,min(core+CAP_POINTS,max(core-CAP_POINTS,v)))
    total=(1-s)*fp_weight+s
    assert total<=CAP+1e-7 and abs(v-core)<=CAP_POINTS+1e-7
    return v,s,total
