"""Conservative external-input GRU research; never deploys.
FantasyPros consensus from DynastyProcess open-data archive (GPL-3.0);
Sleeper points only from our timestamped pregame archive.
"""
import argparse, io, json
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.isotonic import IsotonicRegression
import update as u
import gru
import weekly

ROOT='https://raw.githubusercontent.com/dynastyprocess/data/master/files/'
CAP_POINTS=2.
MIN_WEEK_ROWS=30
def fantasypros(d):
    cross=pd.read_csv(io.BytesIO(u.fetch(ROOT+'db_playerids.csv').content),dtype=str,usecols=['fantasypros_id','gsis_id']).dropna().drop_duplicates()
    cross=cross[~cross.fantasypros_id.duplicated(False)&~cross.gsis_id.duplicated(False)]
    a=pd.read_parquet(io.BytesIO(u.fetch(ROOT+'db_fpecr.parquet').content))
    print('FantasyPros archive schema',list(a.columns),flush=True)
    if 'page_type' in a:
        print('FantasyPros page types',a.page_type.value_counts().head(40).to_dict(),flush=True)
    if 'ecr_type' in a:print('FantasyPros ranking types',a.ecr_type.value_counts().head(30).to_dict(),flush=True)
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

def sleeper(d,archive):
    """No retrospectively downloaded past-week projections accepted."""
    out=np.full((len(d),3),np.nan,dtype=np.float32)
    for i,row in enumerate(d.itertuples()):
        for j,f in enumerate(u.FORMATS):
            a=archive.get(f'{int(row.period)}:{row.player_id}:{f}')
            if not a or a.get('external') is None:continue
            try:
                if a.get('team') and a['team']!=row.team:continue
                captured=pd.Timestamp(a['captured']);kickoff=pd.Timestamp(row.kickoff)
                if captured>=kickoff or captured>=pd.Timestamp(a['kickoff']):continue
                v=float(a['external'])
                if np.isfinite(v) and -20<=v<=100:out[i,j]=v
            except (ValueError,TypeError,KeyError):continue
    return out

def rank_points(rank,pos,y,ids):
    # Train-only monotonically decreasing rank -> expected fantasy points.
    # No external fantasy point values are invented or called official.
    points=np.full_like(y,np.nan)
    for k in u.POS:
        tr=ids[(pos[ids]==k)&np.isfinite(rank[ids])]
        ev=np.flatnonzero((pos==k)&np.isfinite(rank))
        if len(tr)<100:continue
        for j in range(3):
            m=IsotonicRegression(increasing=False,out_of_bounds='clip').fit(rank[tr],y[tr,j])
            points[ev,j]=m.predict(rank[ev])
    return points

class ExternalGRU(nn.Module):
    """One network, frozen internal GRU + learned bounded external gate."""
    def __init__(self,core,cap):
        super().__init__()
        self.core=core;self.cap=cap
        for p in self.core.parameters():p.requires_grad_(False)
        # Inputs: standardized internal forecast, expert points and source
        # availability, log rank, disagreement, position. Shared gate.
        self.gate=nn.Sequential(nn.Linear(3+6+6+2+4,16),nn.ReLU(),nn.Linear(16,6))
        nn.init.zeros_(self.gate[-1].weight);nn.init.constant_(self.gate[-1].bias,-2.)
    def forward(self,s,x,ext,aux,mean,scale):
        base=torch.clamp(self.core(s,x)*scale+mean,min=0)
        available=torch.isfinite(ext)
        safe=torch.where(available,ext,base[:,None,:])
        features=torch.cat([(base-mean)/scale,((safe-base[:,None,:])/scale).flatten(1),available.float().flatten(1),aux],dim=1)
        raw=self.gate(features).reshape(-1,2,3)
        # A null/internal category guarantees combined source weight <= cap.
        w=torch.softmax(torch.cat([torch.zeros_like(raw[:,:1]),raw.masked_fill(~available,-1e9)],dim=1),dim=1)[:,1:]*self.cap
        delta=(w*(safe-base[:,None,:])).sum(dim=1).clamp(-CAP_POINTS,CAP_POINTS)
        return torch.clamp(base+delta,min=0),w,base

def evaluate(y,p,period,pos,base):
    out={}
    for j,f in enumerate(u.FORMATS):
        e=p[:,j]-y[:,j];n=0;correct=lost=0.;fn=0;fc=fl=0.
        for w in np.unique(period):
            for group,lim in [([k],24 if k in ('QB','TE') else 48) for k in u.POS]+[(['RB','WR','TE'],72)]:
                ids=np.flatnonzero((period==w)&np.isin(pos,group))
                ids=ids[np.argsort(-base[ids,j],kind='stable')[:lim]]
                a,b=np.triu_indices(len(ids),1);a=ids[a];b=ids[b]
                valid=(np.abs(base[a,j]-base[b,j])<=5)&(np.abs(y[a,j]-y[b,j])>1e-8)
                if len(group)>1:valid&=pos[a]!=pos[b]
                a,b=a[valid],b[valid];dy=y[a,j]-y[b,j];dp=p[a,j]-p[b,j]
                c=np.where(np.abs(dp)<1e-8,.5,(dy*dp>0).astype(float));reg=(1-c)*np.abs(dy)
                if len(group)==1:n+=len(c);correct+=c.sum();lost+=reg.sum()
                else:fn+=len(c);fc+=c.sum();fl+=reg.sum()
        out[f]={'mae':round(float(np.abs(e).mean()),4),'rmse':round(float(np.sqrt(np.mean(e*e))),4),'bias':round(float(e.mean()),4),'accuracy':round(float(100*correct/n),4) if n else None,'regret':round(float(lost/n),4) if n else None,'flex_accuracy':round(float(100*fc/fn),4) if fn else None,'flex_regret':round(float(fl/fn),4) if fn else None,'samples':len(e),'pairs':n,'flex_pairs':fn,'position_mae':{k:round(float(np.abs(e[pos==k]).mean()),4) for k in u.POS if (pos==k).any()}}
    out['balanced_mae']=round(float(np.mean([v for f in u.FORMATS for v in out[f]['position_mae'].values()])),4)
    return out

def benchmark(h,archive):
    d,s,ctx=gru.features(h);x=ctx.to_numpy(dtype=np.float32);y=u.targets(d).astype(np.float32)
    pos=d.position.to_numpy();period=d.period.to_numpy();weeks=np.unique(period);base=np.maximum(0,u.baseline(d))
    if len(weeks)<40:raise ValueError('Insufficient history')
    warnings=[]
    try:r,sd=fantasypros(d)
    except Exception as e:
        warnings.append('FantasyPros archive unavailable: '+str(e));r=np.full(len(d),np.nan,dtype=np.float32);sd=r.copy()
    sl=sleeper(d,archive)
    # Base fit, stopping, gate fit, selection, test are strictly chronological.
    stop_start=weeks[-28];gate_start=weeks[-24];val_start=weeks[-16];test_start=weeks[-8]
    tr=np.flatnonzero(period<stop_start);stop=np.flatnonzero((period>=stop_start)&(period<gate_start));cal=np.flatnonzero((period>=gate_start)&(period<val_start));val=np.flatnonzero((period>=val_start)&(period<test_start));te=np.flatnonzero(period>=test_start)
    fp=rank_points(r,pos,y,tr)
    def coverage(v,ids):
        mask=np.isfinite(v[ids]).any(axis=1);return {'rows':int(mask.sum()),'total':len(ids),'weeks':int(len(np.unique(period[ids][mask])))}
    cover={name:{k:coverage(v,ix) for k,ix in [('train',tr),('gate',cal),('validation',val),('test',te)]} for name,v in [('FantasyPros_rank',fp),('Sleeper_points',sl)]}
    print('External coverage',json.dumps(cover),flush=True)
    enabled={}
    for name,v in [('FantasyPros_rank',fp),('Sleeper_points',sl)]:
        c=cover[name]
        enabled[name]=all(c[k]['rows']>=100 and c[k]['weeks']>=3 for k in ['gate','validation','test'])
        if not enabled[name]:warnings.append(name+' excluded from learned gate: insufficient matched pregame history.')
    report={'generated':u.timestamp(),'coverage':cover,'enabled':enabled,'warnings':warnings,'test_start':int(test_start),'through':int(weeks[-1]),'test_rows':len(te),'cap_points':CAP_POINTS,'status':'insufficient verified external history; production unchanged'}
    if not any(enabled.values()):
        print('External result',json.dumps(report),flush=True);return report
    ext=np.stack([fp,sl],axis=1).astype(np.float32)
    for i,name in enumerate(enabled):
        if not enabled[name]:ext[:,i,:]=np.nan
    aux=np.column_stack([np.nan_to_num(np.log1p(r),nan=0.)/5,np.nan_to_num(sd,nan=0.)/30,*[(pos==k).astype(float) for k in u.POS]]).astype(np.float32)
    if not enabled['FantasyPros_rank']:aux[:,:2]=0
    # The exact same core is used for control and every external challenger.
    # Train baseline on earlier history, refit up to gate start after choosing
    # epoch schedule. Gate only sees later genuinely out-of-sample forecasts.
    _,_,lr=gru.train(s,x,y,pos,tr,stop)
    net,sc,_=gru.train(s,x,y,pos,np.r_[tr,stop],replay=lr)
    st,xt=gru.normalize(s,x,sc);et=torch.from_numpy(ext);at=torch.from_numpy(aux);yt=torch.from_numpy(y)
    mean=torch.from_numpy(sc['target_mean']);scale=torch.from_numpy(sc['target_scale'])
    def score(p,ids):return evaluate(y[ids],p,period[ids],pos[ids],base[ids])
    def prediction(model,ids):
        model.eval()
        with torch.no_grad():p,w,b=model(st[ids],xt[ids],et[ids],at[ids],mean,scale)
        assert torch.all(w.sum(1)<=model.cap+1e-6)
        assert torch.max(torch.abs(p-b))<=CAP_POINTS+1e-5
        assert torch.allclose(p[~torch.isfinite(et[ids]).any((1,2))],b[~torch.isfinite(et[ids]).any((1,2))])
        return p.numpy(),w.numpy(),b.numpy()
    control=gru.predict(net,sc,s[val],x[val]);control_test=gru.predict(net,sc,s[te],x[te])
    rows=[];models={}
    for cap in [.05,.10,.15,.20]:
        torch.manual_seed(42);rng=np.random.default_rng(42);model=ExternalGRU(net,cap)
        opt=torch.optim.AdamW(model.gate.parameters(),lr=.003,weight_decay=.02)
        for epoch in range(20):
            model.train();model.core.eval()
            for batch in np.array_split(rng.permutation(cal),max(1,int(np.ceil(len(cal)/256)))):
                opt.zero_grad();p,w,b=model(st[batch],xt[batch],et[batch],at[batch],mean,scale)
                loss=((p-yt[batch]).abs()/scale).mean()+.02*w.mean()
                loss.backward();opt.step()
        pred,w,_=prediction(model,val);m=score(pred,val)
        rows.append({'cap':cap,'validation':m,'mean_external_weight':float(w.sum(1).mean())})
        models[cap]=model
        print('External validation',cap,json.dumps(m),flush=True)
    ctrl=score(control,val);best=min(rows,key=lambda a:a['validation']['balanced_mae'])
    chosen=best['cap'] if best['validation']['balanced_mae']<ctrl['balanced_mae'] else 0.
    pred,w,b=prediction(models[best['cap']],te)
    matched=np.isfinite(ext[te]).any((1,2))
    final=score(pred,te);ct=score(control_test,te)
    report.update(status='benchmark only; production unchanged',selected_cap=chosen,best_nonzero_cap=best['cap'],validation=rows,control_validation=ctrl,control_test=ct,challenger_test=final,matched_test_rows=int(matched.sum()),mean_external_weight=float(w.sum(1).mean()),max_external_weight=float(w.sum(1).max()),mean_abs_adjustment=float(np.abs(pred-b).mean()),max_abs_adjustment=float(np.abs(pred-b).max()),core_epochs=len(lr),caveat='Retrospective, reused recent holdout. FantasyPros inputs are dated expert rankings converted to points using training-only isotonic regression, not official point projections. Sleeper uses recorded pregame points only. Conditional on recorded appearances, historical market lines. Core frozen; no outside feed means exact baseline. Selected cap zero means retain current GRU.')
    if matched.any():
        report['matched_control']=score(control_test[matched],te[matched]);report['matched_challenger']=score(pred[matched],te[matched])
    print('External result',json.dumps({k:v for k,v in report.items() if k!='validation'}),flush=True)
    return report

def smoke():
    torch.manual_seed(1);model=ExternalGRU(gru.SharedGRU(),.2)
    s=torch.zeros(4,8,26);x=torch.zeros(4,69);ext=torch.full((4,2,3),float('nan'));ext[0]=100;ext[1]=-20;aux=torch.zeros(4,6)
    p,w,b=model(s,x,ext,aux,torch.zeros(3),torch.ones(3))
    assert torch.all(w.sum(1)<=.200001) and torch.max(torch.abs(p-b))<=2.000001
    assert torch.allclose(p[2:],b[2:]) and torch.all(w[2:]==0)
    p.sum().backward();assert all(z.grad is None for z in model.core.parameters())
    print('External GRU smoke passed',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    if a.smoke:smoke();return
    if not (u.STATE/'history.parquet').exists() or not (u.STATE/'games.parquet').exists():u.refresh_daily({})
    h=pd.read_parquet(u.STATE/'history.parquet');games=pd.read_parquet(u.STATE/'games.parquet');sy,w=weekly.target_week(games,u.NOW)
    if w is not None:h=h[h.period<sy*100+w]
    report=benchmark(h,weekly.load_archive(u.STATE))
    u.write_json(u.STATE/'external-gru-report.json',report)
if __name__=='__main__':main()
