"""Weekly matchup context and timestamped external forecast evaluation."""
import json, math
from datetime import timedelta
import numpy as np
import pandas as pd

FORMATS={'standard':'pts_std','half':'pts_half_ppr','ppr':'pts_ppr'}
def finite(v,default):
    try:
        x=float(v); return x if math.isfinite(x) else default
    except (TypeError,ValueError):return default
def schedule_columns(g):
    columns=['game_id','season','week','home_team','away_team','home_score','away_score','kickoff','total_line','spread_line','home_rest','away_rest','roof']
    return g.reindex(columns=columns)
def target_week(g,now):
    g=g[g.kickoff.notna()].sort_values('kickoff')
    played=g[g.kickoff<=now]
    if not played.empty:
        last=played.iloc[-1]; group=g[(g.season==last.season)&(g.week==last.week)]
        # Retain the completed week through the end of Monday-night football.
        if now<group.kickoff.max()+timedelta(hours=18):
            return int(last.season),int(last.week)
    upcoming=g[g.kickoff>now]
    if not upcoming.empty:
        x=upcoming.iloc[0]; return int(x.season),int(x.week)
    if not played.empty and now<played.iloc[-1].kickoff+timedelta(days=7):
        x=played.iloc[-1]; return int(x.season),int(x.week)
    return None,None
def opponent_context(h):
    cols=['targets','rushing_yards','passing_yards']
    d=h.groupby(['opponent_team','position','period'],as_index=False)[cols].sum().sort_values('period')
    return {(t,p):(g.period.to_numpy(),g[cols].to_numpy()) for (t,p),g in d.groupby(['opponent_team','position'])}
def allowed(table,t,p,k):
    periods,values=table.get((t,p),(np.array([]),np.empty((0,3))))
    i=np.searchsorted(periods,k,side='left')
    return values[max(0,i-8):i].mean(axis=0) if i else [10.,30.,70.]
def environment(row,home):
    total=finite(getattr(row,'total_line',None),44.); spread=finite(getattr(row,'spread_line',None),0.)*(1 if home else -1)
    return dict(game_total=total,team_total=(total+spread)/2,team_spread=spread,rest=finite(getattr(row,'home_rest' if home else 'away_rest',None),7.),opp_rest=finite(getattr(row,'away_rest' if home else 'home_rest',None),7.),dome=int(str(getattr(row,'roof','')).lower() in ['dome','closed']))
def historical_context(h):
    table=opponent_context(h)
    h[['def_targets','def_rush','def_pass']]=[allowed(table,t,p,k) for t,p,k in zip(h.opponent_team,h.position,h.period)]
    env=pd.DataFrame([environment(r,r.home) for r in h.itertuples()],index=h.index)
    h[env.columns]=env
    h['usage_trend']=(h.targets_3+h.carries_3+h.attempts_3)-(h.targets_8+h.carries_8+h.attempts_8)
    h['ppr_volatility']=h.groupby('player_id').fantasy_points_ppr.transform(lambda x:x.shift(1).rolling(8,min_periods=1).std(ddof=0)).fillna(0)
    return h
def current_context(hist,table,opp,pos,period,game,home):
    t,r,p=allowed(table,opp,pos,period)
    usage=hist[['targets','carries','attempts']].sum(axis=1)
    return dict(def_targets=t,def_rush=r,def_pass=p,usage_trend=float(usage.tail(3).mean()-usage.tail(8).mean()),ppr_volatility=float(hist.fantasy_points_ppr.tail(8).std(ddof=0)),**environment(game,home))
def external_projections(session,season,week,roster,meta):
    try:
        url=f'https://api.sleeper.app/projections/nfl/{season}/{week}'
        response=session.get(url,params=[('season_type','regular'),*[( 'position[]',p) for p in ['QB','RB','WR','TE']]],timeout=(10,30)); response.raise_for_status()
        raw=response.json()
        if not isinstance(raw,list):raise ValueError('Expected list')
        sid={str(r.get('sleeper_id')):r for r in roster if r.get('sleeper_id')}
        gs={r['id']:r for r in roster}; out={}
        for x in raw:
            p=x.get('player') or {}; r=sid.get(str(x.get('player_id'))) or gs.get(str(p.get('gsis_id')))
            if not r:continue
            team={'JAC':'JAX','WSH':'WAS','LA':'LAR'}.get(str(x.get('team')),str(x.get('team')))
            if team!=r['team']:continue
            vals={f:finite((x.get('stats') or {}).get(key),None) for f,key in FORMATS.items()}
            if all(v is not None and -20<=v<=100 for v in vals.values()):out[r['id']]=vals
        if not out:raise ValueError('No matched weekly external projections')
        meta['external_warning']=None;meta['external_updated']=pd.Timestamp.now(tz='UTC').isoformat();meta['external_count']=len(out)
        print('Matched external projections:',len(out));return out
    except Exception as e:
        meta['external_warning']='Sleeper external projections unavailable; own model used.';meta['external_count']=0;print('External projections:',e);return {}
def load_archive(state):
    try:return json.loads((state/'forecast_archive.json').read_text())
    except (OSError,ValueError):return {}
def save_forecasts(state,archive,rows,season,week,now):
    period=season*100+week
    # Only the latest captured pre-kickoff forecast is retained for each player-week.
    for r in rows:
        if r.get('score_type')!='projected' or not r.get('kickoff') or pd.Timestamp(r['kickoff'])<=now:continue
        for f,s in r['scores'].items():
            if not math.isfinite(s.get('points',float('nan'))):continue
            archive[f'{period}:{r["id"]}:{f}']={'period':period,'id':r['id'],'position':r['position'],'team':r.get('team'),'format':f,'own':s.get('own'),'external':s.get('external'),'blend':s['points'],'captured':now.isoformat(),'kickoff':r['kickoff'],'score':s}
    archive={k:v for k,v in archive.items() if v['period']>=period-300}
    (state/'forecast_archive.json').write_text(json.dumps(archive,allow_nan=False,separators=(',',':')))
def frozen_scores(archive,period,player_id,kickoff):
    if not kickoff:return {}
    result={}
    for f in FORMATS:
        r=archive.get(f'{period}:{player_id}:{f}')
        if not r:continue
        try:
            if pd.Timestamp(r['captured'])>=pd.Timestamp(kickoff):continue
            s=dict(r.get('score') or {'points':r['blend'],'model':'Archived pregame','own':r.get('own'),'external':r.get('external')})
            s['captured']=r['captured'];result[f]=s
        except (KeyError,ValueError,TypeError):continue
    return result
def evaluate_archive(archive,h):
    actual={(int(r.period),str(r.player_id)):r for r in h.itertuples()}; groups={}
    for r in archive.values():
        if not str((r.get('score') or {}).get('model','')).startswith('GRU'):continue
        a=actual.get((r['period'],r['id']))
        if a is None or r.get('external') is None or r.get('own') is None:continue
        f=r['format'];y=float(a.fantasy_points if f=='standard' else a.fantasy_points_ppr if f=='ppr' else (a.fantasy_points+a.fantasy_points_ppr)/2)
        if not math.isfinite(y):continue
        groups.setdefault((r['position'],f),[]).append((r['period'],abs(r['own']-y),abs(r['external']-y),abs(r['blend']-y)))
    out={}
    for (p,f),rows in groups.items():
        a=np.array(rows);out.setdefault(p,{})[f]={'samples':len(rows),'weeks':len(set(a[:,0])),'own_mae':round(float(a[:,1].mean()),3),'external_mae':round(float(a[:,2].mean()),3),'blend_mae':round(float(a[:,3].mean()),3)}
    return out
def external_weight(accuracy,pos,fmt):
    a=accuracy.get(pos,{}).get(fmt,{})
    if a.get('samples',0)<50 or a.get('weeks',0)<3:return 0.0
    # Shrink toward equal weights; inverse-error blend, bounded to avoid overreaction.
    ratio=(a['own_mae']+.1)/(a['own_mae']+a['external_mae']+.2)
    shrink=min(1,a['samples']/200)
    # Additional source must beat the own model; never more than 10%.
    if a['external_mae']>=a['own_mae']:return 0.0
    return min(.10,max(0.,(ratio-.5)*shrink))

def evaluate_expert(archive,h):
    """Matched pregame comparisons on the new model only, not reconstructed."""
    actual={(int(r.period),str(r.player_id)):r for r in h.itertuples()};groups={}
    for r in archive.values():
        s=r.get('score') or {};a=actual.get((r['period'],r['id']))
        if a is None or s.get('expert_version')!=1:continue
        try:
            if pd.Timestamp(r['captured'])>=pd.Timestamp(a.kickoff):continue
            if r.get('team') and r['team']!=a.team:continue
            if s.get('rank_captured') and pd.Timestamp(s['rank_captured'])>=pd.Timestamp(a.kickoff):continue
            f=r['format'];y=float(a.fantasy_points if f=='standard' else a.fantasy_points_ppr if f=='ppr' else (a.fantasy_points+a.fantasy_points_ppr)/2)
            b=float(s['own']);e=float(s['expert_points']);p=float(s['points'])
            if not all(math.isfinite(v) for v in [y,b,e,p]):continue
            groups.setdefault((r['position'],f),[]).append((r['period'],abs(b-y),abs(e-y),abs(p-y),p-y,s.get('external_weight',0),abs(p-b),float(s.get('fantasypros_weight',0)>0)))
        except (KeyError,TypeError,ValueError):continue
    out={}
    for (p,f),rows in groups.items():
        a=np.asarray(rows,dtype=float)
        out.setdefault(p,{})[f]={'samples':len(rows),'weeks':len(set(a[:,0])),'core_mae':float(a[:,1].mean()),'expert_mae':float(a[:,2].mean()),'final_mae':float(a[:,3].mean()),'bias':float(a[:,4].mean()),'mean_weight':float(a[:,5].mean()),'mean_adjustment':float(a[:,6].mean()),'fp_games':int(a[:,7].sum())}
    return out
