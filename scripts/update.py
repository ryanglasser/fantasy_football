"""GitHub Actions pipeline. Only public football data is used."""
import argparse, io, json, os, warnings
from datetime import datetime, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import TransformedTargetRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT=Path(__file__).resolve().parents[1]; STATE=ROOT/'.state'; SITE=ROOT/'site'
STATE.mkdir(exist_ok=True); SITE.mkdir(exist_ok=True)
BASE='https://github.com/nflverse/nflverse-data/releases/download/'
POS=['QB','RB','WR','TE']; FORMATS=['standard','half','ppr']
STATS=['targets','carries','receptions','receiving_yards','rushing_yards','receiving_tds','rushing_tds','attempts','completions','passing_yards','passing_tds','interceptions','fantasy_points','fantasy_points_ppr']
FEATURES=[f'{s}_{w}' for w in (3,8) for s in STATS]+['games','def_allowed','home']+[f'pos_{p}' for p in POS]
SESSION=requests.Session(); SESSION.mount('https://',HTTPAdapter(max_retries=Retry(total=3,backoff_factor=1,status_forcelist=[429,500,502,503,504])))
NOW=datetime.now(timezone.utc)

def fetch(url):
    r=SESSION.get(url,timeout=(15,120)); r.raise_for_status(); return r

def write_json(path,obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,separators=(',',':')),encoding='utf-8')

def timestamp(): return datetime.now(timezone.utc).isoformat()
def norm_team(t): return {'JAC':'JAX','WSH':'WAS','LA':'LAR','OAK':'LV','SD':'LAC','STL':'LAR'}.get(str(t),str(t))

def read_stats(year):
    df=pd.read_parquet(io.BytesIO(fetch(f'{BASE}stats_player/stats_player_week_{year}.parquet').content))
    # nflverse renamed interceptions to passing_interceptions in the modern schema.
    if 'interceptions' not in df.columns and 'passing_interceptions' in df.columns:
        df=df.rename(columns={'passing_interceptions':'interceptions'})
    required={'player_id','position','season','week','season_type','team','opponent_team','game_id',*STATS}
    if missing:=required-set(df.columns): raise ValueError(f'Missing stat columns: {missing}')
    df=df[df.position.isin(POS)&df.season_type.eq('REG')].copy()
    df=df.dropna(subset=['player_id','game_id','team','opponent_team']); df[STATS]=df[STATS].fillna(0)
    df['team']=df.team.map(norm_team); df['opponent_team']=df.opponent_team.map(norm_team)
    df['period']=df.season*100+df.week
    if df.duplicated(['player_id','period']).any(): raise ValueError('Duplicate player-week rows; check upstream schema')
    return df[['player_id','position','team','opponent_team','game_id','season','week','period']+STATS]

def refresh_daily(meta):
    # NFL seasons extend into January; do not assume January belongs to a new season.
    season=NOW.year-int(NOW.month<8)
    frames=[]
    for year in range(season-5,season+1):
        path=STATE/f'stats-{year}.parquet'
        if year<season and path.exists(): frames.append(pd.read_parquet(path)); continue
        try: df=read_stats(year)
        except requests.HTTPError as e:
            if year==season and e.response.status_code==404 and NOW.month in (8,9): continue
            raise
        df.to_parquet(path,index=False); frames.append(df)
    if not frames: raise ValueError('No historical stats')
    games=pd.read_csv(io.BytesIO(fetch(BASE+'schedules/games.csv').content))
    games=games[games.game_type.eq('REG')].copy()
    games['kickoff']=pd.to_datetime(games.gameday+' '+games.gametime.fillna('13:00'),errors='coerce').dt.tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC')
    for col in ['home_team','away_team']: games[col]=games[col].map(norm_team)
    games=games[['game_id','season','week','home_team','away_team','home_score','away_score','kickoff']]
    games.to_parquet(STATE/'games.parquet',index=False)
    all_stats=pd.concat(frames,ignore_index=True).merge(games[['game_id','home_team','home_score','away_score','kickoff']],on='game_id',how='inner',validate='many_to_one')
    all_stats=all_stats[all_stats.home_score.notna()&all_stats.away_score.notna()&(all_stats.kickoff<NOW)].copy()
    all_stats['home']=(all_stats.team==all_stats.home_team).astype(int)
    all_stats.sort_values(['period','player_id']).to_parquet(STATE/'history.parquet',index=False)
    # Respect Sleeper's once-daily request even for manual retraining.
    if not (STATE/'roster.json').exists() or str(meta.get('roster_updated',''))[:10]!=NOW.date().isoformat():
        roster=fetch('https://api.sleeper.app/v1/players/nfl').json()
        records=[]
        for p in roster.values():
            if p.get('position') not in POS or not p.get('team') or not p.get('active'): continue
            if not p.get('gsis_id'): continue
            records.append({'id':str(p['gsis_id']),'espn':str(p.get('espn_id') or ''),'name':p.get('full_name') or ' '.join([p.get('first_name') or '',p.get('last_name') or '']).strip(),'team':norm_team(p['team']),'position':p['position']})
        if len(records)<100: raise ValueError('Unexpectedly small Sleeper roster')
        write_json(STATE/'roster.json',records); meta['roster_updated']=timestamp()
    meta['stats_updated']=timestamp()
    return all_stats

def defense_table(h):
    # Prior-week positional fantasy points allowed per team game, never target-week outcomes.
    d=h.groupby(['opponent_team','position','period'],as_index=False).fantasy_points_ppr.sum().sort_values('period')
    return {(t,p):(g.period.to_numpy(),g.fantasy_points_ppr.to_numpy()) for (t,p),g in d.groupby(['opponent_team','position'])}

def defense_value(table,t,p,period):
    periods,values=table.get((t,p),(np.array([]),np.array([])))
    idx=np.searchsorted(periods,period,side='left'); v=values[max(0,idx-8):idx]
    return float(v.mean()) if len(v) else {'QB':18,'RB':24,'WR':34,'TE':12}[p]

def historical_features(h):
    h=h.sort_values(['player_id','period']).copy(); g=h.groupby('player_id',sort=False)
    h['games']=g.cumcount(); table=defense_table(h)
    for w in (3,8):
        rolling=g[STATS].transform(lambda x:x.shift(1).rolling(w,min_periods=1).mean())
        rolling.columns=[f'{s}_{w}' for s in STATS]; h[rolling.columns]=rolling
    h['def_allowed']=[defense_value(table,t,p,k) for t,p,k in zip(h.opponent_team,h.position,h.period)]
    for p in POS: h[f'pos_{p}']=(h.position==p).astype(int)
    return h[h.games>=1].dropna(subset=FEATURES)

def targets(d):
    s=d.fantasy_points.to_numpy(); p=d.fantasy_points_ppr.to_numpy(); return np.column_stack([s,(s+p)/2,p])

def baseline(d):
    s=d.fantasy_points_3.to_numpy(); p=d.fantasy_points_ppr_3.to_numpy(); return np.column_stack([s,(s+p)/2,p])

def new_model():
    return TransformedTargetRegressor(regressor=make_pipeline(StandardScaler(),MLPRegressor(hidden_layer_sizes=(64,32),activation='relu',alpha=.02,max_iter=120,early_stopping=True,random_state=42)),transformer=StandardScaler())

def fit(h,meta):
    d=historical_features(h); periods=sorted(d.period.unique()); cutoff=periods[-min(8,max(1,len(periods)//4))]
    train=d[d.period<cutoff]; test=d[d.period>=cutoff]
    if len(train)<100 or len(test)<30: raise ValueError('Not enough historical data for honest validation')
    metrics={}; models={}
    for pos in POS:
        tr=train[train.position==pos]; te=test[test.position==pos]; full=d[d.position==pos]
        if len(tr)<30 or len(te)<10: raise ValueError(f'Insufficient {pos} history')
        model=new_model().fit(tr[FEATURES],targets(tr)); pred=model.predict(te[FEATURES]); base=baseline(te); actual=targets(te)
        metrics[pos]={}
        for i,f in enumerate(FORMATS):
            m=mean_absolute_error(actual[:,i],pred[:,i]); b=mean_absolute_error(actual[:,i],base[:,i]); chosen='neural' if m<=b else 'baseline'; residual=actual[:,i]-(pred[:,i] if chosen=='neural' else base[:,i]);
            metrics[pos][f]={'neural_mae':round(float(m),2),'baseline_mae':round(float(b),2),'neural_rmse':round(float(np.sqrt(mean_squared_error(actual[:,i],pred[:,i]))),2),'selected':chosen,'samples':len(te),'residual_q10':float(np.quantile(residual,.1)),'residual_q90':float(np.quantile(residual,.9))}
        models[pos]=new_model().fit(full[FEATURES],targets(full))
    joblib.dump(models,STATE/'models.joblib'); write_json(STATE/'metrics.json',{'cutoff':int(cutoff),'through':int(periods[-1]),'training_rows':len(d),'metrics':metrics}); meta['trained']=meta['evaluated']=timestamp()

def refresh_injuries(meta):
    try:
        payload=fetch('https://site.api.espn.com/apis/site/v2/sports/football/nfl/injuries?limit=1000').json()
        groups=payload['injuries']; assert isinstance(groups,list) and groups
        result={}
        for group in groups:
            for item in group['injuries']:
                a=item.get('athlete',{}); id=str(a.get('id') or '')
                if id: result[id]={'status':str(item.get('status') or 'Unknown'),'date':item.get('date') or ''}
        write_json(STATE/'injuries.json',result); meta['injuries_updated']=timestamp(); meta['injury_warning']=None
    except Exception as e:
        print('Injury feed failed:',e); meta['injury_warning']='Injury feed unavailable; prior reports may be stale.'
    return json.loads((STATE/'injuries.json').read_text()) if (STATE/'injuries.json').exists() else {}

def injury_factor(status):
    s=status.lower().strip()
    if s in ['out','injured reserve','ir','suspended','physically unable to perform','pup','non-football injury','reserve/injured']: return 0
    if s=='doubtful': return .25
    if s=='questionable': return .85
    return 1

def projections(h,games,roster,injuries,meta):
    models=joblib.load(STATE/'models.joblib'); evaluation=json.loads((STATE/'metrics.json').read_text()); table=defense_table(h)
    upcoming=games[games.kickoff>NOW].sort_values('kickoff')
    if upcoming.empty: return [],None,None
    first=upcoming.iloc[0]; season=int(first.season); week=int(first.week); period=season*100+week
    current=games[(games.season==season)&(games.week==week)]
    # Exclude target-week results from all projection inputs, even on Sunday.
    past=h[h.period<period]; table=defense_table(past); histories={k:g.sort_values('period') for k,g in past.groupby('player_id')}
    team_games={t:(row,opp,home) for row in current.itertuples() for t,opp,home in [(row.home_team,row.away_team,1),(row.away_team,row.home_team,0)]}
    rows=[]; pending={p:[] for p in POS}
    for r in roster:
        p=r['position']; t=r['team']; id=r['id']; game=team_games.get(t); hist=histories.get(id)
        injury=injuries.get(r['espn']); status=injury['status'] if injury else ('Not listed' if r['espn'] and meta.get('injuries_updated') and not meta.get('injury_warning') else 'Unknown')
        record={'id':id,'name':r['name'],'team':t,'position':p,'opponent':game[1] if game else None,'kickoff':game[0].kickoff.isoformat() if game and pd.notna(game[0].kickoff) else None,'injury':status,'injury_date':injury['date'] if injury else None,'status':'Ready','scores':{},'stats':{},'history':[]}
        rows.append(record)
        if hist is not None and len(hist):
            record['stats']={s:round(float(hist.tail(3)[s].mean()),2) for s in STATS}; record['season_stats']={s:round(float(hist[hist.season==season][s].mean()),2) for s in STATS} if (hist.season==season).any() else {}
            record['history']=[{'season':int(x.season),'week':int(x.week),'standard':float(x.fantasy_points),'half':float((x.fantasy_points+x.fantasy_points_ppr)/2),'ppr':float(x.fantasy_points_ppr)} for x in hist.tail(8).itertuples()]
        if not game: record['status']='Bye / no scheduled game'; continue
        if pd.isna(game[0].kickoff) or game[0].kickoff<=NOW: record['status']='Game started / locked'; continue
        if hist is None or hist.empty: record['status']='Insufficient history'; continue
        feat={f'{s}_{w}':float(hist.tail(w)[s].mean()) for w in (3,8) for s in STATS}
        feat.update(games=len(hist),def_allowed=defense_value(table,game[1],p,period),home=game[2]); feat.update({f'pos_{q}':int(p==q) for q in POS})
        record['def_allowed']=round(feat['def_allowed'],1); pending[p].append((record,feat))
    for p,entries in pending.items():
        if not entries: continue
        X=pd.DataFrame([x[1] for x in entries],columns=FEATURES); nn=models[p].predict(X); bl=baseline(X)
        for j,(rec,_) in enumerate(entries):
            factor=injury_factor(rec['injury']) if not meta.get('injury_warning') else (0 if injury_factor(rec['injury'])==0 else 1)
            for i,f in enumerate(FORMATS):
                m=evaluation['metrics'][p][f]; raw=float(nn[j,i] if m['selected']=='neural' else bl[j,i]); raw=max(0,raw); v=raw*factor
                rec['scores'][f]={'points':round(v,2),'base':round(raw,2),'low':round(max(0,raw+m['residual_q10'])*factor,2),'high':round(max(raw,raw+m['residual_q90'])*factor,2),'model':m['selected'],'neural':round(max(0,float(nn[j,i]))*factor,2)}
            if factor==0: rec['status']='Reported unavailable'
    return sorted(rows,key=lambda r:r['name'].lower()),season,week

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['daily','refresh'],default='daily'); args=ap.parse_args()
    path=STATE/'meta.json'; meta=json.loads(path.read_text()) if path.exists() else {}
    required=['history.parquet','games.parquet','roster.json','models.joblib','metrics.json']
    if args.mode=='daily' or not all((STATE/x).exists() for x in required) or str(meta.get('trained',''))[:10]!=NOW.date().isoformat() and NOW.hour>=12:
        h=refresh_daily(meta); fit(h,meta)
    else: h=pd.read_parquet(STATE/'history.parquet')
    injuries=refresh_injuries(meta); games=pd.read_parquet(STATE/'games.parquet'); roster=json.loads((STATE/'roster.json').read_text())
    rows,season,week=projections(h,games,roster,injuries,meta); meta['predictions_updated']=timestamp(); write_json(path,meta)
    write_json(SITE/'data.json',{'season':season,'week':week,'players':rows,'meta':meta,'evaluation':json.loads((STATE/'metrics.json').read_text()),'repository':os.environ.get('GITHUB_REPOSITORY','')})
    print(f'Published {len(rows)} players, season {season}, week {week}')
if __name__=='__main__': main()
