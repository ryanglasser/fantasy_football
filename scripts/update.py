"""GitHub Actions pipeline. Only public football data is used."""
import argparse, io, json, os, warnings
from datetime import datetime, timezone, timedelta
import weekly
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
FEATURES=[f'{s}_{w}' for w in (3,8) for s in STATS]+['games','def_allowed','home','def_targets','def_rush','def_pass','team_total','game_total','team_spread','rest','opp_rest','dome','usage_trend','ppr_volatility']+[f'pos_{p}' for p in POS]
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
    df['display_name']=df['player_display_name'] if 'player_display_name' in df else (df['player_name'] if 'player_name' in df else '')
    return df[['player_id','position','team','opponent_team','game_id','season','week','period','display_name']+STATS]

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
    games=weekly.schedule_columns(games)
    games.to_parquet(STATE/'games.parquet',index=False)
    all_stats=pd.concat(frames,ignore_index=True).merge(games.drop(columns=['season','week','away_team'],errors='ignore'),on='game_id',how='inner',validate='many_to_one')
    all_stats=all_stats[all_stats.home_score.notna()&all_stats.away_score.notna()&(all_stats.kickoff<NOW)].copy()
    all_stats['home']=(all_stats.team==all_stats.home_team).astype(int)
    all_stats.sort_values(['period','player_id']).to_parquet(STATE/'history.parquet',index=False)
    # A roster is the union of independent sources, not the intersection of IDs.
    if not (STATE/'roster.json').exists() or meta.get('roster_schema')!=3 or str(meta.get('roster_updated',''))[:10]!=NOW.date().isoformat():
        sources={}; notes=[]
        for tag,url in [('nflverse',f'{BASE}rosters/roster_{season}.parquet'),('weekly',f'{BASE}weekly_rosters/roster_weekly_{season}.parquet')]:
            try:
                df=pd.read_parquet(io.BytesIO(fetch(url).content))
                if tag=='weekly' and 'week' in df:
                    if 'game_type' in df and df.game_type.eq('REG').any(): df=df[df.game_type.eq('REG')]
                    df=df[df.week==df.week.max()]
                if not {'position','team','full_name','gsis_id'}.issubset(df.columns): raise ValueError('Unexpected roster columns')
                sources[tag]=df.to_dict('records')
            except Exception as e: notes.append(f'{tag}: {e}')
        try: sources['sleeper']=list(fetch('https://api.sleeper.app/v1/players/nfl').json().values())
        except Exception as e: notes.append(f'Sleeper: {e}')
        current=all_stats[all_stats.season==season].sort_values('period')
        records=merge_rosters(current,sources)
        if len(records)<100: raise ValueError(f'Unexpectedly small combined roster: {len(records)}')
        write_json(STATE/'roster.json',records)
        meta['roster_updated']=timestamp(); meta['roster_schema']=3; meta['roster_counts']={p:sum(r['position']==p for r in records) for p in POS}; meta['roster_warning']='; '.join(notes) if notes else None
        print('Roster sources:',{k:len(v) for k,v in sources.items()},'combined:',meta['roster_counts'])
        print('Roster audit: Rome Odunze:',[(r['name'],r['source'],r['team']) for r in records if 'odunze' in r['name'].lower()])
    meta['stats_updated']=timestamp()
    return all_stats

def clean(v):
    if v is None or pd.isna(v): return ''
    s=str(v).strip()
    return s[:-2] if s.endswith('.0') and s[:-2].isdigit() else s

def name_key(name,pos):
    import re, unicodedata
    n=unicodedata.normalize('NFKD',name).encode('ascii','ignore').decode().lower()
    n=re.sub(r'[^a-z0-9]','',n)
    return (n,pos)

def merge_rosters(current,sources):
    records={}; by_espn={}; by_name={}
    def index(r):
        if r['espn']: by_espn.setdefault(r['espn'],set()).add(r['id'])
        by_name.setdefault(name_key(r['name'],r['position']),set()).add(r['id'])
    def add(p,source):
        pos=clean(p.get('position'))
        if pos=='FB': pos='RB'
        if pos not in POS: return
        name=clean(p.get('full_name')) or clean(p.get('display_name')) or ' '.join(filter(None,[clean(p.get('first_name')),clean(p.get('last_name'))]))
        if not name:return
        gsis=clean(p.get('gsis_id')) or clean(p.get('player_id') if source=='stats' else None)
        espn=clean(p.get('espn_id')); team=norm_team(clean(p.get('team'))) if clean(p.get('team')) else ''
        status=clean(p.get('status')); sid=clean(p.get('player_id')) if source=='sleeper' else ''
        if source=='sleeper' and not team and not p.get('active') and not gsis in records and not by_espn.get(espn):return
        key=gsis
        if not key:
            candidates=by_espn.get(espn,set()) if espn else set()
            if len(candidates)!=1:candidates=by_name.get(name_key(name,pos),set())
            if len(candidates)==1:key=next(iter(candidates))
        if not key:
            key=('espn:'+espn if espn else 'sleeper:'+sid if sid else 'roster:'+name_key(name,pos)[0]+':'+pos)
        # Only verified IDs are used to join stats. Missing IDs remain searchable.
        old=records.get(key)
        inactive=status.upper() in {'CUT','RET','INA','UFA','FA','TRD','WA','WAV','RELEASED','RETIRED','FREE AGENT'}
        if source=='stats':
            # Historical team is an inference, never a confirmed current roster.
            r={'id':key,'name':name,'position':pos,'team':team,'espn':espn,'source':source,'team_verified':False,'roster_status':'','last_period':int(p.get('period',0))}
        else:
            if old and not team:team=old['team']
            r={'id':key,'name':name,'position':pos,'team':team,'espn':espn or (old['espn'] if old else ''),'source':source,'team_verified':bool(team) and not inactive,'roster_status':status,'last_period':old.get('last_period',0) if old else 0}
            if old and old['team_verified'] and source=='sleeper' and not clean(p.get('team')):
                r={**old,'espn':espn or old['espn']}
            if inactive:r['team']='';r['team_verified']=False
        r['sleeper_id']=sid or (old.get('sleeper_id','') if old else '') or clean(p.get('sleeper_id'))
        records[key]=r;index(r)
    if 'display_name' in current:
        for p in current.drop_duplicates('player_id',keep='last').to_dict('records'):add(p,'stats')
    for source in ['nflverse','weekly','sleeper']:
        for p in sources.get(source,[]):add(p,source)
    # Preserve players with unconfirmed teams, injured players and rookies.
    return sorted(records.values(),key=lambda p:p['name'].lower())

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
    h=weekly.historical_context(h)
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
    # Report architecture directly from the fitted models, rather than
    # hard-coding a feature count in the website.
    architectures={}
    for pos,model in models.items():
        net=model.regressor_.steps[-1][1]
        architectures[pos]={'inputs':int(net.n_features_in_),'hidden':[int(n) for n in net.hidden_layer_sizes],
            'outputs':int(net.n_outputs_),'layers':int(net.n_layers_),'activation':net.activation,'optimizer':net.solver,
            'parameters':int(sum(a.size for a in net.coefs_)+sum(a.size for a in net.intercepts_))}
    meta['architecture']=architectures
    print('Model architecture:',architectures)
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

def projections(h,games,roster,injuries,meta,target=None,view='current',archive=None):
    models=joblib.load(STATE/'models.joblib'); evaluation=json.loads((STATE/'metrics.json').read_text()); table=defense_table(h)
    season,week=target or weekly.target_week(games,NOW)
    if week is None:
        return [{'id':r['id'],'name':r['name'],'position':r['position'],'team':r['team'],'injury':'Unknown','status':'No upcoming regular-season game','scores':{},'stats':{},'history':[]} for r in roster],None,None
    period=season*100+week
    current=games[(games.season==season)&(games.week==week)]
    # Exclude target-week results from all projection inputs, even on Sunday.
    past=h[h.period<period]; table=defense_table(past); histories={k:g.sort_values('period') for k,g in past.groupby('player_id')}
    team_games={t:(row,opp,home) for row in current.itertuples() for t,opp,home in [(row.home_team,row.away_team,1),(row.away_team,row.home_team,0)]}
    rows=[]; pending={p:[] for p in POS}; reconstruct={p:[] for p in POS}
    defense=weekly.opponent_context(past)
    actuals={str(x.player_id):x for x in h[h.period==period].itertuples()}
    external=weekly.external_projections(SESSION,season,week,roster,meta) if view=='current' else {}
    archive=weekly.load_archive(STATE) if archive is None else archive
    accuracy=weekly.evaluate_archive(archive,h) if view=='current' else {}
    if view=='current': meta['external_accuracy']=accuracy
    def add_matchup(record,game,p):
        if not game:return
        row,opp,home=game
        record['home']=bool(home)
        periods,values=table.get((opp,p),(np.array([]),np.array([])))
        idx=np.searchsorted(periods,period,side='left')
        recent=values[max(0,idx-8):idx]
        if len(recent):
            record['def_allowed']=round(float(recent.mean()),1)
            record['def_allowed_games']=int(len(recent))
        # The public nflverse schedule gives market-implied scores. Never
        # display the model's neutral missing-line defaults as market data.
        total=weekly.finite(getattr(row,'total_line',None),None)
        spread=weekly.finite(getattr(row,'spread_line',None),None)
        if total is not None and spread is not None and total>=abs(spread):
            home_points=(total+spread)/2
            away_points=(total-spread)/2
            record['expected_score']={'team':record['team'],'opponent':opp,
                'team_points':round(home_points if home else away_points,2),
                'opponent_points':round(away_points if home else home_points,2),
                'source':'nflverse market-implied score'}
    def feature_row(hist,game,p):
        feat={f'{s}_{w}':float(hist.tail(w)[s].mean()) for w in (3,8) for s in STATS}
        feat.update(games=len(hist),def_allowed=defense_value(table,game[1],p,period),home=game[2]); feat.update({f'pos_{q}':int(p==q) for q in POS})
        feat.update(weekly.current_context(hist,defense,game[1],p,period,game[0],game[2]))
        return feat
    def queue_reconstruction(record,hist,game,p):
        if game and hist is not None and not hist.empty and any(f not in record['pregame_scores'] for f in FORMATS):
            reconstruct[p].append((record,feature_row(hist,game,p)))
    for r in roster:
        p=r['position']; t=r['team']; id=r['id']; game=team_games.get(t); hist=histories.get(id)
        injury=injuries.get(r['espn']) if view=='current' else None; status=injury['status'] if injury else ('Not listed' if view=='current' and r['espn'] and meta.get('injuries_updated') and not meta.get('injury_warning') else 'Unknown')
        record={'id':id,'name':r['name'],'team':t,'position':p,'opponent':game[1] if game else None,'kickoff':game[0].kickoff.isoformat() if game and pd.notna(game[0].kickoff) else None,'injury':status,'injury_date':injury['date'] if injury else None,'status':'Ready','scores':{},'stats':{},'history':[]}
        rows.append(record)
        record['week']=week; record['score_type']='unavailable'
        record['home']=bool(game[2]) if game else None
        record['external']=external.get(id,{})
        record['pregame_scores']=weekly.frozen_scores(archive,period,id,record['kickoff'])
        if r.get('team_verified',True) or (r.get('source')=='stats' and r.get('last_period',0)//100==season and period-r.get('last_period',0)<=3):
            add_matchup(record,game,p)
        if hist is not None and len(hist):
            record['stats']={s:round(float(hist.tail(3)[s].mean()),2) for s in STATS}; record['season_stats']={s:round(float(hist[hist.season==season][s].mean()),2) for s in STATS} if (hist.season==season).any() else {}
            record['history']=[{'season':int(x.season),'week':int(x.week),'standard':float(x.fantasy_points),'half':float((x.fantasy_points+x.fantasy_points_ppr)/2),'ppr':float(x.fantasy_points_ppr)} for x in hist.tail(8).itertuples()]
        record['roster_source']=r.get('source','')
        if id in actuals:
            a=actuals[id]; record['team']=a.team; record['opponent']=a.opponent_team;
            for key in ['def_allowed','def_allowed_games','expected_score']: record.pop(key,None)
            add_matchup(record,team_games.get(a.team),p)
            if pd.notna(a.kickoff):
                record['kickoff']=a.kickoff.isoformat(); record['pregame_scores']=weekly.frozen_scores(archive,period,id,record['kickoff'])
            record['score_type']='actual'; record['status']='Final / actual points'; record['scores']={f:{'points':round(float(v),2),'model':'actual'} for f,v in zip(FORMATS,[a.fantasy_points,(a.fantasy_points+a.fantasy_points_ppr)/2,a.fantasy_points_ppr])}
            queue_reconstruction(record,hist,team_games.get(a.team),p)
            continue
        if not r.get('team_verified',True):
            if r.get('source')!='stats' or r.get('last_period',0)//100!=season or period-r.get('last_period',0)>3:
                record['status']='Current team unconfirmed'; continue
            record['status']='Team inferred from recent game'
        if not game: record['status']='Bye / no scheduled game'; continue
        if pd.isna(game[0].kickoff) or game[0].kickoff<=NOW:
            record['status']='No recorded player-game stats' if view=='historical' else ('Game locked — final player stats pending' if pd.notna(game[0].home_score) and pd.notna(game[0].away_score) else 'Game started / in progress'); record['score_type']='pending'; record['scores']=record['pregame_scores']; queue_reconstruction(record,hist,game,p); continue
        if hist is None or hist.empty:
            if record['external'] and injury_factor(status)>0:
                record['scores']={f:{'points':v,'model':'Sleeper only','external':v,'external_weight':1} for f,v in record['external'].items()}; record['score_type']='projected'; record['status']='External projection only — insufficient own history'
            else: record['status']='Insufficient history'
            continue
        feat={f'{s}_{w}':float(hist.tail(w)[s].mean()) for w in (3,8) for s in STATS}
        feat.update(games=len(hist),def_allowed=defense_value(table,game[1],p,period),home=game[2]); feat.update({f'pos_{q}':int(p==q) for q in POS})
        feat.update(weekly.current_context(hist,defense,game[1],p,period,game[0],game[2]))
        record['matchup']={k:round(float(feat[k]),2) for k in ['team_total','game_total','team_spread','rest','def_targets','def_rush','def_pass']}; record['score_type']='projected'; pending[p].append((record,feat))
    for p,entries in pending.items():
        if not entries: continue
        X=pd.DataFrame([x[1] for x in entries],columns=FEATURES); nn=models[p].predict(X); bl=baseline(X)
        for j,(rec,_) in enumerate(entries):
            factor=injury_factor(rec['injury']) if not meta.get('injury_warning') else (0 if injury_factor(rec['injury'])==0 else 1)
            for i,f in enumerate(FORMATS):
                m=evaluation['metrics'][p][f]; raw=float(nn[j,i] if m['selected']=='neural' else bl[j,i]); raw=max(0,raw); v=raw*factor
                ext=rec['external'].get(f); own=round(v,2); weight=weekly.external_weight(accuracy,p,f) if ext is not None and factor>0 else 0
                v=(1-weight)*v+weight*ext if weight else v
                rec['scores'][f]={'points':round(v,2),'base':round(raw,2),'own':own,'low':round(min(v,max(0,raw+m['residual_q10'])*factor),2),'high':round(max(v,max(raw,raw+m['residual_q90'])*factor),2),'model':m['selected']+(' + Sleeper' if weight else ''),'neural':round(max(0,float(nn[j,i]))*factor,2),'external':ext,'external_weight':round(weight,3)}
            if factor==0: rec['status']='Reported unavailable'
    # Reconstruct missing forecasts from earlier-week data only, never from
    # this week's game results, current injury reports or external forecasts.
    # Reconstruction is labeled explicitly and excluded from the forecast archive.
    for p,entries in reconstruct.items():
        if not entries: continue
        X=pd.DataFrame([x[1] for x in entries],columns=FEATURES); bl=baseline(X); nn=models[p].predict(X) if view!='historical' else None
        for j,(rec,feat) in enumerate(entries):
            for i,f in enumerate(FORMATS):
                if f in rec['pregame_scores']: continue
                m=evaluation['metrics'][p][f]
                if view=='historical':
                    rec['pregame_scores'][f]={'points':round(max(0,float(bl[j,i])),2),'model':'Historical 3-game estimate','reconstructed':True}
                else:
                    v=max(0,float(nn[j,i] if m['selected']=='neural' else bl[j,i]))
                    rec['pregame_scores'][f]={'points':round(v,2),'model':'Reconstructed '+m['selected'],'reconstructed':True,'neural':round(max(0,float(nn[j,i])),2)}
            if rec['score_type']=='pending': rec['scores']=rec['pregame_scores']
    print('Matchup audit:', {'defense_allowance':sum('def_allowed' in r for r in rows),'expected_score':sum('expected_score' in r for r in rows),'actual_with_matchup':sum(r.get('score_type')=='actual' and 'def_allowed' in r for r in rows)})
    if view=='current': weekly.save_forecasts(STATE,archive,rows,season,week,NOW)
    print('Score audit:',{'actual':sum(r.get('score_type')=='actual' for r in rows),'locked':sum(r.get('score_type')=='pending' for r in rows),'saved_pregame':sum(any(not s.get('reconstructed') for s in r.get('pregame_scores',{}).values()) for r in rows),'reconstructed':sum(any(s.get('reconstructed') for s in r.get('pregame_scores',{}).values()) for r in rows)})
    return sorted(rows,key=lambda r:r['name'].lower()),season,week

def week_roster(h,roster,season,week,archive):
    period=season*100+week
    current=h[h.period==period]
    prior=h[(h.period<period)&(h.season==season)&(h.week>=week-5)]
    seen=pd.concat([prior,current]).sort_values('period').drop_duplicates('player_id',keep='last')
    records={}
    names={r['id']:r for r in roster}
    for a in seen.itertuples():
        ident=str(a.player_id); fallback=names.get(ident,{})
        name=clean(getattr(a,'display_name','')) or fallback.get('name','') or ident
        records[ident]={'id':ident,'name':name,'position':a.position,'team':a.team,'espn':'','source':'historical stats','team_verified':True,'last_period':int(a.period)}
    for entry in archive.values():
        if entry['period']!=period or entry['id'] in records:continue
        ident=entry['id']; r=names.get(ident)
        if not r:continue
        team=entry.get('team')
        records[ident]={**r,'team':team or '', 'team_verified':bool(team),'espn':'','source':'historical archive'}
    return list(records.values())

def publish_weeks(h,games,roster,meta,season,week,rows):
    if week is None:return []
    archive=weekly.load_archive(STATE)
    directory=SITE/'weeks';directory.mkdir(exist_ok=True)
    weeks=[]
    available=sorted(int(w) for w in games.loc[(games.season==season)&games.kickoff.notna(),'week'].unique())
    for w in available:
        view='historical' if w<week else 'future' if w>week else 'current'
        if w==week:
            records=rows
        elif view=='historical':
            historical_roster=week_roster(h,roster,season,w,archive)
            records,_,_=projections(h,games,historical_roster,{},meta,target=(season,w),view=view,archive=archive)
        else:
            future_roster=[r for r in roster if r.get('team') and (r.get('team_verified') or r.get('source')=='stats')]
            records,_,_=projections(h,games,future_roster,{},meta,target=(season,w),view=view,archive=archive)
        path=f'weeks/{season}-{w:02d}.json'
        write_json(SITE/path,{'season':season,'week':w,'view':view,'players':records})
        weeks.append({'season':season,'week':w,'view':view,'path':path})
    print('Week navigation published:',[(x['week'],x['view']) for x in weeks])
    return weeks

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',choices=['daily','refresh'],default='daily'); args=ap.parse_args()
    path=STATE/'meta.json'; meta=json.loads(path.read_text()) if path.exists() else {}
    required=['history.parquet','games.parquet','roster.json','models.joblib','metrics.json']
    if args.mode=='daily' or meta.get('roster_schema')!=3 or meta.get('model_schema')!=2 or not all((STATE/x).exists() for x in required) or str(meta.get('trained',''))[:10]!=NOW.date().isoformat() and NOW.hour>=12:
        h=refresh_daily(meta); games=pd.read_parquet(STATE/'games.parquet'); sy,w=weekly.target_week(games,NOW); fit(h[h.period<sy*100+w] if w is not None else h,meta); meta['model_schema']=2
    else:
        h=pd.read_parquet(STATE/'history.parquet')
        try:
            games0=pd.read_parquet(STATE/'games.parquet'); raw=pd.read_csv(io.BytesIO(fetch(BASE+'schedules/games.csv').content)); raw=raw[raw.game_type.eq('REG')].copy(); raw['kickoff']=pd.to_datetime(raw.gameday+' '+raw.gametime.fillna('13:00'),errors='coerce').dt.tz_localize('America/New_York',ambiguous='NaT',nonexistent='NaT').dt.tz_convert('UTC'); raw['home_team']=raw.home_team.map(norm_team); raw['away_team']=raw.away_team.map(norm_team); games0=weekly.schedule_columns(raw); games0.to_parquet(STATE/'games.parquet',index=False)
            sy,w=weekly.target_week(games0,NOW)
            if w is not None:
                fresh=read_stats(sy).merge(games0.drop(columns=['season','week','away_team'],errors='ignore'),on='game_id',how='inner',validate='many_to_one'); fresh=fresh[fresh.home_score.notna()&fresh.away_score.notna()&(fresh.kickoff<NOW)].copy(); fresh['home']=(fresh.team==fresh.home_team).astype(int); h=pd.concat([h[h.season!=sy],fresh],ignore_index=True); h.to_parquet(STATE/'history.parquet',index=False)
            meta['actuals_updated']=timestamp(); meta['actuals_warning']=None
        except Exception as e: meta['actuals_warning']='Latest completed-game stats unavailable; showing last confirmed results.'; print('Actuals refresh:',e)
    if args.mode=='daily': meta['actuals_updated']=timestamp(); meta['actuals_warning']=None
    injuries=refresh_injuries(meta); games=pd.read_parquet(STATE/'games.parquet'); roster=json.loads((STATE/'roster.json').read_text())
    rows,season,week=projections(h,games,roster,injuries,meta); meta['predictions_updated']=timestamp(); write_json(path,meta)
    weeks=publish_weeks(h,games,roster,meta,season,week,rows)
    write_json(SITE/'data.json',{'season':season,'week':week,'weeks':weeks,'players':rows,'meta':meta,'evaluation':json.loads((STATE/'metrics.json').read_text()),'repository':os.environ.get('GITHUB_REPOSITORY','')})
    print(f'Published {len(rows)} players, season {season}, week {week}')
if __name__=='__main__': main()
