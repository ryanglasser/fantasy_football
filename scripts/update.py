"""GitHub Actions pipeline. Only public football data is used."""
import argparse, io, json, os, warnings
from datetime import datetime, timezone, timedelta
import weekly
from pathlib import Path
import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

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

def fit(h,meta):
    import gru
    gru.fit(h,STATE,meta)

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

def unavailable_status(status):
    # Explicit roster/injury codes only; do not turn an unknown designation
    # or a missing injury report into a confirmed absence.
    import re
    s=re.sub(r'[^a-z0-9]+',' ',str(status or '').lower()).strip()
    return s in {'out','o','ir','ir r','ir dfr','injured reserve','reserve injured','reserve injured designated for return','injured reserve designated for return','reserve injured returned to practice','suspended','sus','physically unable to perform','pup','reserve pup','reserve physically unable to perform','non football injury','non football illness','nfi','reserve nfi','reserve non football injury','reserve non football illness','inactive','inact','ineligible','reserve suspended','did not play','dnp'}

def injury_factor(status):
    if unavailable_status(status):return 0
    s=str(status).lower().strip()
    if s=='doubtful':return .25
    if s=='questionable':return .85
    return 1

def availability_feed(roster,season,week,meta):
    """Refresh independent public reserve/availability evidence for this week.
    Match by stable ID and team. Do not treat absent entries as healthy."""
    by_id={r['id']:r for r in roster};by_sid={r.get('sleeper_id'):r for r in roster if r.get('sleeper_id')}
    out={};sources=[];notes=[]
    def put(r,status,source,team):
        if not r or not team or norm_team(team)!=r['team'] or not unavailable_status(status):return
        # Multiple sources agree on absence; retain the strongest explicit designation.
        out[r['id']]={'status':str(status),'source':source,'date':timestamp()}
    try:
        payload=fetch('https://api.sleeper.app/v1/players/nfl').json()
        if not isinstance(payload,dict) or len(payload)<100:raise ValueError('Invalid Sleeper roster')
        for sid,a in payload.items():
            if not isinstance(a,dict):continue
            r=by_id.get(clean(a.get('gsis_id'))) or by_sid.get(str(sid))
            for status in (a.get('status'),a.get('injury_status')):
                put(r,status,'Sleeper roster/injury status',a.get('team'))
        sources.append('Sleeper')
    except Exception as e:notes.append('Sleeper availability: '+str(e))
    try:
        w=pd.read_parquet(io.BytesIO(fetch(f'{BASE}weekly_rosters/roster_weekly_{season}.parquet').content))
        if not {'week','gsis_id','team'}.issubset(w.columns):raise ValueError('Invalid weekly roster schema')
        if 'game_type' in w:w=w[w.game_type.eq('REG')]
        w=w[w.week.eq(week)]
        if w.empty:raise ValueError('No roster for target week')
        for a in w.to_dict('records'):
            r=by_id.get(clean(a.get('gsis_id')))
            for key in ('status','status_description','roster_status','injury_status'):
                put(r,clean(a.get(key)),'nflverse target-week roster',a.get('team'))
        sources.append('nflverse weekly roster')
    except Exception as e:notes.append('Weekly roster availability: '+str(e))
    meta['availability_sources']=sources;meta['availability_count']=len(out)
    meta['availability_warning']='; '.join(notes) if notes else None
    print('Availability sources:',sources,'confirmed unavailable:',len(out),'Puka Nacua:',out.get('00-0039075'),flush=True)
    return out

def chart_weeks(games,h,period,now):
    """One calendar of completed NFL regular-season weeks for every player.
    Missing scores are display-only; never modify historical training rows."""
    prior=games[(games.season*100+games.week)<period]
    recorded=set(h['game_id'].astype(str))
    result=[]
    for (season,week),g in prior.groupby(['season','week'],sort=True):
        if not (g.kickoff.notna() & (g.kickoff<now) & g.home_score.notna() & g.away_score.notna()).all():continue
        result.append((int(season),int(week),set(g.game_id.astype(str)).issubset(recorded)))
    return result[-8:]

def chart_history(hist,weeks):
    by_week={(int(x.season),int(x.week)):x for x in hist.itertuples()} if hist is not None else {}
    result=[]
    for season,week,covered in weeks:
        x=by_week.get((season,week))
        if x is not None:
            row={'standard':float(x.fantasy_points),'half':float((x.fantasy_points+x.fantasy_points_ppr)/2),'ppr':float(x.fantasy_points_ppr),'kind':'recorded'}
        elif covered:
            row={'standard':0.,'half':0.,'ppr':0.,'kind':'no_recorded_points'}
        else:
            row={'standard':None,'half':None,'ppr':None,'kind':'missing_data'}
        result.append({'season':season,'week':week,**row})
    return result

def projections(h,games,roster,injuries,meta,target=None,view='current',archive=None):
    import gru, expert
    evaluation=json.loads((STATE/'metrics.json').read_text())
    season,week=target or weekly.target_week(games,NOW)
    if week is None:
        return [{'id':r['id'],'name':r['name'],'position':r['position'],'team':r['team'],'injury':'Unknown','status':'No upcoming regular-season game','scores':{},'stats':{},'history':[]} for r in roster],None,None
    period=season*100+week
    current=games[(games.season==season)&(games.week==week)]
    # Exclude target-week results from all projection inputs, even on Sunday.
    past=h[h.period<period]; table=defense_table(past); histories={k:g.sort_values('period') for k,g in past.groupby('player_id')}
    history_weeks=chart_weeks(games,h,period,NOW)
    team_games={t:(row,opp,home) for row in current.itertuples() for t,opp,home in [(row.home_team,row.away_team,1),(row.away_team,row.home_team,0)]}
    rows=[]; pending={p:[] for p in POS}; reconstruct={p:[] for p in POS}
    defense=weekly.opponent_context(past)
    actuals={str(x.player_id):x for x in h[h.period==period].itertuples()}
    external=weekly.external_projections(SESSION,season,week,roster,meta) if view=='current' else {}
    archive=weekly.load_archive(STATE) if archive is None else archive
    accuracy=weekly.evaluate_archive(archive,h) if view=='current' else {}
    if view=='current': meta['external_accuracy']=accuracy
    ranks=expert.live_ranks(games,roster,season,week,meta) if view=='current' else {}
    gate=expert.load(STATE) if view=='current' else None
    availability=availability_feed(roster,season,week,meta) if view=='current' else {}
    recorded_games=set(h.loc[h.period==period,'game_id'].astype(str))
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
        injury=injuries.get(r['espn']) if view=='current' else None
        evidence=availability.get(id)
        if evidence and (not injury or not unavailable_status(injury['status'])):injury=evidence
        status=injury['status'] if injury else ('Not listed — availability not confirmed' if view=='current' and r['espn'] and meta.get('injuries_updated') and not meta.get('injury_warning') else 'Unknown')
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
        record['history']=chart_history(hist,history_weeks)
        record['roster_source']=r.get('source','')
        record['availability_source']=injury.get('source','ESPN injury report') if injury else None
        if id in actuals:
            a=actuals[id]; record['team']=a.team; record['opponent']=a.opponent_team;
            for key in ['def_allowed','def_allowed_games','expected_score']: record.pop(key,None)
            add_matchup(record,team_games.get(a.team),p)
            if pd.notna(a.kickoff):
                record['kickoff']=a.kickoff.isoformat(); record['pregame_scores']=weekly.frozen_scores(archive,period,id,record['kickoff'])
            record['score_type']='actual'; record['status']='Final / actual points'; record['scores']={f:{'points':round(float(v),2),'model':'actual'} for f,v in zip(FORMATS,[a.fantasy_points,(a.fantasy_points+a.fantasy_points_ppr)/2,a.fantasy_points_ppr])}
            queue_reconstruction(record,hist,team_games.get(a.team),p)
            continue
        # Actual recorded performance takes priority over later injury reports.
        # Explicit absence overrides every model and source, before or after kickoff.
        if game and unavailable_status(status):
            record['confirmed_unavailable']=True;record['status']='Reported unavailable — '+status
            record['score_type']='unavailable'
            record['scores']={}  # Not playing: no projection, not a synthetic zero.
            record['external']={}
            # Preserve genuinely saved forecasts for auditing, never create one.
            continue
        if not r.get('team_verified',True):
            if r.get('source')!='stats' or r.get('last_period',0)//100!=season or period-r.get('last_period',0)>3:
                record['status']='Current team unconfirmed'; continue
            record['status']='Team inferred from recent game'
        if not game: record['status']='Bye / no scheduled game'; continue
        if pd.isna(game[0].kickoff) or game[0].kickoff<=NOW:
            final=pd.notna(game[0].home_score) and pd.notna(game[0].away_score)
            recorded=str(game[0].game_id) in recorded_games
            record['score_type']='pending'
            if final and recorded:
                record['status']='Final — no recorded player stats; participation unconfirmed'
                record['no_recorded_stats']=True
                record['scores']={}
            else:
                record['status']='Game locked — player stats pending' if final else 'Game started / in progress'
                record['scores']=record['pregame_scores']
            # Never reconstruct a hypothetical score for a player with no
            # recorded appearance after kickoff. Keep real archived forecasts.
            continue
        if hist is None or hist.empty:
            record['status']='Insufficient GRU history — outside forecast reference only'
            continue
        feat={f'{s}_{w}':float(hist.tail(w)[s].mean()) for w in (3,8) for s in STATS}
        feat.update(games=len(hist),def_allowed=defense_value(table,game[1],p,period),home=game[2]); feat.update({f'pos_{q}':int(p==q) for q in POS})
        feat.update(weekly.current_context(hist,defense,game[1],p,period,game[0],game[2]))
        record['matchup']={k:round(float(feat[k]),2) for k in ['team_total','game_total','team_spread','rest','def_targets','def_rush','def_pass']}; record['score_type']='projected'; pending[p].append((record,feat))
    forecasts={}
    if view!='historical':
        requests=[]
        for entries in list(pending.values())+list(reconstruct.values()):
            for rec,_ in entries:
                game=team_games.get(rec['team'])
                if game:requests.append((rec['id'],rec['team'],rec['position'],game[0],game[1],game[2]))
        if requests:
            net,sc=gru.load(STATE/'gru.pt'); forecasts=gru.forecast(net,sc,past,requests,period)
    for p,entries in pending.items():
        if not entries: continue
        for j,(rec,_) in enumerate(entries):
            factor=injury_factor(rec['injury']) if not meta.get('injury_warning') else (0 if injury_factor(rec['injury'])==0 else 1)
            raw_vec=forecasts[rec['id']]
            rank=ranks.get(rec['id'])
            enhanced,fpw,fp=expert.apply(gate,raw_vec,p,rank) if factor>0 else (raw_vec,np.zeros(3),[None]*3)
            for i,f in enumerate(FORMATS):
                m=evaluation['metrics'][p][f]; raw=float(raw_vec[i]); own=raw*factor
                ep=float(enhanced[i])*factor; fw=float(fpw[i]); ext=rec['external'].get(f)
                # Do not let Sleeper counteract injury adjustments. Combined
                # external budget includes the learned FantasyPros gate.
                requested=weekly.external_weight(accuracy,p,f) if ext is not None and factor==1 else 0.
                v,sw,tw=expert.bounded_blend(own,ep,fw,ext,requested)
                rec['scores'][f]={'points':round(v,2),'base':round(raw,2),'own':round(own,2),'low':round(min(v,max(0,raw+m['residual_q10'])*factor),2),'high':round(max(v,max(raw,raw+m['residual_q90'])*factor),2),'model':'GRU + expert' if fw or sw else 'GRU','neural':round(own,2),'expert_points':round(ep,2),'fantasypros_rank':rank['rank'] if rank else None,'fantasypros_estimate':fp[i],'fantasypros_weight':round(fw*(1-sw),5),'external':ext,'sleeper_weight':round(sw,5),'external_weight':round(tw,5),'external_adjustment':round(v-own,2),'expert_version':1,'rank_captured':rank['captured'] if rank else None}
                assert tw<=.2000001 and abs(v-own)<=2.000001
            if factor==0: rec['status']='Reported unavailable'
    # Reconstruct missing forecasts from earlier-week data only, never from
    # this week's game results, current injury reports or external forecasts.
    # Reconstruction is labeled explicitly and excluded from the forecast archive.
    for p,entries in reconstruct.items():
        if not entries: continue
        X=pd.DataFrame([x[1] for x in entries],columns=FEATURES); bl=baseline(X)
        for j,(rec,feat) in enumerate(entries):
            for i,f in enumerate(FORMATS):
                if f in rec['pregame_scores']: continue
                m=evaluation['metrics'][p][f]
                if view=='historical':
                    rec['pregame_scores'][f]={'points':round(max(0,float(bl[j,i])),2),'model':'Historical 3-game estimate','reconstructed':True}
                else:
                    v=max(0,float(forecasts[rec['id']][i]))
                    rec['pregame_scores'][f]={'points':round(v,2),'model':'Reconstructed '+m['selected'],'reconstructed':True,'neural':round(v,2)}
            if rec['score_type']=='pending': rec['scores']=rec['pregame_scores']
    print('Matchup audit:', {'defense_allowance':sum('def_allowed' in r for r in rows),'expected_score':sum('expected_score' in r for r in rows),'actual_with_matchup':sum(r.get('score_type')=='actual' and 'def_allowed' in r for r in rows)})
    if view=='current':
        weekly.save_forecasts(STATE,archive,rows,season,week,pd.Timestamp.now(tz='UTC'))
        meta['expert_accuracy']=weekly.evaluate_expert(archive,h)
        scored=[s for r in rows if r.get('score_type')=='projected' for s in r['scores'].values() if s.get('expert_version')]
        meta['expert_live']={'scores':len(scored),'mean_weight':float(np.mean([s['external_weight'] for s in scored])) if scored else 0.,'max_weight':max([s['external_weight'] for s in scored],default=0.),'max_adjustment':max([abs(s['external_adjustment']) for s in scored],default=0.)}
        print('External influence audit:',meta['expert_live'],flush=True)
    print('Availability audit:',{'unavailable':sum(bool(r.get('confirmed_unavailable')) for r in rows),'final_without_stats':sum(bool(r.get('no_recorded_stats')) for r in rows),'Puka Nacua':[(r['status'],r['scores']) for r in rows if r['id']=='00-0039075']},flush=True)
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
    required=['history.parquet','games.parquet','roster.json','gru.pt','metrics.json']
    if args.mode=='daily' or meta.get('roster_schema')!=3 or meta.get('model_schema')!=6 or not all((STATE/x).exists() for x in required) or str(meta.get('trained',''))[:10]!=NOW.date().isoformat() and NOW.hour>=12:
        h=refresh_daily(meta); games=pd.read_parquet(STATE/'games.parquet'); sy,w=weekly.target_week(games,NOW); fit(h[h.period<sy*100+w] if w is not None else h,meta); meta['model_schema']=6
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
    # Preserve historical forecasts; discard obsolete benchmark/model cache only.
    for pattern in ('models.joblib','benchmark.json','phase2.json','phase3.json','phase3-*.parquet','ranking-feature-report.json','external-gru-report.json'):
        for old in STATE.glob(pattern):old.unlink(missing_ok=True)
    rows,season,week=projections(h,games,roster,injuries,meta); meta['predictions_updated']=timestamp()
    meta['deployment_run_id']=os.environ.get('GITHUB_RUN_ID',''); meta['deployment_run_attempt']=os.environ.get('GITHUB_RUN_ATTEMPT','')
    write_json(path,meta)
    weeks=publish_weeks(h,games,roster,meta,season,week,rows)
    write_json(SITE/'data.json',{'season':season,'week':week,'weeks':weeks,'players':rows,'meta':meta,'evaluation':json.loads((STATE/'metrics.json').read_text()),'repository':os.environ.get('GITHUB_REPOSITORY','')})
    print(f'Published {len(rows)} players, season {season}, week {week}')
if __name__=='__main__': main()
