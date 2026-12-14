"""Offline production GRU regression."""
import tempfile
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
import update as u
import gru
import weekly
import expert
def main():
    rng=np.random.default_rng(17);rows=[];now=u.NOW
    for w in range(1,19):
        for p in u.POS:
            for j in range(12):
                v={s:float(rng.uniform(0,10)) for s in u.STATS};v['fantasy_points_ppr']=v['fantasy_points']+v['receptions']
                rows.append(dict(player_id=f'{p}-{j}',position=p,team='KC',opponent_team='BUF',season=2025,week=w,period=202500+w,home=1,kickoff=pd.Timestamp('2025-09-01',tz='UTC')+pd.Timedelta(days=7*w),home_score=24,away_score=17,game_id=f'g{w}',**v))
    h=pd.DataFrame(rows);d,s,x=gru.features(h)
    assert s.shape[1:]==(8,26) and x.shape[1]==69
    row=np.flatnonzero((d.player_id=='QB-0')&(d.week==2))[0]
    assert np.isclose(s[row,-1,0],h[(h.player_id=='QB-0')&(h.week==1)].iloc[0].targets)
    # Calendar-aligned display history is independent of model rows.
    calendar=h[['season','week','game_id','kickoff','home_score','away_score']].drop_duplicates('game_id')
    chart_weeks=u.chart_weeks(calendar,h,202518,pd.Timestamp('2026-02-01',tz='UTC'))
    assert [w for _,w,_ in chart_weeks]==list(range(10,18))
    full=h[(h.player_id=='QB-0') & (h.week<18)].copy();full.loc[full.week==12,['fantasy_points','fantasy_points_ppr']]=0
    sparse=full[~full.week.isin([11,13,15])].copy()
    chart=u.chart_history(sparse,chart_weeks);other=u.chart_history(full,chart_weeks)
    assert [(r['season'],r['week']) for r in chart]==[(r['season'],r['week']) for r in other]
    assert all(r['ppr']==0 and r['kind']=='no_recorded_points' for r in chart if r['week'] in [11,13,15])
    assert next(r for r in chart if r['week']==12)['kind']=='recorded'
    missing=u.chart_weeks(calendar,h[h.week!=14],202518,pd.Timestamp('2026-02-01',tz='UTC'))
    assert next(r for r in u.chart_history(None,missing) if r['week']==14)['ppr'] is None
    assert len(sparse)==14 and len(h)==864
    cross=calendar.copy();cross.loc[cross.week<=9,'season']=2024
    cross.loc[cross.week>9,'week']-=9
    cw=u.chart_weeks(cross,h,202504,pd.Timestamp('2026-02-01',tz='UTC'))
    assert [(y,w) for y,w,_ in cw]==[(2024,w) for w in range(5,10)]+[(2025,w) for w in range(1,4)]
    # Combined influence including both feeds, injury and missing data.
    for fpw in (0.,.05,.19,.20):
        for sl in (-20.,100.,None):
            v,sw,tw=expert.bounded_blend(10.,11.,fpw,sl,.8)
            assert tw<=.200001 and abs(v-10.)<=2.000001
    v,sw,tw=expert.bounded_blend(0.,0.,0.,None,0.)
    assert v==0 and sw==0 and tw==0
    core=np.array([5.,10.,20.]);p,w,e=expert.apply(None,core,'WR',None)
    assert np.array_equal(p,core) and not w.any()
    with tempfile.TemporaryDirectory() as tmp:
        u.STATE=Path(tmp);meta={};u.fit(h,meta)
        assert meta['architecture']['networks']==1 and meta['architecture']['parameters']==14467
        assert 1<=meta['architecture']['epochs']<=100 and meta['architecture']['max_epochs']==100 and meta['architecture']['early_stopping'] and meta['architecture']['early_stop_patience']==7
        # Verify the validation-selected schedule and deterministic refit.
        x_arr=x.to_numpy(dtype=np.float32);y=u.targets(d).astype(np.float32);pos=d.position.to_numpy();period=d.period.to_numpy()
        tr=np.flatnonzero(period<202515);va=np.flatnonzero(period>=202515)
        selected,sc0,lr=gru.train(s,x_arr,y,pos,tr,va)
        replay,sc1,lr1=gru.train(s,x_arr,y,pos,tr,replay=lr)
        assert 1<=len(lr)<=100 and lr==lr1
        assert np.allclose(gru.predict(selected,sc0,s[va],x_arr[va]),gru.predict(replay,sc1,s[va],x_arr[va]),atol=1e-5)
        games=pd.DataFrame([dict(season=2026,week=1,home_team='KC',away_team='BUF',kickoff=now+timedelta(days=1),home_score=np.nan,away_score=np.nan,game_id='future')]);roster=[dict(id=f'{p}-0',name=p,position=p,team='KC',espn=p) for p in u.POS]
        weekly.external_projections=lambda *args,**kwargs:{}
        u.availability_feed=lambda *args,**kwargs:{'WR-0':{'status':'IR','source':'Sleeper roster/injury status','date':'2026-01-01'}}
        expert.live_ranks=lambda *args,**kwargs:{}
        data,season,week=u.projections(h,games,roster,{'RB':{'status':'Out','date':'2026-01-01'}},meta,target=(2026,1))
        assert len(data)==4 and not next(x for x in data if x['position']=='RB')['scores']
        assert all(set(x['scores'])==set(u.FORMATS) for x in data if not x.get('confirmed_unavailable'))
        for p in ('WR','RB'):
            r=next(x for x in data if x['position']==p);assert r['confirmed_unavailable'] and not r['scores'] and r['score_type']=='unavailable'
        assert len(weekly.load_archive(u.STATE))==6
        # A completed game without a recorded player appearance must not
        # generate a synthetic pregame projection; actual stats win over IR.
        locked_games=games.copy();locked_games['kickoff']=now-timedelta(days=1);locked_games['home_score']=24;locked_games['away_score']=17
        actual_row=h.iloc[0].copy();actual_row['period']=202601;actual_row['season']=2026;actual_row['week']=1;actual_row['game_id']='future';actual_row['kickoff']=locked_games.iloc[0].kickoff
        h2=pd.concat([h,pd.DataFrame([actual_row])],ignore_index=True)
        locked_rows,_,_=u.projections(h2,locked_games,roster,{},meta,target=(2026,1),archive={})
        assert next(r for r in locked_rows if r['position']=='QB')['score_type']=='actual'
        assert next(r for r in locked_rows if r['position']=='WR')['confirmed_unavailable']
        for p in ('RB','TE'):
            r=next(x for x in locked_rows if x['position']==p);assert r['no_recorded_stats'] and not r['scores'] and not r['pregame_scores']
        past=h[h.week<18];target=h[h.week==18].iloc[0];game=type('Game',(),target.to_dict())()
        net,sc=gru.load(u.STATE/'gru.pt')
        result=gru.forecast(net,sc,past,[(target.player_id,target.team,target.position,game,target.opponent_team,target.home)],int(target.period))
        idx=np.flatnonzero((d.player_id==target.player_id)&(d.period==target.period))[0]
        expected=gru.predict(net,sc,s[idx:idx+1],x.to_numpy(dtype=np.float32)[idx:idx+1])[0]
        assert np.allclose(result[target.player_id],expected,atol=1e-4),(result,expected)
    print('PASS: production GRU, feature parity, injuries, archive, combined external caps and fallback')
if __name__=='__main__':main()
