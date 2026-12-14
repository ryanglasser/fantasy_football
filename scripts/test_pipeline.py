"""Offline production GRU regression."""
import tempfile
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
import update as u
import gru
import weekly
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
    with tempfile.TemporaryDirectory() as tmp:
        u.STATE=Path(tmp);meta={};u.fit(h,meta)
        assert meta['architecture']['networks']==1 and meta['architecture']['parameters']==14467
        games=pd.DataFrame([dict(season=2026,week=1,home_team='KC',away_team='BUF',kickoff=now+timedelta(days=1),home_score=np.nan,away_score=np.nan,game_id='future')]);roster=[dict(id=f'{p}-0',name=p,position=p,team='KC',espn=p) for p in u.POS]
        weekly.external_projections=lambda *args,**kwargs:{}
        data,season,week=u.projections(h,games,roster,{'RB':{'status':'Out','date':'2026-01-01'}},meta,target=(2026,1))
        assert len(data)==4 and next(x for x in data if x['position']=='RB')['scores']['ppr']['points']==0
        assert all(set(x['scores'])==set(u.FORMATS) and x['scores']['ppr']['model']=='GRU' for x in data)
        assert len(weekly.load_archive(u.STATE))==12
        past=h[h.week<18];target=h[h.week==18].iloc[0];game=type('Game',(),target.to_dict())()
        net,sc=gru.load(u.STATE/'gru.pt')
        result=gru.forecast(net,sc,past,[(target.player_id,target.team,target.position,game,target.opponent_team,target.home)],int(target.period))
        idx=np.flatnonzero((d.player_id==target.player_id)&(d.period==target.period))[0]
        expected=gru.predict(net,sc,s[idx:idx+1],x.to_numpy(dtype=np.float32)[idx:idx+1])[0]
        assert np.allclose(result[target.player_id],expected,atol=1e-4),(result,expected)
    print('PASS: production GRU, train/inference parity, injuries and archive')
if __name__=='__main__':main()
