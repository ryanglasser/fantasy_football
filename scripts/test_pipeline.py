"""Offline smoke test with synthetic data; does not contact NFL data sources."""
import tempfile
from pathlib import Path
from datetime import timedelta
import numpy as np
import pandas as pd
import update as u

def main():
    rng=np.random.default_rng(17); rows=[]; now=u.NOW
    for w in range(1,19):
        for p in u.POS:
            for j in range(12):
                v={s:float(rng.uniform(0,10)) for s in u.STATS}; v['fantasy_points_ppr']=v['fantasy_points']+v['receptions']
                rows.append(dict(player_id=f'{p}-{j}',position=p,team='KC',opponent_team='BUF',season=2025,week=w,period=202500+w,home=1,**v))
    h=pd.DataFrame(rows); f=u.historical_features(h)
    row=f[(f.player_id=='QB-0')&(f.week==2)].iloc[0]; assert np.isclose(row.targets_3,h[(h.player_id=='QB-0')&(h.week==1)].iloc[0].targets)
    with tempfile.TemporaryDirectory() as tmp:
        u.STATE=Path(tmp); meta={}; u.fit(h,meta)
        games=pd.DataFrame([dict(season=2026,week=1,home_team='KC',away_team='BUF',kickoff=now+timedelta(days=1))]); roster=[dict(id=f'{p}-0',name=p,position=p,team='KC',espn=p) for p in u.POS]
        data,season,week=u.projections(h,games,roster,{'RB':{'status':'Out','date':'2026-01-01'}},meta); assert (season,week)==(2026,1); assert len(data)==4; assert next(x for x in data if x['position']=='RB')['scores']['ppr']['points']==0
        assert all(set(x['scores'])==set(u.FORMATS) for x in data); u.write_json(u.STATE/'test.json',data)
    print('PASS: lagged features, chronological evaluation, neural training, projections, injury adjustment, JSON output')
if __name__=='__main__': main()
