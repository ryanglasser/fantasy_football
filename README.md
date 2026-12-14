# Fantasy Edge AI — GitHub Pages edition

A mobile-first NFL start/sit and rankings app. Supports standard, half-PPR and full PPR (nflverse fantasy points, no custom scoring bonuses). Regular-season QB/RB/WR/TE.

## Deployment

1. In repository Settings > Pages, select **GitHub Actions** as source. GitHub Free requires a public repo for Pages; private repos require an eligible paid plan. Published personal Pages sites and their JSON are public even when the source repo is private. Never store credentials or private roster data here.
2. In Actions, select Fantasy Football — Update and retrain > Run workflow > main > daily. Enable Actions if needed.
3. Check the run logs for live data or deployment errors. Open the URL from Settings > Pages after successful deployment.
4. In Safari on iPhone/iPad, use Share > Add to Home Screen and Open as Web App if shown. Internet access required.

## Schedule (UTC)

- 12:17 daily: stats, retraining, retrospective evaluation, injury refresh, projections, deploy (6:17 AM CST / 7:17 AM CDT).
- 00:17, 03:17, 06:17, 09:17, 15:17, 18:17, 21:17: injury refresh, projections and deploy.
- Manual: Run workflow with daily (retrain all) or refresh. Cache eviction/missed training can trigger rebuilding.
- GitHub schedules can be delayed or skipped and can be disabled on inactive public repos. Cache holds historical data and models; historical seasons are reused while cached, current season downloaded daily.

## Model and limitations

- Weekly regular-season player stats and schedules from [nflverse](https://github.com/nflverse/nflverse-data), current season and previous five seasons. Roster from [Sleeper](https://docs.sleeper.com/), injuries from ESPN's unofficial injury endpoint. Check provider licenses before redistribution. Injury feed errors show a stale warning; not listed does not imply healthy.
- Separate scikit-learn MLPRegressor models per QB/RB/WR/TE (64, 32 hidden nodes, ReLU, Adam). Lagged three- and eight-game usage and output, position, experience, home/away, opposing defense PPR allowed. No fixed weights; models learn relationships.
- Hold out recent eight observed weeks where possible; compare MAE of MLP and three-game baseline, select better by position and scoring format, refit neural model on all completed games. Holdout is used for model selection, so selected accuracy can be optimistic. Retrospective validation, not a timestamped audit of published forecasts. Conditional on recorded appearances. Ranges are historical residual quantiles, not calibrated guarantees.
- Injury adjustments are heuristic: out/IR/suspended 0, doubtful 0.25, questionable 0.85. Games already started are locked. No projections for players without history. Earliest week with an unstarted regular-season game is targeted; no playoffs, weather, snap counts, kickers, DST, or league authentication. No offline mode.
- Free public GitHub Pages/standard public Actions runners subject to limits and terms. Private repo usage may consume Actions minutes; paid data sources not required.

## Testing

Run python scripts/test_pipeline.py after pip install -r requirements.txt. Synthetic smoke test and local syntax checks are not proof that live data retrieval, deployment or Safari behavior works. Verify first live run before using predictions.
