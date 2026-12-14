# GlasserLabs Fantasy Football — GitHub Pages edition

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

## Weekly scores and external ensemble (v3)
The target week remains visible through Monday night and rolls forward after the last kickoff plus 18 hours. Completed player-game actual points are drawn from nflverse; pending stats are labeled, never assumed to be zero. Three-hour refreshes fetch current-season completed statistics and schedule. Model training excludes target-week outcomes. Adds opponent position targets/yards allowed, recent volume trend and volatility, game totals, team spreads, rest and roof; missing market data uses neutral defaults. Historical market lines are closing lines, potentially optimistic relative to early-week forecasts. No live in-game fantasy score guarantee.
Sleeper external projections are fetched via an unofficial public endpoint and matched by provider IDs; not guaranteed available. Before-kickoff own, external and blend forecasts are archived in Actions cache and evaluated on matched actuals. The blend starts after 50 observations across at least 3 weeks per position/scoring format; weights use shrunk inverse MAE, bounded 20–80%. Until then external scores are displayed for comparison only (or as a labeled external-only projection for rookies). Cache eviction can erase archive history; no fabricated prior accuracy. No paid feeds enabled. Respect provider usage terms. Final points may differ from custom league scoring.

## Challenger benchmark (production unchanged)
Daily/push CPU-only benchmark tests MLP, 3-game baseline, 1D CNN, GRU, histogram gradient boosting and validation-weighted ensemble. Uses the latest eight weeks as a separate test, preceding eight as validation, all older weeks for fitting. Sequence features contain only prior appearances, with padding mask; transforms fit on training only. Candidates do not replace production automatically. Conditional on recorded appearances; closing market lines may differ from earlier lines. No retrospective injuries or external forecasts. Results are cached and displayed in the expandable Model Monitor section. No paid APIs, GPUs, or services.

## Phase 2 shared-model benchmark
One shared set of weights for all four positions; compare pooled MLP, CNN and GRU. Staged validation search across sequence length, recurrent width/depth, dropout, position-balanced training, learning rate and loss. Expanded lagged features include target/carry/pass/opportunity shares from recorded skill-position stats, efficiency, days since last game, team scoring/volume and opponent allowance trends. No same-week stat leakage; train-only scalers and imputation. Finalists are evaluated on a later chronological holdout and an earlier retrospective backtest of the selected configuration. Latest eight weeks were inspected in Phase 1, so this is exploratory, not an untouched prospective test. MAE, RMSE, bias, weekly MAE, same-position/flex start-sit accuracy and decision regret reported; pairs are comparable prior-projection starters and actual ties are excluded. Production unchanged until prospective evidence supports migration. No new paid data; snap counts, red-zone tracking and timestamped teammate injuries are not included yet. CPU-only public Actions benchmark is bounded and nonblocking.\n
## Phase 3 training optimization and utilization
A controlled offline experiment retains the winning 32-unit shared GRU (8 games, MAE loss, 20% dropout). Compare 12/24/48 epochs, constant/cosine/plateau LR, early stopping with seven-epoch patience and a separate four-week stopping split. Compare original Phase 2 features against expanded historical utilization on identical rows/splits. Free nflverse PFR snap counts joined by unambiguous PFR-to-GSIS ID and game ID; nflverse play-by-play provides red-zone and inside-10/5 opportunities, third-down usage, air yards/deep targets, red-zone shares, and snap-normalized usage. Source coverage is reported; unavailable feeds are not assumed zero. Cache historical summaries, refresh current season. Lag all utilization, fit imputation/scaling on training only. No deployment of challenger weights; retrospective test reused, prospective confirmation remains necessary. No paid feeds or GPUs.
