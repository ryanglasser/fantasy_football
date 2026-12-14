# GlasserLabs Fantasy Football

Free NFL regular-season QB/RB/WR/TE start/sit and rankings app. Standard, half-PPR and full-PPR.

## Production
One shared CPU PyTorch GRU for all positions: eight prior games, 26 channels, 69 context features, 32 recurrent units, dense layers 64/32, three scoring outputs, 20% dropout, MAE loss, AdamW, initial LR .002, adaptive reduction, early stopping patience 7 (max 48 epochs), 14,467 parameters. Choose epochs and LR on chronological stopping data; replay selected schedule on all eligible training history. Latest eight completed weeks held out for retrospective accuracy evaluation, not an untouched prospective test. Rolling three-game baseline is diagnostic only. Target-week outcomes excluded from training and current predictions. Original-input GRU won Phase 3 validation; experimental benchmark files removed. Git history retains research.

## Deployment
Public GitHub Pages and standard public Actions runners only; no paid services. Daily training at 12:17 UTC and refresh every three hours at :17 otherwise. Manual daily or refresh. Install requirements and CPU PyTorch 2.6.0 from https://download.pytorch.org/whl/cpu. Run scripts/test_pipeline.py for offline regression. Safari Share > Add to Home Screen; internet required.

## Data
nflverse stats/schedules (current and previous five seasons), Sleeper roster/external projections, ESPN unofficial injury feed. Week navigation, saved pregame forecasts, final actuals, labeled three-game estimates when archive missing. Injury adjustment heuristic; no live scores. Free FantasyPros weekly position ranks via DynastyProcess (https://github.com/dynastyprocess/data), converted to fantasy point estimates by training-only isotonic calibration. Learned 16-unit expert gate uses rank/disagreement/availability and core forecast, with 454 parameters when enabled. Gate trained against earlier out-of-sample core forecasts, validation decides whether active. Strict player/team/position/kickoff match for live ranks. Daily retraining and fallback if feed or validation fails. Combined FantasyPros and Sleeper weight <=20%, adjustment <=2 points relative to injury-adjusted core. Sleeper max 10%, only if at least 50 matched GRU games across 3 weeks per position/format and better MAE than own model. No external-only model if GRU history missing. Paired prospective core/gate/final MAE from saved pregame predictions, older forecasts preserved. Historical closing lines may differ from early-week lines; MAE loss can underpredict conditional means. No playoffs, kickers, DST, custom league scoring or paid APIs. Actions cache eviction may erase archive history.

## Layout
scripts/update.py data and publication; scripts/gru.py model and features; scripts/expert.py bounded expert head, calibration and feed; scripts/weekly.py matchup and archive; scripts/test_pipeline.py regression; site/ static website; .github/workflows/update.yml deployment.
