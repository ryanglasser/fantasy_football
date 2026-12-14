'use strict';
const $=id=>document.getElementById(id);let data=null,lookup=new Map();const fmt=()=> $('format').value;const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const num=x=>Number.isFinite(x)?x.toFixed(1):'—';const label=p=>`${p.name} · ${p.team} ${p.position}`;const time=x=>x?new Date(x).toLocaleString():'Not available';const score=p=>p?.scores?.[fmt()]; const pregame=p=>p?.pregame_scores?.[fmt()]; const projected=p=>p?.confirmed_unavailable?undefined:actual(p)?pregame(p):p?.no_recorded_stats?undefined:score(p)||pregame(p); const finalPoints=p=>actual(p)?score(p):undefined; let boardLimit=5; let latest=null,selectedWeek=null,requestId=0; const weekKey=w=>w.season+'-'+w.week;
const actual=p=>p?.score_type==='actual';const locked=p=>actual(p)||p?.score_type==='pending'||(p?.kickoff&&Date.parse(p.kickoff)<=Date.now());const eligible=p=>!locked(p)&&!p?.confirmed_unavailable&&!p?.no_recorded_stats&&score(p)&&!String(p.status||'').startsWith('Reported unavailable')&&p.status!=='Bye / no scheduled game';
// Model preference compares projected points, not actual results or lineup locks.
// Explicitly unavailable players and players without recorded stats are excluded.
function modelEligible(p){
 return !!p&&!p.confirmed_unavailable&&!p.no_recorded_stats&&!String(p.status||'').startsWith('Reported unavailable')&&p.status!=='Bye / no scheduled game'&&Number.isFinite(projected(p)?.points);
}
function startChoice(a,b){
 if(!a||!b||a.id===b.id)return null;
 const ea=modelEligible(a),eb=modelEligible(b);
 if(ea&&eb){const x=projected(a).points,y=projected(b).points;return Math.abs(x-y)<.05?null:x>y?a:b;}
 return ea?a:eb?b:null;
}
function lineupWarning(p){
 if(!p)return '';
 if(p.confirmed_unavailable)return 'Unavailable — cannot start.';
 if(actual(p)||p.no_recorded_stats)return 'Game completed — lineup locked.';
 if(locked(p))return 'Game already started — lineup locked.';
 if(!eligible(p))return 'No available lineup projection.';
 return '';
}
function recommendation(a,b){
 if(!a||!b)return 'Choose two players to compare.';
 if(a.id===b.id)return 'Choose two different players.';
 const winner=startChoice(a,b),historical=data?.view==='historical';
 const x=projected(a),y=projected(b);
 if(!winner)return modelEligible(a)&&modelEligible(b)?'Even projections — no clear model preference.':'No eligible model projections — check player status.';
 const prefix=historical?'Historical projection preference: ':'Model prefers: ';
 const both=modelEligible(a)&&modelEligible(b);
 return prefix+winner.name+(both?' · +'+num(Math.abs(x.points-y.points))+' projected points':' · only eligible projection')+(historical?' · not a live lineup decision.':'.');
}
function availabilityMessage(a,b){
 if(!a||!b||a.id===b.id||data?.view==='historical')return '';
 const winner=startChoice(a,b);
 if(!winner||eligible(winner))return '';
 const other=winner.id===a.id?b:a;
 return winner.name+': '+lineupWarning(winner)+(eligible(other)&&modelEligible(other)?' '+other.name+' is the available lineup option.':' No available alternative in this comparison.');
}
function save(){try{localStorage.setItem('fantasy-edge',JSON.stringify({format:fmt(),a:$('a').value,b:$('b').value,pos:$('pos').value}));}catch(e){}}
function restore(){try{let x=JSON.parse(localStorage.getItem('fantasy-edge')||'{}');for(let k of ['format','a','b','pos'])if(x[k])$(k).value=x[k];}catch(e){}}
function filtered(){return (data?.players||[]).filter(p=>$('pos').value==='all'||p.position===$('pos').value)}
// Search the actual roster rather than relying on Safari's datalist behavior.
const normalize=x=>String(x??'').normalize('NFKD').replace(/[\u0300-\u036f]/g,'').toLowerCase().replace(/[^a-z0-9]+/g,' ').trim();
function matches(query,players){
  const q=normalize(query),tokens=q.split(' ').filter(Boolean);
  if(!tokens.length)return [];
  return players.filter(p=>{const s=normalize(label(p));return tokens.every(t=>s.includes(t));}).sort((a,b)=>{
    const rank=p=>{const n=normalize(p.name);return n===q?0:n.split(' ').some(w=>w===q)?1:n.startsWith(q)?2:n.includes(q)?3:4;};
    return rank(a)-rank(b)||a.name.localeCompare(b.name);
  });
}
function options(){lookup=new Map();for(const p of data.players)lookup.set(label(p),p);}
function resolve(id){
  const q=normalize($(id).value);
  const exact=lookup.get($(id).value);
  if(exact)return exact;
  if(!q)return undefined;
  const found=filtered().filter(p=>normalize(p.name)===q||normalize(label(p))===q);
  return found.length===1?found[0]:undefined;
}
function closeResults(id){$(id+'-results').hidden=true;$(id).setAttribute('aria-expanded','false');}
function showResults(id){
  if(!data)return;
  const input=$(id),box=$(id+'-results'),query=input.value;
  if(!normalize(query)||lookup.has(query)){closeResults(id);return;}
  const found=matches(query,filtered());
  box.replaceChildren();
  const status=document.createElement('div');status.className='search-summary';status.setAttribute('role','status');
  status.textContent=found.length?found.length+' matching player'+(found.length===1?'':'s')+(found.length>15?' — showing first 15; type more to narrow':''):'No matching players. Try another name or set position to All positions.';
  box.append(status);
  for(const p of found.slice(0,15)){
    const button=document.createElement('button');button.type='button';button.className='search-result';
    const name=document.createElement('strong');name.textContent=p.name;const details=document.createElement('small');details.textContent=p.team+' · '+p.position+(p.injury?' · '+p.injury:'');
    button.append(name,details);
    button.addEventListener('click',()=>selectPlayer(id,p));
    box.append(button);
  }
  box.hidden=false;input.setAttribute('aria-expanded','true');
}
function selectPlayer(id,p){$(id).value=label(p);closeResults(id);compare();}
function wireSearch(id){
  const input=$(id),box=$(id+'-results');
  input.addEventListener('input',()=>{if(data){compare();showResults(id);}});
  input.addEventListener('focus',()=>showResults(id));
  input.addEventListener('keydown',e=>{
    if(e.key==='Escape'){closeResults(id);return;}
    if(e.key==='ArrowDown'&&!box.hidden){const b=box.querySelector('button');if(b){e.preventDefault();b.focus();}}
    if(e.key==='Enter'&&data){e.preventDefault();const found=matches(input.value,filtered());const p=resolve(id)||(found.length===1?found[0]:undefined);if(p)selectPlayer(id,p);else showResults(id);}
  });
  box.addEventListener('keydown',e=>{if(e.key==='Escape'){input.focus();closeResults(id);}if(e.key==='ArrowDown'||e.key==='ArrowUp'){const buttons=[...box.querySelectorAll('button')],i=buttons.indexOf(document.activeElement);if(i>=0){e.preventDefault();const next=i+(e.key==='ArrowDown'?1:-1);if(next<0)input.focus();else buttons[Math.min(next,buttons.length-1)].focus();}}});
  document.addEventListener('click',e=>{if(!input.contains(e.target)&&!box.contains(e.target))closeResults(id);});
}
function projectionLabel(p,s){if(p?.confirmed_unavailable)return 'Unavailable · no projection';if(p?.no_recorded_stats)return 'No recorded player stats';return s?.reconstructed?'Reconstructed estimate (not saved pregame)':locked(p)?'Saved pregame projection':'Projected points';}
function expectedScore(p){
 const x=p?.expected_score;
 if(!x||!Number.isFinite(x.team_points)||!Number.isFinite(x.opponent_points))return 'Unavailable';
 return x.team+' '+num(x.team_points)+' – '+x.opponent+' '+num(x.opponent_points);
}
function defenseDisplay(p){
 if(!Number.isFinite(p?.def_allowed))return 'Unavailable';
 return num(p.def_allowed)+(p.def_allowed_games?' ('+p.def_allowed_games+' games)':'');
}
function historyChart(hist){
 if(!hist.length)return '<p class="muted">No completed NFL weeks available.</p>';
 const vals=hist.map(h=>h[fmt()]),max=Math.max(1,...vals.filter(Number.isFinite).map(Math.abs));
 const negative=vals.some(v=>v<0),crossSeason=new Set(hist.map(h=>h.season)).size>1;
 const chart='<div class="history labeled-history'+(negative?' has-negative':'')+'">'+hist.map(h=>{
  const v=h[fmt()],height=Number.isFinite(v)?Math.round(48*Math.abs(v)/max):0;
  const absent=h.kind==='no_recorded_points',missing=h.kind==='missing_data';
  const note=absent?'No recorded points (missed game, bye or no stat line)':missing?'Statistics unavailable':'Recorded fantasy points';
  const label=(crossSeason?String(h.season).slice(-2)+'/':'')+'W'+h.week;
  return `<div class="history-column${absent?' history-absent':''}" title="${esc(h.season)} W${esc(h.week)}: ${num(v)} points · ${esc(note)}" aria-label="${esc(h.season)} week ${esc(h.week)}: ${num(v)} points, ${esc(note)}"><span class="history-value">${num(v)}${absent?'*':''}</span><span class="history-positive">${Number.isFinite(v)&&v>=0?`<i style="height:${Math.max(2,height)}px"></i>`:''}</span>${negative?`<span class="history-negative">${Number.isFinite(v)&&v<0?`<i style="height:${Math.max(2,height)}px"></i>`:''}</span>`:''}<span class="history-week">${esc(label)}</span></div>`;
 }).join('')+'</div>';
 return chart+(hist.some(h=>h.kind==='no_recorded_points')?'<small class="history-legend">* No recorded points (missed game, bye or no stat line).</small>':'')+(hist.some(h=>h.kind==='missing_data')?'<small class="history-legend">— Statistics unavailable.</small>':'');
}
function playerCard(p,recommended=false){
 if(!p)return '<div class="player muted">Select a player from the search suggestions.</div>';
 const proj=projected(p),fin=finalPoints(p),hist=p.history||[];
 const detail=p.confirmed_unavailable?'Confirmed unavailable by '+(p.availability_source||'injury report'):p.no_recorded_stats?'Final game; no recorded player statistics. Participation not confirmed.':proj?(Number.isFinite(proj.low)?'Approx. range '+num(proj.low)+'–'+num(proj.high)+' · ':'')+(proj.model||'Model estimate'):'No projection available';
 return `<article class="player${recommended?' recommended-player':''}">${recommended?'<span class="start-badge">✓ Model preference</span>':''}<h3>${esc(p.name)}</h3>${lineupWarning(p)?`<div class="lineup-warning" role="note">${esc(lineupWarning(p))}</div>`:''}<small>${esc(p.position)} · ${esc(p.team)} ${p.home===false?'at':'vs'} ${esc(p.opponent||'—')}</small><div class="scorelabel">${esc(projectionLabel(p,proj))}</div><div class="points">${num(proj?.points)}</div><small>${esc(detail)}</small>${actual(p)?`<div class="scorelabel">Actual points · final</div><div class="points actual-points">${num(fin?.points)}</div>${proj&&fin?`<small>Difference: ${num(fin.points-proj.points)} points</small>`:''}`:p.confirmed_unavailable||p.no_recorded_stats?'':locked(p)?'<p class="muted">Game locked · final stats pending. Projection is not a live score.</p>':''}${locked(p)&&proj?.captured?`<p class="muted">Saved ${esc(time(proj.captured))} before kickoff.</p>`:''}<p><small>Injury: ${esc(p.injury)} · ${esc(p.status)}<br>Kickoff: ${esc(time(p.kickoff))}</small></p>${Number.isFinite(proj?.external)?`<p class="muted">Sleeper projection: ${num(proj.external)} · weight ${((proj.sleeper_weight??proj.external_weight??0)*100).toFixed(1)}%</p>`:''}${Number.isFinite(proj?.fantasypros_rank)?`<p class="muted">FantasyPros rank: ${num(proj.fantasypros_rank)} · rank-derived estimate ${num(proj.fantasypros_estimate)} · weight ${((proj.fantasypros_weight||0)*100).toFixed(1)}%</p>`:''}<div class="matchup-summary"><small>Expected final score · market implied</small><strong>${esc(expectedScore(p))}</strong><small>Opponent PPR allowed / game to ${esc(p.position)}</small><strong>${esc(defenseDisplay(p))}</strong></div><small>Last ${hist.length} completed NFL weeks before selected week · fantasy points</small>${historyChart(hist)}</article>`;
}
function compare(){if(!data)return;let a=resolve('a'),b=resolve('b'),x=projected(a),y=projected(b);const winner=startChoice(a,b);$('cards').innerHTML=playerCard(a,!!winner&&winner.id===a?.id)+playerCard(b,!!winner&&winner.id===b?.id);$('recommendation').textContent=recommendation(a,b);const warning=availabilityMessage(a,b);$('lineup-warning').textContent=warning;$('lineup-warning').hidden=!warning;let stats=[['Targets','targets'],['Rushing attempts','carries'],['Receptions','receptions'],['Receiving yards','receiving_yards'],['Rushing yards','rushing_yards'],['Receiving TDs','receiving_tds'],['Rushing TDs','rushing_tds'],['Pass attempts','attempts'],['Completions','completions'],['Passing yards','passing_yards'],['Passing TDs','passing_tds'],['Interceptions','interceptions']];$('comparison').innerHTML=a&&b?`<div class="tablewrap"><table><thead><tr><th>Per game (last 3 / season)</th><th>${esc(a.name)}</th><th>${esc(b.name)}</th></tr></thead><tbody>${stats.map(([n,k])=>`<tr><td>${n}</td><td>${num(a.stats?.[k])} / ${num(a.season_stats?.[k])}</td><td>${num(b.stats?.[k])} / ${num(b.season_stats?.[k])}</td></tr>`).join('')}<tr><td>Opponent PPR allowed / game to position (last 8 available games)</td><td>${esc(defenseDisplay(a))}</td><td>${esc(defenseDisplay(b))}</td></tr><tr><td>Expected final score (market implied)</td><td>${esc(expectedScore(a))}</td><td>${esc(expectedScore(b))}</td></tr><tr><td>Neural network projection</td><td>${num(x?.neural)}</td><td>${num(y?.neural)}</td></tr><tr><td>FantasyPros rank-derived estimate</td><td>${num(x?.fantasypros_estimate)}</td><td>${num(y?.fantasypros_estimate)}</td></tr><tr><td>Sleeper projection</td><td>${num(x?.external??a.external?.[fmt()])}</td><td>${num(y?.external??b.external?.[fmt()])}</td></tr><tr><td>Combined outside weight</td><td>${Number.isFinite(x?.external_weight)?(x.external_weight*100).toFixed(1)+'%':'—'}</td><td>${Number.isFinite(y?.external_weight)?(y.external_weight*100).toFixed(1)+'%':'—'}</td></tr></tbody></table></div>`:'';save();}
function boardRows(candidates,limit){
 return candidates.filter(p=>projected(p)||finalPoints(p)).sort((a,b)=>(finalPoints(b)||projected(b)).points-(finalPoints(a)||projected(a)).points||a.name.localeCompare(b.name)).slice(0,limit);
}
function rankings(){
 const q=$('filter').value,candidates=normalize(q)?matches(q,filtered()):filtered();
 const all=boardRows(candidates,Infinity),rows=all.slice(0,boardLimit);
 $('rankings').innerHTML=rows.map(p=>{const proj=projected(p),fin=finalPoints(p);return `<tr><td><strong>${esc(p.name)}</strong><br><small>${esc(p.team)} ${esc(p.position)}</small></td><td>${esc(p.opponent||'—')}</td><td class="board-score">${num(proj?.points)}${proj?.reconstructed?'<br><small>Estimate*</small>':locked(p)&&proj?'<br><small>Pregame</small>':''}</td><td class="board-score">${num(fin?.points)}</td><td><small>${p.confirmed_unavailable?'Unavailable':p.no_recorded_stats?'Final / no stats':actual(p)?'Final':locked(p)?'Locked':'Upcoming'}<br>${esc(p.injury)}</small></td></tr>`;}).join('')||'<tr><td colspan="5">No matching scores.</td></tr>';
 $('board-count').textContent='Showing '+rows.length+' of '+all.length+' players with scores';
 const button=$('board-more');button.hidden=all.length<=5;button.textContent=boardLimit===5?'Show top '+Math.min(100,all.length):'Show top 5';button.setAttribute('aria-expanded',String(boardLimit>5));
 $('board-note').textContent='Ranked by actual points when final, otherwise projected points.'+(rows.some(p=>projected(p)?.reconstructed)?' *Estimate reconstructed after kickoff using earlier weeks only; not a saved forecast.':'');
}
function architectureSummary(a){
 if(!a||a.kind!=='GRU')return '<small>GRU architecture will appear after retraining.</small>';
 return `<figure class="nn-figure"><figcaption><strong>Unified GRU + conservative expert gate</strong><span class="nn-positions">${['QB','RB','WR','TE'].map(p=>'<span class="nn-badge">'+p+'</span>').join('')}</span></figcaption><svg class="nn-diagram expert-diagram" viewBox="0 0 360 245" role="img" aria-label="Shared GRU, dense layers and bounded learned expert weighting with a shared external cap"><g fill="#e5f3e9" stroke="#42775b"><rect x="5" y="5" width="107" height="37" rx="6"/><rect x="126" y="5" width="107" height="37" rx="6"/><rect x="5" y="61" width="107" height="37" rx="6"/><rect x="126" y="61" width="107" height="37" rx="6"/><rect x="126" y="116" width="107" height="36" rx="6"/><rect x="244" y="116" width="111" height="36" rx="6"/><rect x="126" y="170" width="107" height="36" rx="6"/><rect x="5" y="170" width="107" height="36" rx="6"/><rect x="126" y="219" width="107" height="22" rx="6"/></g><g stroke="#42775b" fill="none" stroke-width="1.5"><path d="M112 23H126M180 42V61M112 79H126M180 98V116M180 152V170M244 134H233M112 188H126M180 206V219"/></g><g class="nn-count"><text x="58" y="19">${a.sequence_games} prior games</text><text x="58" y="32">${a.sequence_channels} channels/game</text><text x="180" y="19">GRU</text><text x="180" y="32">${a.recurrent_units} units</text><text x="58" y="75">Context</text><text x="58" y="88">${a.context_features} features</text><text x="180" y="75">Dense layers</text><text x="180" y="88">${a.dense.join(' → ')}</text><text x="180" y="130">Core GRU</text><text x="180" y="143">3 score outputs</text><text x="300" y="130">FantasyPros</text><text x="300" y="143">Rank / uncertainty</text><text x="180" y="183">Expert gate (16)</text><text x="180" y="196">Combined cap 20%</text><text x="58" y="183">Sleeper</text><text x="58" y="196">Shared budget</text><text x="180" y="233">Final 3 scores</text></g></svg><div class="nn-caption"><span>${Number(a.parameters).toLocaleString()} active parameters · MAE / AdamW</span><span>${a.epochs} selected core epochs / ${a.max_epochs||100} max · ${a.expert_enabled?(a.expert_epochs||20)+' expert epochs':'Core fallback'}</span></div><small class="nn-note">Early stopping: ${a.early_stopping===false?'disabled':(a.early_stop_patience||7)+' epochs without validation improvement'}. Expert corrections ≤ 2 points; both sources share the 20% limit.</small></figure>`;
}
function monitor(){let m=data.meta,e=data.evaluation;$('architecture').innerHTML=architectureSummary(m.architecture);let dates=[['Player statistics',m.stats_updated],['Neural network trained',m.trained],['Historical evaluation',m.evaluated],['Injury feed checked successfully',m.injuries_updated],['Predictions',m.predictions_updated],['Completed-game stats',m.actuals_updated||m.stats_updated],['External projections',m.external_updated]];$('timestamps').innerHTML=dates.map(([n,v])=>`<div class="time"><strong>${n}</strong>${esc(time(v))}</div>`).join('');$('metrics').innerHTML=`<p class="muted">Holdout: ${Math.floor(e.cutoff/100)} W${e.cutoff%100} through ${Math.floor(e.through/100)} W${e.through%100} · ${e.training_rows.toLocaleString()} training examples</p><table><thead><tr><th>Position</th><th>GRU MAE</th><th>Baseline MAE</th><th>Bias</th><th>Samples</th></tr></thead><tbody>${Object.entries(e.metrics).map(([p,v])=>{let z=v[fmt()];return `<tr><td>${esc(p)}</td><td>${num(z.neural_mae)}</td><td>${num(z.baseline_mae)}</td><td>${num(z.bias)}</td><td>${z.samples}</td></tr>`}).join('')}</tbody></table>`;}
function externalMonitor(){
 const m=data.meta||{},a=m.expert_accuracy||{},t=m.expert_training||{},h=t.holdout,l=m.expert_live||{},pct=v=>Number.isFinite(v)?(v*100).toFixed(2)+'%':'—',prec=v=>Number.isFinite(v)?v.toFixed(4):'—';
 const rows=Object.entries(a).filter(([p,v])=>v[fmt()]).map(([p,v])=>{const x=v[fmt()];return `<tr><td>${esc(p)}</td><td>${prec(x.core_mae)}</td><td>${prec(x.expert_mae)}</td><td>${prec(x.final_mae)}</td><td>${num(x.bias)}</td><td>${pct(x.mean_weight)}</td><td>${x.samples} / ${x.weeks}</td></tr>`;});
 $('external-metrics').innerHTML=`<p class="muted">FantasyPros rank matches: ${m.fantasypros_count||0}; Sleeper matches: ${m.external_count||0}. ${t.enabled?'Learned expert layer enabled.':esc(t.reason||'Core fallback.')} Current mean external weight ${pct(l.mean_weight)}, maximum ${pct(l.max_weight)}, max adjustment ${num(l.max_adjustment)} pts. Combined limit 20% and 2 points. Sleeper may use at most 10% and only with sufficient matched accuracy evidence.</p>`+(h?`<p class="muted">Retrospective held-out balanced MAE (earlier frozen core): ${prec(h.core_balanced_mae)} → ${prec(h.enhanced_balanced_mae)}. Distinct from live performance.</p>`:'')+`<p class="muted">Prospective results: paired actuals against archived pre-kickoff GRU-only, learned gate and final projections. Older forecasts preserved, but excluded from this model's comparison.</p>`+(rows.length?`<div class="tablewrap"><table><thead><tr><th>Position</th><th>Core MAE</th><th>Expert MAE</th><th>Final MAE</th><th>Bias</th><th>Outside weight</th><th>Games / weeks</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>`:'<p class="muted">No completed forecasts for the new model yet.</p>');
}
function render(){options();compare();rankings();monitor();externalMonitor();for(const id of ['a','b'])if(!$(id+'-results').hidden||document.activeElement===$(id))showResults(id);}
function navState(){
 const weeks=latest?.weeks||[],idx=weeks.findIndex(w=>weekKey(w)===selectedWeek);
 $('week').textContent=data?.week?`${data.season} · Week ${data.week}`:'No regular-season games';
 $('week-prev').disabled=idx<=0;
 $('week-next').disabled=idx<0||idx>=weeks.length-1;
 $('week-current').hidden=!latest?.week||selectedWeek===weekKey(latest);
 $('week-note').textContent=data?.view==='historical'?'Historical week: saved pregame projections when available; otherwise labeled three-game estimates using only earlier games. Actual scores are recorded results. Model Monitor shows latest training.':data?.view==='future'?'Future week: preliminary model projections using available history and scheduled opponents. Future injuries and external forecasts are not yet incorporated.':'';
}
async function selectWeek(key){
 if(!latest)return;
 const entry=(latest.weeks||[]).find(w=>weekKey(w)===key);
 if(key!==weekKey(latest)&&!entry)return;
 const id=++requestId,previous=data,chosen=['a','b'].map(k=>[k,resolve(k)]);
 $('week-prev').disabled=true;$('week-next').disabled=true;
 try{
  let payload=latest;
  if(key!==weekKey(latest)){
   const r=await fetch(entry.path+'?'+encodeURIComponent(latest.meta.predictions_updated),{cache:'no-store'});
   if(!r.ok)throw Error('Week data unavailable');
   payload=await r.json();
   if(weekKey(payload)!==key||!Array.isArray(payload.players))throw Error('Week data mismatch');
  }
  if(id!==requestId)return;
  data={...latest,...payload,view:entry?.view||'current'};selectedWeek=key;
  for(const [k,p] of chosen){if(!p)continue;const next=data.players.find(x=>x.id===p.id);$(k).value=next?label(next):p.name;}
  boardLimit=5;render();navState();
 }catch(e){if(id===requestId){data=previous;navState();$('notice').textContent='Could not load the selected week. Try again or use Refresh.';}}
}
function shiftWeek(delta){const weeks=latest?.weeks||[],idx=weeks.findIndex(w=>weekKey(w)===selectedWeek);if(idx>=0&&weeks[idx+delta])selectWeek(weekKey(weeks[idx+delta]));}
async function load(){
 const id=++requestId;
 try{const r=await fetch('data.json?'+Date.now(),{cache:'no-store'});if(!r.ok)throw Error('Data not published');const incoming=await r.json();if(id!==requestId)return;
 const old=latest, wasCurrent=!selectedWeek||!old||selectedWeek===weekKey(old);latest=incoming;
 if(!latest.weeks?.length&&latest.week)latest.weeks=[{season:latest.season,week:latest.week,view:'current'}];
 let warnings=[];if(latest.meta.injury_warning)warnings.push(latest.meta.injury_warning);if(latest.meta.availability_warning)warnings.push('Some supplemental availability feeds unavailable; check injury status.');if(latest.meta.external_warning)warnings.push(latest.meta.external_warning);if(latest.meta.fantasypros_warning)warnings.push(latest.meta.fantasypros_warning);if(latest.meta.actuals_warning)warnings.push(latest.meta.actuals_warning);if(latest.meta.roster_warning)warnings.push('Some roster sources unavailable.');if(Date.now()-Date.parse(latest.meta.predictions_updated)>4*3600000)warnings.push('Predictions are more than 4 hours old.');if(Date.now()-Date.parse(latest.meta.stats_updated)>30*3600000)warnings.push('Statistics are more than 30 hours old.');if(Date.now()-Date.parse(latest.meta.injuries_updated)>4*3600000)warnings.push('Injury report is more than 4 hours old.');$('notice').textContent=warnings.join(' ');
 if(!latest.week){data=latest;selectedWeek=null;render();navState();return;}
 await selectWeek(wasCurrent||!latest.weeks.some(w=>weekKey(w)===selectedWeek)?weekKey(latest):selectedWeek);
 }catch(e){if(id===requestId)$('notice').textContent='Could not load projections. Run the GitHub workflow (Daily) to publish the first dataset, or check your internet connection.';}
}

restore();wireSearch('a');wireSearch('b');for(const id of ['format','pos'])$(id).addEventListener('change',()=>{if(data)render();});$('filter').addEventListener('input',()=>{boardLimit=5;if(data)rankings()});$('board-more').addEventListener('click',()=>{boardLimit=boardLimit===5?100:5;if(data)rankings()});$('week-prev').addEventListener('click',()=>shiftWeek(-1));$('week-next').addEventListener('click',()=>shiftWeek(1));$('week-current').addEventListener('click',()=>{if(latest?.week)selectWeek(weekKey(latest));});$('reload').addEventListener('click',load);load();setInterval(load,5*60*1000);
