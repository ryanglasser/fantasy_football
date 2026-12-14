'use strict';
const $=id=>document.getElementById(id);let data=null,lookup=new Map();const fmt=()=> $('format').value;const esc=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));const num=x=>Number.isFinite(x)?x.toFixed(1):'—';const label=p=>`${p.name} · ${p.team} ${p.position}`;const time=x=>x?new Date(x).toLocaleString():'Not available';const score=p=>p?.scores?.[fmt()]; const pregame=p=>p?.pregame_scores?.[fmt()]; const projected=p=>actual(p)?pregame(p):score(p)||pregame(p); const finalPoints=p=>actual(p)?score(p):undefined; let boardLimit=5; let latest=null,selectedWeek=null,requestId=0; const weekKey=w=>w.season+'-'+w.week;
const actual=p=>p?.score_type==='actual';const locked=p=>actual(p)||p?.score_type==='pending'||(p?.kickoff&&Date.parse(p.kickoff)<=Date.now());const eligible=p=>!locked(p)&&score(p)&&!['Reported unavailable','Bye / no scheduled game'].includes(p.status);
function recommendation(a,b){if(!a||!b)return 'Choose two players to compare.';if(a.id===b.id)return 'Choose two different players.';const x=score(a),y=score(b);if(actual(a)&&actual(b))return Math.abs(x.points-y.points)<.05?'Both players finished tied.':(x.points>y.points?a.name:b.name)+' scored more actual points: +'+num(Math.abs(x.points-y.points));if(data?.view==='historical')return 'Historical comparison — no actionable start decision.';if(locked(a)||locked(b)){if(eligible(a)||eligible(b)){const p=eligible(a)?a:b;return 'Available start: '+p.name+' · other player is locked. Actual points cannot be substituted retroactively.';}return 'Both players locked or unavailable; no actionable start decision.';}if(eligible(a)&&eligible(b)){if(Math.abs(x.points-y.points)<.05)return 'Even projection — check injury and risk.';return 'START '+(x.points>y.points?a.name:b.name)+' · +'+num(Math.abs(x.points-y.points))+' projected points this week';}if(eligible(a)||eligible(b))return 'START '+(eligible(a)?a.name:b.name)+' · only available projection; check other player status.';return 'No actionable projections — check player status.';}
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
function projectionLabel(p,s){return s?.reconstructed?'Reconstructed estimate (not saved pregame)':locked(p)?'Saved pregame projection':'Projected points';}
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
 if(!hist.length)return '<p class="muted">No completed games recorded.</p>';
 const vals=hist.map(h=>h[fmt()]),max=Math.max(1,...vals.filter(Number.isFinite).map(Math.abs));
 const negative=vals.some(v=>v<0);
 return '<div class="history labeled-history'+(negative?' has-negative':'')+'">'+hist.map(h=>{
  const v=h[fmt()],height=Number.isFinite(v)?Math.round(48*Math.abs(v)/max):0;
  return `<div class="history-column" title="${esc(h.season)} W${esc(h.week)}: ${num(v)} points"><span class="history-value">${num(v)}</span><span class="history-positive">${v>=0?`<i style="height:${height}px"></i>`:''}</span>${negative?`<span class="history-negative">${v<0?`<i style="height:${height}px"></i>`:''}</span>`:''}<span class="history-week">W${esc(h.week)}</span></div>`;
 }).join('')+'</div>';
}
function playerCard(p){
 if(!p)return '<div class="player muted">Select a player from the search suggestions.</div>';
 const proj=projected(p),fin=finalPoints(p),hist=p.history||[];
 const detail=proj?(Number.isFinite(proj.low)?'Approx. range '+num(proj.low)+'–'+num(proj.high)+' · ':'')+(proj.model||'Model estimate'):'No projection available';
 return `<article class="player"><h3>${esc(p.name)}</h3><small>${esc(p.position)} · ${esc(p.team)} ${p.home===false?'at':'vs'} ${esc(p.opponent||'—')}</small><div class="scorelabel">${esc(projectionLabel(p,proj))}</div><div class="points">${num(proj?.points)}</div><small>${esc(detail)}</small>${actual(p)?`<div class="scorelabel">Actual points · final</div><div class="points actual-points">${num(fin?.points)}</div>${proj&&fin?`<small>Difference: ${num(fin.points-proj.points)} points</small>`:''}`:locked(p)?'<p class="muted">Game locked · final stats pending. Projection is not a live score.</p>':''}${locked(p)&&proj?.captured?`<p class="muted">Saved ${esc(time(proj.captured))} before kickoff.</p>`:''}<p><small>Injury: ${esc(p.injury)} · ${esc(p.status)}<br>Kickoff: ${esc(time(p.kickoff))}</small></p>${Number.isFinite(proj?.external)?`<p class="muted">Sleeper projection: ${num(proj.external)} · blend weight ${Math.round((proj.external_weight||0)*100)}%</p>`:''}<div class="matchup-summary"><small>Expected final score · market implied</small><strong>${esc(expectedScore(p))}</strong><small>Opponent PPR allowed / game to ${esc(p.position)}</small><strong>${esc(defenseDisplay(p))}</strong></div><small>Last ${hist.length} completed games before target week · actual fantasy points</small>${historyChart(hist)}</article>`;
}
function compare(){if(!data)return;let a=resolve('a'),b=resolve('b'),x=projected(a),y=projected(b);$('cards').innerHTML=playerCard(a)+playerCard(b);$('recommendation').textContent=recommendation(a,b);let stats=[['Targets','targets'],['Rushing attempts','carries'],['Receptions','receptions'],['Receiving yards','receiving_yards'],['Rushing yards','rushing_yards'],['Receiving TDs','receiving_tds'],['Rushing TDs','rushing_tds'],['Pass attempts','attempts'],['Completions','completions'],['Passing yards','passing_yards'],['Passing TDs','passing_tds'],['Interceptions','interceptions']];$('comparison').innerHTML=a&&b?`<div class="tablewrap"><table><thead><tr><th>Per game (last 3 / season)</th><th>${esc(a.name)}</th><th>${esc(b.name)}</th></tr></thead><tbody>${stats.map(([n,k])=>`<tr><td>${n}</td><td>${num(a.stats?.[k])} / ${num(a.season_stats?.[k])}</td><td>${num(b.stats?.[k])} / ${num(b.season_stats?.[k])}</td></tr>`).join('')}<tr><td>Opponent PPR allowed / game to position (last 8 available games)</td><td>${esc(defenseDisplay(a))}</td><td>${esc(defenseDisplay(b))}</td></tr><tr><td>Expected final score (market implied)</td><td>${esc(expectedScore(a))}</td><td>${esc(expectedScore(b))}</td></tr><tr><td>Neural network projection</td><td>${num(x?.neural)}</td><td>${num(y?.neural)}</td></tr><tr><td>Sleeper projection</td><td>${num(x?.external)}</td><td>${num(y?.external)}</td></tr></tbody></table></div>`:'';save();}
function boardRows(candidates,limit){
 return candidates.filter(p=>projected(p)||finalPoints(p)).sort((a,b)=>(finalPoints(b)||projected(b)).points-(finalPoints(a)||projected(a)).points||a.name.localeCompare(b.name)).slice(0,limit);
}
function rankings(){
 const q=$('filter').value,candidates=normalize(q)?matches(q,filtered()):filtered();
 const all=boardRows(candidates,Infinity),rows=all.slice(0,boardLimit);
 $('rankings').innerHTML=rows.map(p=>{const proj=projected(p),fin=finalPoints(p);return `<tr><td><strong>${esc(p.name)}</strong><br><small>${esc(p.team)} ${esc(p.position)}</small></td><td>${esc(p.opponent||'—')}</td><td class="board-score">${num(proj?.points)}${proj?.reconstructed?'<br><small>Estimate*</small>':locked(p)&&proj?'<br><small>Pregame</small>':''}</td><td class="board-score">${num(fin?.points)}</td><td><small>${actual(p)?'Final':locked(p)?'Locked':'Upcoming'}<br>${esc(p.injury)}</small></td></tr>`;}).join('')||'<tr><td colspan="5">No matching scores.</td></tr>';
 $('board-count').textContent='Showing '+rows.length+' of '+all.length+' players with scores';
 const button=$('board-more');button.hidden=all.length<=5;button.textContent=boardLimit===5?'Show top '+Math.min(100,all.length):'Show top 5';button.setAttribute('aria-expanded',String(boardLimit>5));
 $('board-note').textContent='Ranked by actual points when final, otherwise projected points.'+(rows.some(p=>projected(p)?.reconstructed)?' *Estimate reconstructed after kickoff using earlier weeks only; not a saved forecast.':'');
}
function architectureSummary(arch){
 const all=Object.entries(arch||{});if(!all.length)return '<small>Neural network architecture will appear after retraining.</small>';
 const x=all[0][1],same=all.every(([,v])=>JSON.stringify(v)===JSON.stringify(x));
 function diagram(v){
  const counts=[v.inputs,...v.hidden,v.outputs],layers=counts.length;
  const cols=counts.map((n,i)=>({n,x:48+i*244/Math.max(1,layers-1),label:i===0?'Input':i===layers-1?'Output':'Hidden '+i,ys:Array.from({length:Math.min(n,5)},(_,j)=>53+(j-(Math.min(n,5)-1)/2)*15)}));
  const edges=cols.slice(0,-1).map((c,i)=>c.ys.map(y=>cols[i+1].ys.map(z=>`<line x1="${c.x}" y1="${y}" x2="${cols[i+1].x}" y2="${z}"/>`).join('')).join('')).join('');
  const nodes=cols.map((c,i)=>`<g class="nn-layer ${i===0?'nn-input':i===layers-1?'nn-output':'nn-hidden'}">${c.ys.map(y=>`<circle cx="${c.x}" cy="${y}" r="5.2"/>`).join('')}<text x="${c.x}" y="13" class="nn-label">${esc(c.label)}</text><text x="${c.x}" y="101" class="nn-count">${c.n} neurons</text></g>`).join('');
  return `<svg class="nn-diagram" viewBox="0 0 340 110" role="img" aria-label="${esc(counts.join(' to '))} neurons, ${v.layers} layers; schematic representative nodes"><g class="nn-edges">${edges}</g>${nodes}</svg><div class="nn-caption"><span>${v.layers} layers · ${esc(v.activation.toUpperCase())} / ${esc(v.optimizer.toUpperCase())}</span><span>${Number(v.parameters).toLocaleString()} parameters/model</span></div>`;
 }
 const badges=all.map(([p])=>`<span class="nn-badge">${esc(p)}</span>`).join('');
 return '<figure class="nn-figure"><figcaption><strong>Neural network architecture</strong><span class="nn-positions">'+badges+'</span></figcaption>'+(same?diagram(x):all.map(([p,v])=>'<small>'+esc(p)+'</small>'+diagram(v)).join(''))+'<small class="nn-note">Separate weights for each position · schematic nodes · outputs: Standard, Half PPR, Full PPR</small></figure>';
}
function benchmarkMonitor(){
 const b=data.benchmark,box=$('benchmark-results');
 if(!b){box.innerHTML='<p class="muted">Benchmark not yet published. The production model remains unchanged.</p>';return;}
 const names=['Baseline','MLP','CNN','GRU','Boosting','Ensemble'];
 const period=p=>Math.floor(p/100)+' W'+p%100;
 const rows=Object.entries(b.positions).map(([p,v])=>{const r=v[fmt()];return `<tr><td>${esc(p)}</td>${names.map(k=>`<td>${num(r.test_mae[k])}</td>`).join('')}<td>${esc(r.validation_winner)}</td><td>${num(r.test_improvement)}</td></tr>`;}).join('');
 box.innerHTML=`<p class="muted">Benchmark only · production unchanged. Validation starts ${period(b.validation_start)}; separate test ${period(b.test_start)}–${period(b.through)}. Lower test MAE is better. Trained on ${b.training_rows.toLocaleString()} earlier player-games. ${esc(time(b.generated))}</p><div class="tablewrap"><table><thead><tr><th>Position</th>${names.map(k=>'<th>'+k+'</th>').join('')}<th>Validation pick</th><th>Test gain*</th></tr></thead><tbody>${rows}</tbody></table></div><p class="muted">*Test gain vs validation-selected MLP/baseline, positive is better. Ensemble weights learned on validation only. All candidates use earlier-game information; no historical injury adjustments or external forecasts.</p>`;
}
function phase2Monitor(){
 const box=$('phase2-results'),b=data.phase2;
 if(!b){box.innerHTML='<p class="muted">Shared-network benchmark not yet published. Production unchanged.</p>';return;}
 const f=fmt(),w=b.winner,a=b.architecture,sel=b.selected_test[f],inc=b.incumbent_test[f],base=b.baseline_test[f],older=b.earlier_test[f];
 const period=p=>Math.floor(p/100)+' W'+p%100;
 const pct=v=>v==null?'—':num(v)+'%';
 const row=(n,r)=>`<tr><td>${esc(n)}</td><td>${num(r.mae)}</td><td>${num(r.rmse)}</td><td>${num(r.bias)}</td><td>${pct(r.start_sit_accuracy)}</td><td>${num(r.regret)}</td><td>${pct(r.flex_accuracy)}</td><td>${num(r.flex_regret)}</td></tr>`;
 const models=Object.entries(b.test_finalists).map(([n,r])=>row(n,r[f])).join('');
 const positions=['QB','RB','WR','TE'].map(p=>`<tr><td>${p}</td><td>${num(inc.positions[p].mae)}</td><td>${num(sel.positions[p].mae)}</td><td>${pct(sel.positions[p].start_sit_accuracy)}</td></tr>`).join('');
 box.innerHTML=`<p><strong>Validation winner: ${esc(w.name)}</strong> · one shared set of weights for all positions. ${w.window} games · ${w.kind==='MLP'?'dense only':w.hidden+' hidden units × '+w.layers+' layers'} · ${Number(a.parameters).toLocaleString()} parameters. ${a.context_features} context features; ${a.sequence_channels} sequence channels.</p><p class="muted">${b.candidate_count} configurations · ${b.train_rows.toLocaleString()} training examples · validation from ${period(b.validation_start)} · test ${period(b.test_start)}–${period(b.through)} (${b.test_rows.toLocaleString()} games). Balanced MAE gain vs incumbent: ${num(b.balanced_gain)} points. ${esc(time(b.generated))}</p><div class="tablewrap"><table><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>Bias</th><th>Start/sit</th><th>Regret</th><th>Flex</th><th>Flex regret</th></tr></thead><tbody>${row('Incumbent',inc)}${row('Rolling average',base)}${models}${row('Winner · earlier backtest',older)}</tbody></table></div><div class="tablewrap"><table><thead><tr><th>Position</th><th>Incumbent MAE</th><th>Winner MAE</th><th>Start/sit</th></tr></thead><tbody>${positions}</tbody></table></div><p class="muted">Start/sit: similar prior-projection starters, same week/position; flex includes RB/WR/TE. Regret is points lost per decision. ${esc(b.caveat)}</p><details><summary>Validation search results</summary><div class="tablewrap"><table><thead><tr><th>Configuration</th><th>Balanced MAE</th><th>CPU seconds</th></tr></thead><tbody>${b.candidates.map(c=>`<tr><td>${esc(c.config.name)}</td><td>${num(c.validation.balanced_mae)}</td><td>${num(c.architecture.seconds)}</td></tr>`).join('')}</tbody></table></div></details>`;
}
function phase3Monitor(){
 const box=$('phase3-results'),b=data.phase3;
 if(!b){box.innerHTML='<p class="muted">Training and utilization benchmark not yet published. Production unchanged.</p>';return;}
 const f=fmt(),w=b.winner,t=b.training,per=p=>Math.floor(p/100)+' W'+p%100;
 const row=(n,r)=>`<tr><td>${esc(n)}</td><td>${num(r[f].mae)}</td><td>${num(r[f].rmse)}</td><td>${num(r[f].bias)}</td><td>${num(r[f].start_sit_accuracy)}%</td><td>${num(r[f].regret)}</td><td>${num(r[f].flex_accuracy)}%</td><td>${num(r[f].flex_regret)}</td></tr>`;
 box.innerHTML=`<p><strong>Validation winner: ${esc(w.name)}</strong> · ${t.chosen_epoch}/${t.epochs_run} epochs · ${esc(w.schedule)} schedule · ${t.context_features} contextual inputs · ${t.sequence_channels} sequence channels · ${Number(t.parameters).toLocaleString()} parameters.</p><p class="muted">${b.candidate_count} configurations · early stopping from ${per(b.stop_start)} · validation from ${per(b.validation_start)} · retrospective test ${per(b.test_start)}–${per(b.through)}. Balanced MAE gain over Phase 2 control: ${num(b.gain)}. ${esc(time(b.generated))}</p><div class="tablewrap"><table><thead><tr><th>Model</th><th>MAE</th><th>RMSE</th><th>Bias</th><th>Start/sit</th><th>Regret</th><th>Flex</th><th>Flex regret</th></tr></thead><tbody>${Object.entries(b.test_finalists).map(([n,r])=>row(n,r)).join('')}</tbody></table></div><details><summary>Training search and feed coverage</summary><div class="tablewrap"><table><thead><tr><th>Configuration</th><th>Validation MAE</th><th>Epochs used/run</th></tr></thead><tbody>${b.candidates.map(c=>`<tr><td>${esc(c.config.name)}</td><td>${num(c.validation.balanced_mae)}</td><td>${c.training.chosen_epoch}/${c.training.epochs_run}</td></tr>`).join('')}</tbody></table></div><div class="tablewrap"><table><thead><tr><th>Season</th><th>Snap coverage</th><th>Play-by-play coverage</th></tr></thead><tbody>${Object.entries(b.coverage).map(([yr,r])=>`<tr><td>${esc(yr)}</td><td>${num(r.snap_pct)}%</td><td>${num(r.pbp_pct)}%</td></tr>`).join('')}</tbody></table></div>${(b.warnings||[]).map(v=>'<p class="muted">'+esc(v)+'</p>').join('')}</details><p class="muted">${esc(b.caveat)}</p>`;
}
function monitor(){let m=data.meta,e=data.evaluation;$('architecture').innerHTML=architectureSummary(m.architecture);let dates=[['Player statistics',m.stats_updated],['Neural network trained',m.trained],['Historical evaluation',m.evaluated],['Injury feed checked successfully',m.injuries_updated],['Predictions',m.predictions_updated],['Completed-game stats',m.actuals_updated||m.stats_updated],['External projections',m.external_updated]];$('timestamps').innerHTML=dates.map(([n,v])=>`<div class="time"><strong>${n}</strong>${esc(time(v))}</div>`).join('');$('metrics').innerHTML=`<p class="muted">Holdout: ${Math.floor(e.cutoff/100)} W${e.cutoff%100} through ${Math.floor(e.through/100)} W${e.through%100} · ${e.training_rows.toLocaleString()} training examples</p><table><thead><tr><th>Position</th><th>Neural MAE</th><th>Baseline MAE</th><th>Selected</th><th>Samples</th></tr></thead><tbody>${Object.entries(e.metrics).map(([p,v])=>{let z=v[fmt()];return `<tr><td>${esc(p)}</td><td>${num(z.neural_mae)}</td><td>${num(z.baseline_mae)}</td><td>${esc(z.selected)}</td><td>${z.samples}</td></tr>`}).join('')}</tbody></table>`;}
function externalMonitor(){const m=data.meta||{},a=m.external_accuracy||{};const rows=Object.entries(a).filter(([p,v])=>v[fmt()]).map(([p,v])=>{const x=v[fmt()];return `<tr><td>${esc(p)}</td><td>${num(x.own_mae)}</td><td>${num(x.external_mae)}</td><td>${num(x.blend_mae)}</td><td>${x.samples} / ${x.weeks}</td></tr>`;});$('external-metrics').innerHTML=`<p class="muted">Matched external projections: ${m.external_count||0}. External blending begins after 50 matched completed player-games across 3 weeks per position and scoring format. Historical forecasts are recorded before kickoff; only real matched results are scored.</p>`+(rows.length?`<div class="tablewrap"><table><thead><tr><th>Position</th><th>Own MAE</th><th>Sleeper MAE</th><th>Blend MAE</th><th>Games / weeks</th></tr></thead><tbody>${rows.join('')}</tbody></table></div>`:'<p class="muted">No matched completed forecast history yet.</p>');}
function render(){options();compare();rankings();monitor();externalMonitor();benchmarkMonitor();phase2Monitor();phase3Monitor();for(const id of ['a','b'])if(!$(id+'-results').hidden||document.activeElement===$(id))showResults(id);}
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
 let warnings=[];if(latest.meta.injury_warning)warnings.push(latest.meta.injury_warning);if(latest.meta.external_warning)warnings.push(latest.meta.external_warning);if(latest.meta.actuals_warning)warnings.push(latest.meta.actuals_warning);if(latest.meta.roster_warning)warnings.push('Some roster sources unavailable.');if(Date.now()-Date.parse(latest.meta.predictions_updated)>4*3600000)warnings.push('Predictions are more than 4 hours old.');if(Date.now()-Date.parse(latest.meta.stats_updated)>30*3600000)warnings.push('Statistics are more than 30 hours old.');if(Date.now()-Date.parse(latest.meta.injuries_updated)>4*3600000)warnings.push('Injury report is more than 4 hours old.');$('notice').textContent=warnings.join(' ');if(latest.repository)$('train').href=`https://github.com/${latest.repository}/actions/workflows/update.yml`;
 if(!latest.week){data=latest;selectedWeek=null;render();navState();return;}
 await selectWeek(wasCurrent||!latest.weeks.some(w=>weekKey(w)===selectedWeek)?weekKey(latest):selectedWeek);
 }catch(e){if(id===requestId)$('notice').textContent='Could not load projections. Run the GitHub workflow (Daily) to publish the first dataset, or check your internet connection.';}
}
restore();wireSearch('a');wireSearch('b');for(const id of ['format','pos'])$(id).addEventListener('change',()=>{if(data)render();});$('filter').addEventListener('input',()=>{boardLimit=5;if(data)rankings()});$('board-more').addEventListener('click',()=>{boardLimit=boardLimit===5?100:5;if(data)rankings()});$('week-prev').addEventListener('click',()=>shiftWeek(-1));$('week-next').addEventListener('click',()=>shiftWeek(1));$('week-current').addEventListener('click',()=>{if(latest?.week)selectWeek(weekKey(latest));});$('reload').addEventListener('click',load);load();setInterval(load,5*60*1000);
