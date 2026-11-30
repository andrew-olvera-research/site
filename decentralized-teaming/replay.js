import {colors, drawArena, drawNetwork, prepareScene, upperBound} from './scene.js';

const byId = id => document.getElementById(id);
const arenaCanvas = byId('arena'), networkCanvas = byId('network');
const [kind, planner, condition, seed] = ['kind','planner','condition','seed'].map(byId);
const slider = byId('time'), play = byId('play'), status = byId('status');
const plannerNames = {'distance-novelty':'Distance and novelty','nearest-unseen':'Nearest unseen tile',
  'mmpf':'Potential field','nbvp':'Next best view'};
const conditionNames = {'shared-512000':'Shared · 512 kb/s','shared-64000':'Shared · 64 kb/s',
  'shared-8000':'Shared · 8 kb/s','evidence-only-512000':'Voting evidence only','isolated-512000':'Radios silent'};
const conditionKey = r => r.condition+'-'+r.bitrate_bps;
const inventory = colors.map((color,i)=>{
  const row = document.createElement('li');
  row.style.setProperty('--agent',color);
  row.innerHTML = '<span class="agent-id">A'+(i+1)+'</span><span class="track"><i></i></span><span class="known">0</span><small class="vote"></small>';
  byId('inventories').append(row);
  return {bar:row.querySelector('i'),count:row.querySelector('.known'),vote:row.querySelector('.vote')};
});
let catalog = [], selected, run, arena, scene, controller;
let time = 76, playing = false, raf = 0, lastTimestamp = null;
const defaultYaw = -.67, defaultPitch = .57;
let yaw = defaultYaw, pitch = defaultPitch;

function setOptions(select, choices) {
  const previous = select.value;
  select.replaceChildren(...choices.map(([value,label]) => new Option(label,value)));
  if (choices.some(([value])=>value===previous)) select.value=previous;
}

function configure() {
  const records = catalog.filter(row=>row.kind===kind.value);
  setOptions(planner,Object.entries(plannerNames).filter(([id])=>records.some(r=>r.planner===id)));
  const plans = records.filter(r=>r.planner===planner.value);
  setOptions(condition,Object.entries(conditionNames).filter(([id])=>plans.some(r=>conditionKey(r)===id)));
  const matches = plans.filter(r=>conditionKey(r)===condition.value);
  setOptions(seed,matches.map(row=>[String(row.field_seed),String(row.field_seed)]));
  return matches.find(row=>row.field_seed===Number(seed.value));
}

function render() {
  if (!run) return;
  const frame = Math.max(0,upperBound(run.decisions,time)-1);
  const comm = run.communications;
  const count = upperBound(comm.deliveries,time);
  const silent = selected.condition==='isolated';
  const split = time>=comm.partition_s[0] && time<comm.partition_s[1];
  drawArena(arenaCanvas,run,arena,scene,time,frame,yaw,pitch);
  drawNetwork(networkCanvas,comm,time,count,silent);
  byId('network-state').textContent = silent ? 'Radios silent' : split ? 'Network split' : 'Links open';
  byId('packet-count').textContent = count.toLocaleString()+' arrivals';
  byId('clock').textContent = time.toFixed(1)+' / '+selected.sim_s.toFixed(1)+' s';
  slider.value = time;
  slider.setAttribute('aria-valuetext',time.toFixed(1)+' simulated seconds');
  run.decisions[frame][1].forEach((row,i)=>{
    const known = row[3]+row[4];
    inventory[i].bar.style.width = (100*known/(arena.side**2))+'%';
    inventory[i].count.textContent = known;
    const vote = run.votes.find(v => v.member===run.agents[i] && v.time_s!==null && v.time_s<=time);
    inventory[i].vote.textContent = vote ? (vote.certified ? 'Certified ' : 'Voted ')+vote.vote+' at '+vote.time_s+' s' : '';
  });
}

function pause() {
  playing=false;
  cancelAnimationFrame(raf);
  play.textContent = run && time>=selected.sim_s ? 'Replay' : 'Play';
}

function advance(timestamp) {
  if (!playing) return;
  // Draw at most thirty frames a second while advancing on the actual playback clock.
  if (lastTimestamp === null) lastTimestamp = timestamp;
  if (timestamp-lastTimestamp>=1000/30) {
    time = Math.min(selected.sim_s,time+(timestamp-lastTimestamp)/1000*Number(byId('speed').value));
    lastTimestamp=timestamp;
    render();
  }
  if (time>=selected.sim_s) pause();
  else raf=requestAnimationFrame(advance);
}

function seek(nextTime) {
  if (!run) return;
  time=Math.max(0,Math.min(selected.sim_s,nextTime));
  pause(); render();
}

async function getJSON(path,signal) {
  const response = await fetch('data/'+path,{signal});
  if (!response.ok) throw new Error('Could not load '+path);
  return response.json();
}

async function loadRun(initial=false) {
  pause();
  controller?.abort();
  const request = new AbortController();
  controller=request;
  const record=configure();
  const previousKind=selected?.kind;
  run=null;
  play.disabled=slider.disabled=true;
  for(const canvas of [arenaCanvas,networkCanvas]) canvas.getContext('2d').clearRect(0,0,canvas.width,canvas.height);
  byId('network-state').textContent='Loading replay…';
  byId('packet-count').textContent='—';
  status.textContent='Loading the selected recording…';
  try {
    const [data,field]=await Promise.all([getJSON(record.file,request.signal),getJSON(record.arena,request.signal)]);
    if (request.signal.aborted) return;
    selected=record;run=data;arena=field;scene=prepareScene(run,arena);
    slider.max=record.sim_s;
    time=initial ? Math.min(76,record.sim_s) : previousKind===record.kind ? Math.min(time,record.sim_s) : 0;
    play.disabled=slider.disabled=false;
    const split=run.communications.partition_s;
    const caption = (record.kind==='flight' ? 'Recorded flight poses' : 'Grid positions with interpolated movement')+
      ' · '+(record.condition==='isolated' ? 'No peer packets' : 'Scheduled split '+split[0]+'–'+split[1]+' s');
    status.textContent = caption+' · '+(record.passed ? 'All checks passed.' :
      'Partition check missed ('+record.cross_partition_deliveries+' cross-split '+(record.cross_partition_deliveries===1?'arrival':'arrivals')+').');
    pause();render();
  } catch (error) {
    if (request.signal.aborted) return;
    status.textContent='The recording could not be loaded. Choose a configuration to try again.';
    byId('network-state').textContent='Recording unavailable';
  }
}

play.addEventListener('click',()=>{
  if (!run) return;
  if (playing) {pause();return}
  if (time>=selected.sim_s) time=0;
  lastTimestamp=null;render();playing=true;play.textContent='Pause';raf=requestAnimationFrame(advance);
});
slider.addEventListener('input',()=>seek(Number(slider.value)));
byId('start').onclick=()=>seek(0);
byId('split').onclick=()=>{if(run)seek(run.communications.partition_s[0])};
byId('end').onclick=()=>{if(run)seek(selected.sim_s)};
for (const select of [kind,planner,condition,seed]) select.onchange=()=>loadRun();
document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});

function rotate(dx,dy) {
  yaw+=dx;
  pitch=Math.min(Math.PI/2,Math.max(.18,pitch+dy));
  byId('camera').textContent=pitch===Math.PI/2 ? 'Oblique view' : 'Top view';
  render();
}
byId('reset-camera').onclick=()=>{yaw=defaultYaw;pitch=defaultPitch;rotate(0,0)};
byId('camera').onclick=()=>{pitch=pitch===Math.PI/2 ? defaultPitch : Math.PI/2;rotate(0,0)};
let drag;
arenaCanvas.addEventListener('pointerdown',event=>{
  drag=[event.clientX,event.clientY];
  arenaCanvas.setPointerCapture(event.pointerId);
});
arenaCanvas.addEventListener('pointermove',event=>{
  if(!drag)return;
  rotate((event.clientX-drag[0])*.008,(event.clientY-drag[1])*.007);
  drag=[event.clientX,event.clientY];
});
arenaCanvas.addEventListener('lostpointercapture',()=>{drag=null});
arenaCanvas.addEventListener('keydown',event=>{
  const deltas={ArrowLeft:[-.12,0],ArrowRight:[.12,0],ArrowUp:[0,.1],ArrowDown:[0,-.1]};
  if (deltas[event.key]) {event.preventDefault();rotate(...deltas[event.key])}
});
new ResizeObserver(()=>render()).observe(byId('replay'));
try {
  catalog=await getJSON('runs.json');
  await loadRun(true);
} catch {
  status.textContent='The replay index could not be loaded. Reload this page to try again.';
}
