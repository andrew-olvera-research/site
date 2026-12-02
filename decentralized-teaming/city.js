import * as T from './city/three-viewer.js';

import {addCity, coverageLayer, createViewCone} from './city-scene.js';

const stage = document.querySelector('#city-stage');
const poster = stage.querySelector('img');
const bar = document.querySelector('#city-controls');
const play = document.querySelector('#play');
const slider = document.querySelector('#time');
const planner = document.querySelector('#planner');
const status = document.querySelector('#city-status');
const scene = new T.Scene();
scene.background = new T.Color(0xfafafa);
const camera = new T.OrthographicCamera(-800,800,800,-800,1,6000);
let renderer, orbit, frames, coverage, time = 180, tick = null, last = null;
const recordings = new Map();
const markers = [];
const point = new T.Vector3();

function place(v, target) { return target.set(v[0],v[2],-v[1]); }
function pause() {
  cancelAnimationFrame(tick);
  tick = last = null;
  play.textContent = frames && time >= frames.at(-1).t ? 'Replay' : 'Play';
}
function draw() {
  if (!frames) return;
  let lo = 0, hi = frames.length;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= time) lo = mid; else hi = mid;
  }
  const a = frames[lo], b = frames[Math.min(lo+1,frames.length-1)];
  const f = b.t > a.t ? (time-a.t)/(b.t-a.t) : 0;
  coverage.geometry.setDrawRange(0, a.seen * 6);
  markers.forEach(({dot,trail,cone},i) => {
    place(a.positions[i],dot.position).lerp(place(b.positions[i],point),f);
    cone(dot.position, a.attitudes[i], b.attitudes[i], f);
    const attr = trail.geometry.attributes.position;
    let n = 0;
    for (let j=Math.max(0,lo-24); j<=lo; j++) {
      place(frames[j].positions[i],point);
      attr.setXYZ(n++,point.x,point.y,point.z);
    }
    attr.setXYZ(n++,dot.position.x,dot.position.y,dot.position.z);
    attr.needsUpdate = true;
    trail.geometry.setDrawRange(0,n);
  });
  renderer.render(scene,camera);
  slider.value = time;
  document.querySelector('#clock').value = time.toFixed(1)+' / '+frames.at(-1).t+' s';
  document.querySelector('#seen').value = a.seen.toLocaleString()+' / 10,000';
  document.querySelector('#received').value = a.received.toLocaleString()+' / 10,000';
  document.querySelector('#reports').value = a.reports+' / 16';
  document.querySelector('#landed').value = a.landed+' / 10';
}

function advance(now) {
  const end = frames.at(-1).t;
  time = Math.min(end,time+Math.max(0,now-(last ?? now))/1000*Number(document.querySelector('#speed').value));
  last = now;
  draw();
  if (time >= end) pause(); else tick = requestAnimationFrame(advance);
}
function resize() {
  const w=stage.clientWidth,h=stage.clientHeight;
  renderer.setSize(w,h,false);
  const half=Math.max(620,830*h/w);
  Object.assign(camera,{left:-half*w/h,right:half*w/h,top:half,bottom:-half});
  camera.updateProjectionMatrix();
  draw();
}
function home() {
  camera.position.set(1320,1150,580);
  camera.zoom=1;
  orbit.target.set(500,70,-500);
  orbit.update();
  resize();
}
async function recording(key) {
  const response=await fetch('./city/'+key+'.json');
  if (!response.ok) throw Error('Recording unavailable');
  return response.json();
}
async function initialize() {
  renderer = new T.WebGLRenderer({antialias:true});
  renderer.setPixelRatio(Math.min(devicePixelRatio,2));
  renderer.localClippingEnabled = true;
  const [map,nbvp,mmpf] = await Promise.all([
    recording('geometry'),recording('nbvp'),recording('mmpf')
  ]);
  addCity(scene, map);
  for (const [key, run] of [['nbvp', nbvp], ['mmpf', mmpf]]) {
    const layer = coverageLayer(map, run.cellOrder);
    layer.visible = false;
    scene.add(layer);
    recordings.set(key, {frames: run.frames, coverage: layer});
  }
  scene.add(new T.HemisphereLight(0xffffff, 0xbbc0c3, 1.8));
  const sun = new T.DirectionalLight(0xffffff, 1.65);
  sun.position.set(-400, 950, 650);
  scene.add(sun);
  const sphere=new T.SphereGeometry(7,10,8);
  for (let i = 0; i < nbvp.frames[0].positions.length; i++) {
    const color = 0x234966;
    const dot=new T.Mesh(sphere,new T.MeshBasicMaterial({color}));
    const geom=new T.BufferGeometry();
    geom.setAttribute('position',new T.Float32BufferAttribute(new Float32Array(26*3),3));
    const trail=new T.Line(geom,new T.LineBasicMaterial({color}));
    trail.frustumCulled=false;
    scene.add(dot,trail);
    markers.push({dot, trail, cone: createViewCone(scene, map.fov, map.size)});
  }
  poster.hidden=true;
  stage.append(renderer.domElement);
  renderer.domElement.setAttribute('aria-label','Ten recorded aircraft tracks above the simulated city');
  orbit=new T.OrbitControls(camera,renderer.domElement);
  orbit.enablePan=false;
  orbit.maxPolarAngle=Math.PI*.48;
  orbit.minZoom=.6; orbit.maxZoom=5;
  orbit.addEventListener('change',draw);
  function select() {
    pause();
    if (coverage) coverage.visible = false;
    ({frames, coverage} = recordings.get(planner.value));
    coverage.visible = true;
    time = Math.min(time, frames.at(-1).t);
    slider.max=frames.at(-1).t;pause();draw();
  }
  planner.onchange=select;
  play.onclick=()=>{
    if(tick!==null) return pause();
    if(time>=frames.at(-1).t) time=0;
    play.textContent='Pause';tick=requestAnimationFrame(advance);
  };
  slider.oninput=()=>{time=Number(slider.value);pause();draw()};
  document.querySelector('#reset').onclick=home;
  document.addEventListener('visibilitychange',()=>{if(document.hidden)pause()});
  bar.hidden=false;
  select(); home(); new ResizeObserver(resize).observe(stage);
  status.append(' Drag to orbit or scroll to zoom.');
}
initialize().catch(()=>{
  pause();poster.hidden=false;renderer?.domElement.remove();bar.hidden=true;
  status.append(' Still frame from the next-best-view mission at 180 simulated seconds.');
});
