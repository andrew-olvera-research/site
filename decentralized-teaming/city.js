import * as T from './city/three-viewer.js';
import {addCity, cellCenter, coverageLayer, createViewCone} from './city-scene.js';
import {createOverlay} from './city-overlay.js';

const get = id => document.getElementById(id);
const stage = get('city-stage');
const play = get('play');
const slider = get('time');
const planner = get('planner');
const field = get('camera-field');
const scene = new T.Scene();
scene.background = new T.Color(0xf4f7f9);
const camera = new T.OrthographicCamera(-800, 800, 800, -800, 1, 6000);
const recordings = new Map();
const aircraft = [];
const point = new T.Vector3();
const labels = document.createElement('canvas');
labels.setAttribute('aria-hidden', 'true');
const overlay = createOverlay(labels, camera);
let renderer, orbit, cone, run, index = 0, overhead = false;
let time = Number(slider.value), tick = null, last = null;
const end = () => run.frames.at(-1).t;

function render() {
  if (!run) return;
  renderer.render(scene, camera);
  overlay.draw(run.frames, index, aircraft, run.reports.slice(0, run.frames[index].reports),
    field.selectedIndex - 1);
}

function place(v, target) { return target.set(v[0], v[2], -v[1]); }

function draw() {
  const {frames, coverage} = run;
  // Positions interpolate between samples. Evidence changes only at a recorded frame.
  while (index && frames[index].t > time) index--;
  while (index + 1 < frames.length && frames[index + 1].t <= time) index++;
  const a = frames[index], b = frames[index + 1] || a;
  const f = b.t > a.t ? (time - a.t) / (b.t - a.t) : 0;
  coverage.geometry.setDrawRange(0, a.seen * 6);
  aircraft.forEach((p, i) => place(a.positions[i], p).lerp(place(b.positions[i], point), f));
  const i = field.selectedIndex - 1;
  cone(aircraft[i], a.attitudes[i], b.attitudes[i], f);
  render();
  slider.value = time;
  get('clock').value = time.toFixed(1) + ' / ' + end() + ' s';
  get('seen').value = a.seen.toLocaleString('en-US');
  get('received').value = a.received.toLocaleString('en-US');
  get('pending').value = (a.seen - a.received).toLocaleString('en-US');
  get('reports').value = a.reports + ' / ' + run.reports.length;
  get('landed').value = a.landed + ' / ' + aircraft.length;
}

function pause() {
  cancelAnimationFrame(tick);
  tick = last = null;
  play.textContent = run && time >= end() ? 'Replay' : 'Play';
}

function seek(t) {
  time = Math.min(t, end());
  pause();
  draw();
}

function advance(now) {
  time = Math.min(end(), time + (now - (last ?? now)) / 1000 * Number(get('speed').value));
  last = now;
  draw();
  if (time >= end()) pause();
  else tick = requestAnimationFrame(advance);
}

function select() {
  if (run) run.coverage.visible = false;
  run = recordings.get(planner.value);
  run.coverage.visible = true;
  index = 0;
  slider.max = end();
  const {frames, reports} = run;
  const gap = a => a.seen - a.received;
  const peak = frames.reduce((best, a) => gap(a) > gap(best) ? a : best);
  const moments = document.querySelector('.moments');
  moments.replaceChildren();
  for (const [label, t] of [
    ['First report', frames.find(a => a.reports).t],
    ['Largest gap', peak.t],
    ['All reports', frames.find(a => a.reports === reports.length).t],
    ['Full map', frames.find(a => a.received === run.total).t],
    ['Landed', end()]
  ]) {
    const button = document.createElement('button');
    button.textContent = label + ' · ' + t + ' s';
    button.onclick = () => seek(t);
    moments.append(button);
  }
  seek(time);
}

function resize() {
  const w = stage.clientWidth, h = stage.clientHeight;
  renderer.setSize(w, h, false);
  overlay.resize(w, h, renderer.getPixelRatio());
  const half = overhead ? Math.max(535, 535*h/w) : Math.max(523, 715*h/w);
  Object.assign(camera, {left: -half*w/h, right: half*w/h, top: half, bottom: -half});
  camera.updateProjectionMatrix();
  render();
}

function home(mapView) {
  overhead = mapView;
  get('overhead').setAttribute('aria-pressed', overhead);
  get('oblique').setAttribute('aria-pressed', !overhead);
  get('gesture').textContent = overhead ? 'Drag to pan · Scroll to zoom' :
    'Drag to rotate · Shift-drag to pan · Scroll to zoom';
  // OrbitControls maps mouse rotate/pan to 0/2 and one-finger rotate/pan to 0/1.
  orbit.mouseButtons.LEFT = overhead ? 2 : 0;
  orbit.touches.ONE = overhead ? 1 : 0;
  orbit.enableRotate = !overhead;
  orbit.minPolarAngle = overhead ? 0 : .08;
  orbit.target.set(500, overhead ? 0 : 136, -500);
  orbit.cursor.copy(orbit.target);
  if (overhead) camera.position.set(500, 2000, -499.99);
  else camera.position.set(1190, 1285, 1030);
  camera.zoom = 1;
  orbit.update();
  resize();
}

async function recording(key) {
  const response = await fetch('./city/' + key + '.json');
  if (!response.ok) throw Error('Recording unavailable');
  return response.json();
}

async function initialize() {
  renderer = new T.WebGLRenderer({antialias: true});
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.localClippingEnabled = true;
  renderer.shadowMap.enabled = true;
  // City blocks are static. One shadow pass covers the entire recording.
  renderer.shadowMap.autoUpdate = false;
  renderer.shadowMap.needsUpdate = true;
  const [map, nbvp, mmpf, reports] = await Promise.all(
    ['geometry', 'nbvp', 'mmpf', 'reports'].map(recording)
  );
  addCity(scene, map);
  for (const [key, data] of Object.entries({nbvp, mmpf})) {
    const layer = coverageLayer(map, data.cellOrder);
    layer.visible = false;
    scene.add(layer);
    recordings.set(key, {
      frames: data.frames, coverage: layer, total: data.cellOrder.length,
      reports: reports[key].map(({cell, t}) => ({position: cellCenter(map, cell), t}))
    });
  }
  scene.add(new T.HemisphereLight(0xffffff, 0x9db3c6, 1.7));
  const sun = new T.DirectionalLight(0xffffff, 2.35);
  sun.position.set(-80, 1200, 150);
  sun.target.position.set(500, 0, -500);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.intensity = .55;
  sun.shadow.bias = -.0005;
  Object.assign(sun.shadow.camera, {left: -740, right: 740, top: 740, bottom: -740, far: 2400});
  sun.shadow.camera.updateProjectionMatrix();
  scene.add(sun, sun.target);
  cone = createViewCone(scene, map.fov, map.size);
  for (let i = 0; i < nbvp.frames[0].positions.length; i++) {
    aircraft.push(new T.Vector3());
    field.add(new Option('Drone ' + (i + 1), i + 1));
  }
  const canvas = renderer.domElement;
  canvas.setAttribute('aria-label', 'Simulated drone positions, observed cells and survivor reports');
  orbit = new T.OrbitControls(camera, canvas);
  orbit.rotateSpeed = .45;
  orbit.maxPolarAngle = Math.PI * .45;
  orbit.maxTargetRadius = 700;
  orbit.minZoom = .65;
  orbit.maxZoom = 6;
  orbit.addEventListener('change', render);
  planner.onchange = select;
  field.onchange = draw;
  play.onclick = () => {
    if (tick !== null) return pause();
    if (time >= end()) time = 0;
    play.textContent = 'Pause';
    tick = requestAnimationFrame(advance);
  };
  slider.oninput = () => seek(Number(slider.value));
  get('reset').onclick = () => home(overhead);
  get('oblique').onclick = () => home(false);
  get('overhead').onclick = () => home(true);
  document.addEventListener('visibilitychange', () => { if (document.hidden) pause(); });
  stage.append(canvas, labels);
  home(false);
  select();
  get('city-poster').hidden = true;
  get('city-settings').hidden = get('city-controls').hidden = false;
  new ResizeObserver(resize).observe(stage);
}

initialize().catch(() => {
  pause();
  renderer?.domElement.remove();
  labels.remove();
  get('city-poster').hidden = false;
  get('city-settings').hidden = get('city-controls').hidden = true;
  get('city-status').append(' Still frame at 285 simulated seconds. Interactive replay unavailable.');
});
