export const colors = ['#245c9a', '#ac542d', '#257367', '#73558f'];
const tau = Math.PI * 2;
const clip = (value, low, high) => Math.min(high, Math.max(low, value));

function surface(canvas) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return {ctx, w, h};
}

function path(ctx, points, stroke, width = 1, fill = null) {
  ctx.beginPath();
  ctx.moveTo(...points[0]);
  for (const point of points.slice(1)) ctx.lineTo(...point);
  if (fill) { ctx.closePath(); ctx.fillStyle = fill; ctx.fill(); }
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = width; ctx.stroke(); }
}

function dot(ctx, p, radius, fill, stroke = null) {
  ctx.beginPath();
  ctx.arc(...p, radius, 0, tau);
  ctx.fillStyle = fill; ctx.fill();
  if (stroke) { ctx.strokeStyle = stroke; ctx.lineWidth = 1; ctx.stroke(); }
}

// Return the index immediately after the last recorded event at this time.
export function upperBound(rows, time) {
  let lo = 0, hi = rows.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (rows[mid][0] <= time) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

export function tileCenter(arena, tile) {
  const [x, y] = arena.tile0_center_xy_m;
  return [x + Math.floor(tile / arena.side) * arena.tile_spacing_m,
          y + (tile % arena.side) * arena.tile_spacing_m, 0];
}

function poseAt(run, arena, lane, time, frame) {
  if (run.flight) {
    const series = run.flight.agents[lane];
    const sample = clip((time - run.flight.t0_s) / run.flight.dt_s, 0, series.length - 1);
    const i = Math.floor(sample), a = series[i], b = series[Math.min(i + 1, series.length - 1)];
    const f = sample - i;
    const pos = a.slice(0, 3).map((v, k) => v + f * (b[k] - v));
    const sign = a.slice(3).reduce((sum, v, k) => sum + v * b[k + 3], 0) < 0 ? -1 : 1;
    const q = a.slice(3).map((v, k) => v + f * (sign * b[k + 3] - v));
    const length = Math.hypot(...q);
    return {pos, q: q.map(v => v / length)};
  }
  const [t0, rows] = run.decisions[frame];
  const [t1, next] = run.decisions[Math.min(frame + 1, run.decisions.length - 1)];
  const a = tileCenter(arena, rows[lane][0]), b = tileCenter(arena, next[lane][0]);
  const f = t1 === t0 ? 0 : (time - t0) / (t1 - t0);
  const angle = rows[lane][2] * Math.PI / 2;
  return {pos: a.map((v, k) => v + f * (b[k] - v)), q: [Math.cos(angle / 2), 0, 0, Math.sin(angle / 2)]};
}

// Orthographic projection, fitted to the field and launch pads at any orbit angle.
function cameraProjection(arena, yaw, pitch, w, h, flight) {
  const c = Math.cos(yaw), s = Math.sin(yaw), tilt = Math.sin(pitch), up = Math.cos(pitch);
  const raw = ([x, y, z]) => [(x*c - y*s), (x*s + y*c)*tilt - z*up];
  const half = arena.tile_spacing_m / 2;
  const low = tileCenter(arena, 0), high = tileCenter(arena, arena.side ** 2 - 1);
  const corners = [...(arena.pads_enu_m || [])];
  for (const x of [low[0]-half, high[0]+half])
    for (const y of [low[1]-half, high[1]+half])
      for (const z of [0, flight ? 5 : 0]) corners.push([x,y,z]);
  const points = corners.map(raw), xs = points.map(p => p[0]), ys = points.map(p => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const scale = Math.min((w-46)/(x1-x0), (h-76)/(y1-y0));
  return {scale, project(p) {
    const [x,y] = raw(p);
    return [w/2 + (x-(x0+x1)/2)*scale, h/2 - 3 + (y-(y0+y1)/2)*scale];
  }};
}

function aircraft(ctx, project, pose, size, lane, isFlight) {
  const [w, x, y, z] = pose.q;
  const body = (right, forward) => project([
    pose.pos[0] + size*((1-2*(y*y+z*z))*right + 2*(x*y-z*w)*forward),
    pose.pos[1] + size*(2*(x*y+z*w)*right + (1-2*(x*x+z*z))*forward),
    pose.pos[2] + size*(2*(x*z-y*w)*right + 2*(y*z+x*w)*forward)]);
  const center = project(pose.pos), color = colors[lane];
  if (isFlight) {
    path(ctx, [project([pose.pos[0],pose.pos[1],0]),center], '#8797a4', 1);
    for (const a of [-1,1]) for (const b of [-1,1]) {
      path(ctx,[center,body(a,b)],color,2.3);
      const ring = [];
      for (let i=0;i<=16;i++) ring.push(body(a+.53*Math.cos(i*tau/16), b+.53*Math.sin(i*tau/16)));
      path(ctx,ring,color,1,'#ffffff');
    }
    dot(ctx,center,3,color);
  } else {
    path(ctx,[body(1.5,0),body(-1,1),body(-1,-1)],'white',1.2,color);
  }
  ctx.font = '600 11px system-ui'; ctx.textAlign = 'center';
  const label = [center[0]+12, center[1]-12];
  dot(ctx,label,8.5,color,'white'); ctx.fillStyle='white';ctx.fillText(String(lane+1),label[0],label[1]+3.8);
}

export function prepareScene(run, arena) {
  const firstSeen = new Float64Array(arena.side ** 2).fill(Infinity);
  for (const [t,,tile] of run.observations) firstSeen[tile] = Math.min(t, firstSeen[tile]);
  const half = arena.tile_spacing_m/2;
  const blue = new Set(arena.blue_tile_ids);
  const tiles = Array.from(firstSeen,(start,id) => {
    const [x,y] = tileCenter(arena,id);
    return {start, blue:blue.has(id), corners:[[x-half,y-half,0],[x+half,y-half,0],[x+half,y+half,0],[x-half,y+half,0]]};
  });
  return {tiles};
}

export function drawArena(canvas, run, arena, scene, time, frame, yaw, pitch) {
  const {ctx,w,h} = surface(canvas);
  const {project,scale} = cameraProjection(arena,yaw,pitch,w,h,!!run.flight);
  ctx.lineJoin='round';
  for (const tile of scene.tiles) {
    path(ctx,tile.corners.map(project),'#f7f9fa',.65,time < tile.start ? '#e2e9e9' : tile.blue ? '#b8d3e5' : '#e7cc9e');
  }
  for (const [x,y,u,v] of arena.screens_xyxy_m) path(ctx,[[x,y,0],[u,v,0]].map(project),'#435666',2.5);
  for (const pad of arena.pads_enu_m || []) {
    const ring = Array.from({length:25},(_,i)=>project([pad[0]+.9*Math.cos(i*tau/24),pad[1]+.9*Math.sin(i*tau/24),0]));
    path(ctx,ring,'#96a6ad',1,'#e0e7e9');
  }
  const poses = run.agents.map((_,lane)=>poseAt(run,arena,lane,time,frame));
  for (const [lane,pose] of poses.entries()) {
    const trail=[];
    if (run.flight) {
      const series=run.flight.agents[lane];
      const last=Math.min(series.length-1,Math.floor(time/run.flight.dt_s));
      for (let i=Math.max(0,last-180);i<=last;i+=3) trail.push(project(series[i]));
    } else {
      for(let i=Math.max(0,frame-14);i<=frame;i++) trail.push(project(tileCenter(arena,run.decisions[i][1][lane][0])));
    }
    trail.push(project(pose.pos));
    path(ctx,trail,colors[lane],1.8);
  }
  poses.map((pose,lane)=>({pose,lane})).sort((a,b)=>project(a.pose.pos)[1]-project(b.pose.pos)[1]).forEach(({pose,lane})=>{
    aircraft(ctx,project,pose,clip(6/scale,.42,1.8),lane,!!run.flight);
  });
  ctx.fillStyle='#4b5f6c';ctx.textAlign='left';ctx.font='12px system-ui';
  ctx.fillText(run.flight ? '3D flight paths' : 'Interpolated grid positions',13,22);
  const bar = run.flight ? 5 : 10;
  path(ctx,[[15,h-17],[15+bar*scale,h-17]],'#526977',2);
  ctx.fillText(bar+' m',15,h-23);
}

export function drawNetwork(canvas, comm, time, count, silent) {
  const {ctx,w,h} = surface(canvas);
  const coords=[[w*.25,h*.22],[w*.75,h*.22],[w*.25,h*.78],[w*.75,h*.78]];
  const split = time>=comm.partition_s[0] && time<comm.partition_s[1];
  for (const [a,b] of comm.edges) {
    const blocked = split && (a<=comm.split_after_id)!==(b<=comm.split_after_id);
    ctx.setLineDash((blocked || silent) ? [4,4] : []);
    path(ctx,[coords[a-1],coords[b-1]],silent ? '#c4cdd1' : blocked ? '#ac7443' : '#a3b6c1',1.6);
  }
  ctx.setLineDash([]);
  // Mark recorded arrivals near the receiver; the pulse is a display window, not a transit-time estimate.
  for (let i=count-1;i>=0 && time-comm.deliveries[i][0]<.65;i--) {
    const [t,,from,to]=comm.deliveries[i], a=coords[from-1], b=coords[to-1];
    const dx=b[0]-a[0],dy=b[1]-a[1],d=Math.hypot(dx,dy), ux=dx/d,uy=dy/d;
    ctx.globalAlpha=1-(time-t)/.8;
    const end=[b[0]-ux*14,b[1]-uy*14], start=[a[0]+ux*14,a[1]+uy*14];
    path(ctx,[start,end],colors[from-1],2.5);
    path(ctx,[end,[end[0]-8*ux+4*uy,end[1]-8*uy-4*ux],[end[0]-8*ux-4*uy,end[1]-8*uy+4*ux]],null,0,colors[from-1]);
  }
  ctx.globalAlpha=1;ctx.textAlign='center';ctx.font='bold 12px system-ui';
  coords.forEach((p,i)=>{dot(ctx,p,10.5,colors[i]);ctx.fillStyle='white';ctx.fillText(String(i+1),p[0],p[1]+4)});
}
