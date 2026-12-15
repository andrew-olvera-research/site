import {Vector3} from './city/three-viewer.js';

// Keep symbols legible at any zoom and show reports even behind tall buildings.
export function createOverlay(canvas, camera) {
  const ctx = canvas.getContext('2d');
  const projected = new Vector3();
  let width, height;
  function resize(w, h, ratio) {
    width = w;
    height = h;
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  }
  function project(x, y, z) {
    projected.set(x, y, z).project(camera);
    projected.x = (1 + projected.x) * width / 2;
    projected.y = (1 - projected.y) * height / 2;
    return projected;
  }
  function dot(x, y, radius, fill, border, stroke = 1.5) {
    ctx.beginPath();
    ctx.arc(x, y, radius, 0, Math.PI * 2);
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.strokeStyle = border;
    ctx.lineWidth = stroke;
    ctx.stroke();
  }
  function draw(frames, index, aircraft, reports, selected) {
    ctx.clearRect(0, 0, width, height);
    const small = width < 520;
    const radius = small ? 6 : 9;
    const points = aircraft.map(({x, y, z}, i) => {
      const point = project(x, y, z).clone();
      const base = project(x, 0, z);
      if (point.distanceTo(base) > 6) {
        ctx.strokeStyle = '#194b7e88';
        ctx.lineWidth = 1;
        ctx.setLineDash([2, 3]);
        ctx.beginPath();
        ctx.moveTo(base.x, base.y);
        ctx.lineTo(point.x, point.y);
        ctx.stroke();
        ctx.setLineDash([]);
        dot(base.x, base.y, 2, '#24537a', 'white', 1);
      }
      ctx.beginPath();
      for (let j = Math.max(0, index - 24); j <= index; j++) {
        const [east, north, up] = frames[j].positions[i];
        const p = project(east, up, -north);
        ctx.lineTo(p.x, p.y);
      }
      ctx.lineTo(point.x, point.y);
      ctx.strokeStyle = '#155694ba';
      ctx.lineWidth = i === selected ? 3 : 1.6;
      ctx.stroke();
      return point;
    });
    const latest = reports.at(-1);
    for (const report of reports) {
      const {x, y, z} = report.position;
      const p = project(x, y, z);
      if (report === latest) dot(p.x, p.y, small ? 6 : 10, '#ffead466', '#c74609');
      dot(p.x, p.y, small ? 3 : 5, '#d45210', '#fff', 2);
    }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.font = small ? 'bold 8px Inter' : '600 10px Inter';
    points.forEach(({x, y}, i) => {
      // Closely spaced aircraft share a launch area. Omit overlapping labels.
      const crowded = points.some((p, j) => i !== j && Math.hypot(x-p.x, y-p.y) < 2*radius);
      if (selected === i) dot(x, y, radius + 3, '#fff', '#165fba');
      if (crowded && selected !== i) {
        dot(x, y, 3, '#114777', '#fff', 1);
      } else {
        dot(x, y, radius, '#103f70', '#fff');
        ctx.fillStyle = 'white';
        ctx.fillText(i + 1, x, y + .5);
      }
    });

    const {x, y} = project(0, 0, 0);
    const north = project(0, 0, -1);
    const angle = Math.atan2(north.y - y, north.x - x);
    ctx.save();
    ctx.translate(36, 38);
    ctx.fillStyle = '#274460';
    ctx.font = '600 11px Inter';
    ctx.fillText('N', 21 * Math.cos(angle), 21 * Math.sin(angle));
    ctx.rotate(angle);
    ctx.beginPath();
    ctx.moveTo(13, 0);
    ctx.lineTo(-8, -5);
    ctx.lineTo(-4, 0);
    ctx.lineTo(-8, 5);
    ctx.fill();
    ctx.restore();

    if (latest && width >= 650) {
      const {x, z} = latest.position;
      ctx.textAlign = 'right';
      ctx.fillStyle = '#a33e0d';
      ctx.font = '600 12px Inter';
      ctx.fillText('Latest report  ·  ' + latest.t + ' s', width - 20, 25);
      ctx.fillStyle = '#374d5f';
      ctx.font = '12px Inter';
      ctx.fillText(x + ' m E  /  ' + -z + ' m N', width - 20, 44);
    }
  }
  return {draw, resize};
}
