import * as T from './city/three-viewer.js';

export function addCity(scene, map) {
  const block = new T.BoxGeometry(1, 1, 1);
  const wall = new T.MeshLambertMaterial({ color: 0xd2d4d5 });
  const ground = new T.Mesh(block, new T.MeshLambertMaterial({ color: 0xe6e7e6 }));
  ground.scale.set(map.size, 3, map.size);
  ground.position.set(map.size / 2, -1.5, -map.size / 2);
  scene.add(ground);
  for (const [low, high] of map.boxes) {
    const building = new T.Mesh(block, wall);
    building.scale.set(high[0] - low[0], high[2] - low[2], high[1] - low[1]);
    building.position.set((low[0] + high[0]) / 2, (low[2] + high[2]) / 2, -(low[1] + high[1]) / 2);
    scene.add(building);
  }
}

// Cells are stored in first-observation order. A draw range recovers any
// recorded instant, including when the reader seeks backward.
export function coverageLayer(map, order) {
  const vertices = [];
  const side = map.size / map.cellSize;
  const half = map.cellSize * 0.45;
  for (const id of order) {
    const x = (id % side + 0.5) * map.cellSize;
    const z = -(Math.floor(id / side) + 0.5) * map.cellSize;
    const y = map.heights[id] + 0.24;
    vertices.push(x-half,y,z-half, x-half,y,z+half, x+half,y,z-half,
                  x+half,y,z-half, x-half,y,z+half, x+half,y,z+half);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
  geometry.setDrawRange(0, 0);
  return new T.Mesh(geometry, new T.MeshBasicMaterial({ color: 0x8db3aa }));
}

const segments = 36;
const direction = new T.Vector3();
const orientation = new T.Quaternion();
const nextOrientation = new T.Quaternion();

export function createViewCone(scene, fov, size) {
  // Rotate the camera rays in ENU, then intersect them with the ground plane.
  const slope = Math.tan(fov * Math.PI / 360);
  const rays = Array.from({length: segments}, (_, i) => {
    const angle = 2 * Math.PI * i / segments;
    return new T.Vector3(Math.cos(angle) * slope, Math.sin(angle) * slope, -1);
  });
  const rim = rays.map(() => new T.Vector3());
  const surface = new T.BufferGeometry();
  const outline = new T.BufferGeometry();
  const faces = new T.Float32BufferAttribute(new Float32Array(segments * 9), 3);
  const edges = new T.Float32BufferAttribute(new Float32Array((segments + 4) * 6), 3);
  surface.setAttribute('position', faces);
  outline.setAttribute('position', edges);
  const clippingPlanes = [
    new T.Plane(new T.Vector3(1,0,0), 0), new T.Plane(new T.Vector3(-1,0,0), size),
    new T.Plane(new T.Vector3(0,0,-1), 0), new T.Plane(new T.Vector3(0,0,1), size)
  ];
  const style = { color: 0x387fb0, transparent: true, depthWrite: false, clippingPlanes };
  const shell = new T.Mesh(surface, new T.MeshBasicMaterial({...style, opacity: 0.045, side: T.DoubleSide}));
  const lines = new T.LineSegments(outline, new T.LineBasicMaterial({...style, opacity: 0.45}));
  shell.frustumCulled = lines.frustumCulled = false;
  lines.renderOrder = 1;
  scene.add(shell, lines);
  return function update(origin, from, to, fraction) {
    shell.visible = lines.visible = origin.y > 1;
    if (!shell.visible) return;
    orientation.fromArray(from).normalize().slerp(nextOrientation.fromArray(to).normalize(), fraction);
    for (let i = 0; i < segments; i++) {
      direction.copy(rays[i]).applyQuaternion(orientation);
      const distance = (origin.y - 0.4) / -direction.z;
      rim[i].set(origin.x + distance * direction.x, 0.4, origin.z - distance * direction.y);
    }
    let e = 0;
    for (let i = 0; i < segments; i++) {
      const a = rim[i], b = rim[(i + 1) % segments];
      faces.setXYZ(i * 3, origin.x, origin.y, origin.z);
      faces.setXYZ(i * 3 + 1, a.x, a.y, a.z);
      faces.setXYZ(i * 3 + 2, b.x, b.y, b.z);
      edges.setXYZ(e++, a.x, a.y, a.z);
      edges.setXYZ(e++, b.x, b.y, b.z);
      if (i % (segments / 4) === 0) {
        edges.setXYZ(e++, origin.x, origin.y, origin.z);
        edges.setXYZ(e++, a.x, a.y, a.z);
      }
    }
    faces.needsUpdate = edges.needsUpdate = true;
  };
}
