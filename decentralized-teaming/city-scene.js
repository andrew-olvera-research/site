import * as T from './city/three-viewer.js';

export function addCity(scene, map) {
  const block = new T.BoxGeometry(1, 1, 1);
  const wall = new T.MeshLambertMaterial({ color: 0xcbd7de });
  const ground = new T.Mesh(block, new T.MeshLambertMaterial({ color: 0xd8dfe1 }));
  ground.receiveShadow = true;
  ground.scale.set(map.size, 6, map.size);
  ground.position.set(map.size / 2, -3, -map.size / 2);
  scene.add(ground);

  const grid = [], outlines = [];
  for (let p = 0; p <= map.size; p += 100) {
    grid.push(p,0.5,0, p,0.5,-map.size, 0,0.5,-p, map.size,0.5,-p);
  }
  for (const [low, high] of map.boxes) {
    const building = new T.Mesh(block, wall);
    building.castShadow = true;
    building.scale.set(high[0] - low[0], high[2] - low[2], high[1] - low[1]);
    building.position.set((low[0] + high[0]) / 2, (low[2] + high[2]) / 2, -(low[1] + high[1]) / 2);
    scene.add(building);
    const [x, n] = low, [X, N, h] = high;
    const y = h + 0.5;
    outlines.push(x,y,-n, X,y,-n, X,y,-n, X,y,-N, X,y,-N, x,y,-N, x,y,-N, x,y,-n);
  }
  for (const [vertices, opacity] of [[grid, .26], [outlines, .5]]) {
    const geometry = new T.BufferGeometry();
    geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
    scene.add(new T.LineSegments(geometry, new T.LineBasicMaterial({
      color: 0x395268, transparent: true, opacity
    })));
  }
}

export function cellCenter(map, id) {
  const side = map.size / map.cellSize;
  return new T.Vector3((id % side + .5) * map.cellSize, map.heights[id],
    -(Math.floor(id / side) + .5) * map.cellSize);
}

// Cells are stored in first-observation order. A draw range recovers any
// recorded instant, including when the reader seeks backward.
export function coverageLayer(map, order) {
  const vertices = [];
  const half = map.cellSize / 2;
  for (const id of order) {
    const {x, y: height, z} = cellCenter(map, id);
    const y = height + 0.24;
    vertices.push(x-half,y,z-half, x-half,y,z+half, x+half,y,z-half,
                  x+half,y,z-half, x-half,y,z+half, x+half,y,z+half);
  }
  const geometry = new T.BufferGeometry();
  geometry.setAttribute('position', new T.Float32BufferAttribute(vertices, 3));
  geometry.computeVertexNormals();
  geometry.setDrawRange(0, 0);
  const layer = new T.Mesh(geometry, new T.MeshLambertMaterial({ color: 0x75bfb3 }));
  layer.receiveShadow = true;
  return layer;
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
    shell.visible = lines.visible = !!origin && origin.y > 1;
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
