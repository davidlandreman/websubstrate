import * as THREE from 'three';
import { MeshStandardNodeMaterial, WebGPURenderer } from 'three/webgpu';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  SURFACE_FIELD_CHANNELS,
  SubstrateSystem,
  applySnowEdgeTaper,
  type SubstrateVizMode,
  type SubstrateWeatherState,
} from '../lib';

const PRESETS: Record<string, SubstrateWeatherState> = {
  blizzard: {
    snowAmount: 0.85,
    snowThicknessMeters: 0.24,
    plowLevel: 1.0,
    wetness: 0.0,
    rainIntensity: 0.0,
    puddleAmount: 0.0,
    roadWear: 0.78,
  },
  rain: {
    snowAmount: 0.0,
    snowThicknessMeters: 0.0,
    plowLevel: 1.0,
    wetness: 0.92,
    rainIntensity: 0.85,
    puddleAmount: 0.82,
    roadWear: 0.85,
  },
  worn: {
    snowAmount: 0.0,
    snowThicknessMeters: 0.0,
    plowLevel: 1.0,
    wetness: 0.0,
    rainIntensity: 0.0,
    puddleAmount: 0.0,
    roadWear: 0.95,
  },
  slush: {
    snowAmount: 0.42,
    snowThicknessMeters: 0.14,
    plowLevel: 0.65,
    wetness: 0.78,
    rainIntensity: 0.25,
    puddleAmount: 0.68,
    roadWear: 0.82,
  },
};

function createSkyEnvTexture(): THREE.DataTexture {
  const w = 256;
  const h = 128;
  const data = new Float32Array(w * h * 4);
  const sunDir = new THREE.Vector3(22, 18, 16).normalize();
  const dir = new THREE.Vector3();
  for (let y = 0; y < h; y++) {
    const v = y / (h - 1);
    const elev = (0.5 - v) * Math.PI;
    const cosE = Math.cos(elev);
    const sinE = Math.sin(elev);
    for (let x = 0; x < w; x++) {
      const u = x / (w - 1);
      const az = (u - 0.5) * Math.PI * 2;
      dir.set(Math.sin(az) * cosE, sinE, Math.cos(az) * cosE);
      const idx = (y * w + x) * 4;
      const t = Math.max(0, sinE);
      // Deep crisp blue zenith + bright cloud bands + warm horizon + bright sun glare for puddles!
      const cloudWave = Math.max(0, Math.sin(az * 3.0 + t * 5.0) * Math.cos(az * 5.0 - t * 3.0));
      const cloud = elev > 0.04 ? Math.pow(cloudWave, 2.2) * (1 - t * 0.5) * 0.95 : 0;
      const sunDot = Math.max(0, dir.dot(sunDir));
      const sunDisk = Math.pow(sunDot, 48) * 5.5 + Math.pow(sunDot, 6) * 0.55;
      const r = elev > 0 ? 0.24 + 0.62 * Math.pow(1 - t, 1.5) + cloud + sunDisk * 1.05 : 0.14;
      const g = elev > 0 ? 0.44 + 0.48 * Math.pow(1 - t, 1.4) + cloud + sunDisk * 0.98 : 0.16;
      const b = elev > 0 ? 0.85 + 0.14 * Math.pow(1 - t, 1.2) + cloud + sunDisk * 0.85 : 0.20;
      data[idx + 0] = r * 1.45;
      data[idx + 1] = g * 1.45;
      data[idx + 2] = b * 1.45;
      data[idx + 3] = 1.0;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.FloatType);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.LinearSRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

async function initDemo(): Promise<void> {
  const canvas = document.getElementById('app-canvas') as HTMLCanvasElement;
  const renderer = new WebGPURenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;
  await renderer.init();

  const isWebGPU = Boolean((renderer.backend as { isWebGPUBackend?: boolean } | null)?.isWebGPUBackend);
  const badge = document.getElementById('backend-badge');
  if (badge) badge.textContent = isWebGPU ? 'WebGPU' : 'WebGL2';

  const scene = new THREE.Scene();
  scene.background = new THREE.Color('#9ec2e6');
  scene.fog = new THREE.Fog('#b5d1eb', 42, 130);
  scene.environment = createSkyEnvTexture();
  scene.environmentIntensity = 1.05;

  const camera = new THREE.PerspectiveCamera(44, window.innerWidth / window.innerHeight, 0.1, 300);
  camera.position.set(16.5, 10.5, 19.5);

  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0, 1.2, 0);
  controls.enableDamping = true;
  controls.maxPolarAngle = Math.PI * 0.48;
  controls.minDistance = 5;
  controls.maxDistance = 65;

  // Lighting (warm crisp low-elevation sun makes 3D snow drifts & plowed berms sculpt dramatically!)
  const sun = new THREE.DirectionalLight('#fff2dc', 2.8);
  sun.position.set(26, 17, 15);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  sun.shadow.camera.left = -28;
  sun.shadow.camera.right = 28;
  sun.shadow.camera.top = 28;
  sun.shadow.camera.bottom = -28;
  sun.shadow.bias = -0.0005;
  scene.add(sun);

  const hemi = new THREE.HemisphereLight('#b5d6ff', '#485463', 0.72);
  scene.add(hemi);

  // Initialize WebSubstrate with a 48m x 48m high-resolution WorldSurfaceField
  const substrate = new SubstrateSystem({
    field: { resolution: 512, minX: -24, minZ: -24, spanMeters: 48 },
    initialState: PRESETS.blizzard,
  });
  substrate.setSunDirection(sun.position.clone().normalize());

  // Stamp plowed driving lanes, dual tire-wear tracks, puddle basins & awning shelter into WorldSurfaceField!
  const roadPoints = Array.from({ length: 40 }, (_, i) => {
    const z = -22 + (44 * i) / 39;
    const x = Math.sin(z * 0.1) * 2.2;
    return { x, z };
  });
  const offsetLine = (pts: { x: number; z: number }[], off: number) =>
    pts.map((p, i) => {
      const prev = pts[Math.max(0, i - 1)];
      const next = pts[Math.min(pts.length - 1, i + 1)];
      const tx = next.x - prev.x;
      const tz = next.z - prev.z;
      const len = Math.hypot(tx, tz) || 1;
      const rx = -tz / len;
      const rz = tx / len;
      return { x: p.x + rx * off, z: p.z + rz * off };
    });

  // Plowed driving lanes (R channel) — creates crisp cleared lanes + puffy 3D snow berms at edges!
  substrate.surfaceField.stampPolyline(offsetLine(roadPoints, -1.85), 1.55, SURFACE_FIELD_CHANNELS.PLOWED, 0.96, 0.42);
  substrate.surfaceField.stampPolyline(offsetLine(roadPoints, 1.85), 1.55, SURFACE_FIELD_CHANNELS.PLOWED, 0.96, 0.42);

  // Dual wheel tire-wear tracks (G channel) inside both lanes
  for (const laneCenter of [-1.85, 1.85]) {
    substrate.surfaceField.stampPolyline(offsetLine(roadPoints, laneCenter - 0.65), 0.42, SURFACE_FIELD_CHANNELS.TIRE_WEAR, 0.95, 0.55);
    substrate.surfaceField.stampPolyline(offsetLine(roadPoints, laneCenter + 0.65), 0.42, SURFACE_FIELD_CHANNELS.TIRE_WEAR, 0.95, 0.55);
  }

  // Standing puddle drainage basins (B channel) near gutters & low spots
  substrate.surfaceField.stampCircle(-2.2, 4.5, 3.2, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.95, 0.5);
  substrate.surfaceField.stampCircle(2.6, -5.0, 3.6, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.9, 0.5);
  substrate.surfaceField.stampCircle(0.2, 10.2, 2.8, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.85, 0.45);
  substrate.surfaceField.stampCircle(-6.2, -1.5, 2.4, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.8, 0.45);

  // Sheltered dry/snow-free sidewalk patch right underneath the shopfront awning (A channel)
  substrate.surfaceField.stampPolygon(
    [
      { x: 6.2, z: -4.2 },
      { x: 9.2, z: -4.2 },
      { x: 9.2, z: 2.2 },
      { x: 6.2, z: 2.2 },
    ],
    SURFACE_FIELD_CHANNELS.SHELTER,
    1.0,
  );
  substrate.surfaceField.commit();

  // --- Diorama Scene Geometry (subdivided surfaces to showcase 3D Snow Deformation!) ---

  // 1. Subdivided meadow ground terrain (high vertex density -> rich 3D pillowy snow drifts!)
  const terrainGeo = new THREE.PlaneGeometry(46, 46, 128, 128);
  terrainGeo.rotateX(-Math.PI / 2);
  const terrainMat = new MeshStandardNodeMaterial({ color: '#5c7c48', roughness: 0.92, metalness: 0.0 });
  substrate.enhanceMaterial(terrainMat, { preset: 'terrain_turf', snowDisplacementScale: 0.88 });
  const terrain = new THREE.Mesh(terrainGeo, terrainMat);
  terrain.position.y = -0.09;
  terrain.receiveShadow = true;
  scene.add(terrain);

  // 2. Curved subdivided asphalt road ribbon (shows road wear, tire tracks, tar cracks, puddles, plowed lanes & 3D berms!)
  const roadWidth = 9.0;
  const roadSegsL = 120;
  const roadSegsW = 28;
  const roadPos: number[] = [];
  const roadNorm: number[] = [];
  const roadUv: number[] = [];
  const roadIdx: number[] = [];
  for (let i = 0; i <= roadSegsL; i++) {
    const t = i / roadSegsL;
    const z = -22 + 44 * t;
    const cx = Math.sin(z * 0.1) * 2.2;
    const dxdz = Math.cos(z * 0.1) * 0.22;
    const invLen = 1 / Math.hypot(dxdz, 1);
    const rx = invLen;
    const rz = -dxdz * invLen;
    for (let j = 0; j <= roadSegsW; j++) {
      const u = j / roadSegsW;
      const lat = (u - 0.5) * roadWidth;
      roadPos.push(cx + rx * lat, 0.05, z + rz * lat);
      roadNorm.push(0, 1, 0);
      roadUv.push(u * 2, t * 14);
    }
  }
  for (let i = 0; i < roadSegsL; i++) {
    for (let j = 0; j < roadSegsW; j++) {
      const a = i * (roadSegsW + 1) + j;
      const b = a + 1;
      const c = a + (roadSegsW + 1);
      const d = c + 1;
      roadIdx.push(a, c, b, b, c, d);
    }
  }
  const roadGeo = new THREE.BufferGeometry();
  roadGeo.setAttribute('position', new THREE.Float32BufferAttribute(roadPos, 3));
  roadGeo.setAttribute('normal', new THREE.Float32BufferAttribute(roadNorm, 3));
  roadGeo.setAttribute('uv', new THREE.Float32BufferAttribute(roadUv, 2));
  roadGeo.setIndex(roadIdx);
  const roadMat = new MeshStandardNodeMaterial({ color: '#3b4047', roughness: 0.86, metalness: 0.04 });
  substrate.enhanceMaterial(roadMat, { preset: 'asphalt_road', snowDisplacementScale: 1.05 });
  const roadMesh = new THREE.Mesh(roadGeo, roadMat);
  roadMesh.receiveShadow = true;
  scene.add(roadMesh);

  // 3. Curved raised concrete sidewalks flanking both sides of the road (edge-tapered 3D snow mounds!)
  const sidewalkMat = new MeshStandardNodeMaterial({ color: '#c4c2bc', roughness: 0.84, metalness: 0.02 });
  substrate.enhanceMaterial(sidewalkMat, {
    preset: 'concrete_sidewalk',
    snowDisplacementScale: 0.95,
    useEdgeTaper: true,
  });
  for (const side of [-1, 1]) {
    const swGeo = new THREE.BoxGeometry(3.4, 0.22, 44, 10, 1, 96);
    const pAttr = swGeo.getAttribute('position') as THREE.BufferAttribute;
    for (let k = 0; k < pAttr.count; k++) {
      const z = pAttr.getZ(k);
      const cx = Math.sin(z * 0.1) * 2.2;
      pAttr.setX(k, pAttr.getX(k) + cx + side * (roadWidth * 0.5 + 1.7));
      pAttr.setY(k, pAttr.getY(k) + 0.11);
    }
    swGeo.computeVertexNormals();
    applySnowEdgeTaper(swGeo, { taperDistanceMeters: 0.65, subdivideUpward: false });
    const sw = new THREE.Mesh(swGeo, sidewalkMat);
    sw.castShadow = true;
    sw.receiveShadow = true;
    scene.add(sw);
  }

  // 4. Brick townhouse + storefront awning (demonstrates snow on pitched roof, wet walls, and dry sheltered porch!)
  const wallMat = new MeshStandardNodeMaterial({ color: '#a85a46', roughness: 0.86, metalness: 0.02 });
  substrate.enhanceMaterial(wallMat, { preset: 'building_wall' });
  const house = new THREE.Mesh(new THREE.BoxGeometry(6.5, 5.2, 7.2, 8, 4, 8), wallMat);
  house.position.set(11.6, 2.6, -1.0);
  house.castShadow = true;
  house.receiveShadow = true;
  scene.add(house);

  // Triangular front/back gable walls closing the pitched roof cleanly
  const gableShape = new THREE.Shape();
  gableShape.moveTo(-3.25, 0);
  gableShape.lineTo(3.25, 0);
  gableShape.lineTo(0, 1.98);
  gableShape.closePath();
  const gableGeo = new THREE.ExtrudeGeometry(gableShape, { depth: 7.2, bevelEnabled: false });
  gableGeo.translate(0, 0, -3.6);
  const gableMesh = new THREE.Mesh(gableGeo, wallMat);
  gableMesh.position.set(11.6, 5.2, -1.0);
  gableMesh.castShadow = true;
  gableMesh.receiveShadow = true;
  scene.add(gableMesh);

  // Subdivided pitched roof (edge-tapered so 3D snow mounds smoothly without floating off eaves!)
  const roofMat = new MeshStandardNodeMaterial({ color: '#4c5763', roughness: 0.78, metalness: 0.06 });
  substrate.enhanceMaterial(roofMat, {
    preset: 'roof',
    snowDisplacementScale: 1.2,
    useEdgeTaper: true,
  });
  const roofGeoL = applySnowEdgeTaper(new THREE.BoxGeometry(4.4, 0.22, 7.8, 16, 1, 20), {
    taperDistanceMeters: 0.75,
    subdivideUpward: false,
  });
  const roofSlopeL = new THREE.Mesh(roofGeoL, roofMat);
  roofSlopeL.position.set(9.9, 6.2, -1.0);
  roofSlopeL.rotation.z = 0.52;
  roofSlopeL.castShadow = true;
  roofSlopeL.receiveShadow = true;
  scene.add(roofSlopeL);

  const roofGeoR = applySnowEdgeTaper(new THREE.BoxGeometry(4.4, 0.22, 7.8, 16, 1, 20), {
    taperDistanceMeters: 0.75,
    subdivideUpward: false,
  });
  const roofSlopeR = new THREE.Mesh(roofGeoR, roofMat);
  roofSlopeR.position.set(13.3, 6.2, -1.0);
  roofSlopeR.rotation.z = -0.52;
  roofSlopeR.castShadow = true;
  roofSlopeR.receiveShadow = true;
  scene.add(roofSlopeR);

  // Storefront awning sheltering the sidewalk patch below
  const awningMat = new MeshStandardNodeMaterial({ color: '#2e6b8a', roughness: 0.62, metalness: 0.08 });
  substrate.enhanceMaterial(awningMat, {
    preset: 'roof',
    snowDisplacementScale: 0.75,
    useEdgeTaper: true,
  });
  const awningGeo = applySnowEdgeTaper(new THREE.BoxGeometry(2.6, 0.14, 6.2, 10, 1, 16), {
    taperDistanceMeters: 0.55,
    subdivideUpward: false,
  });
  const awning = new THREE.Mesh(awningGeo, awningMat);
  awning.position.set(7.4, 2.75, -1.0);
  awning.rotation.z = 0.22;
  awning.castShadow = true;
  awning.receiveShadow = true;
  scene.add(awning);

  // 5. Rounded boulders, park bench, and stylized parked car (showcase 3D snow puffing on curved props!)
  const rockMat = new MeshStandardNodeMaterial({ color: '#7d838a', roughness: 0.9, metalness: 0.04 });
  substrate.enhanceMaterial(rockMat, { preset: 'metal_prop', porosity: 0.75, snowDisplacementScale: 0.95 });
  for (const [rx, rz, rs] of [
    [-10.5, 4.5, 1.4],
    [-12.2, 2.2, 0.95],
    [-9.2, -6.5, 1.2],
  ]) {
    const rock = new THREE.Mesh(new THREE.IcosahedronGeometry(rs, 3), rockMat);
    rock.position.set(rx, rs * 0.45, rz);
    rock.scale.set(1.25, 0.72, 1.05);
    rock.castShadow = true;
    rock.receiveShadow = true;
    scene.add(rock);
  }

  // Stylized car parked on the road shoulder
  const carMat = new MeshStandardNodeMaterial({ color: '#b83b32', roughness: 0.26, metalness: 0.42 });
  substrate.enhanceMaterial(carMat, { preset: 'vehicle_body', snowWeight: 0.72 });
  const carBody = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.72, 4.2, 8, 2, 14), carMat);
  carBody.position.set(-3.2, 0.66, 2.0);
  carBody.castShadow = true;
  carBody.receiveShadow = true;
  scene.add(carBody);
  const carCab = new THREE.Mesh(new THREE.BoxGeometry(1.65, 0.62, 2.1, 8, 2, 8), carMat);
  carCab.position.set(-3.2, 1.32, 1.6);
  carCab.castShadow = true;
  carCab.receiveShadow = true;
  scene.add(carCab);

  // --- Wire Interactive HUD Controls ---
  const slSnow = document.getElementById('sl-snow') as HTMLInputElement;
  const slDepth = document.getElementById('sl-depth') as HTMLInputElement;
  const slPlow = document.getElementById('sl-plow') as HTMLInputElement;
  const slWet = document.getElementById('sl-wet') as HTMLInputElement;
  const slPuddle = document.getElementById('sl-puddle') as HTMLInputElement;
  const slRain = document.getElementById('sl-rain') as HTMLInputElement;
  const slWear = document.getElementById('sl-wear') as HTMLInputElement;
  const selViz = document.getElementById('sel-viz') as HTMLSelectElement;
  const btnToggle = document.getElementById('btn-toggle') as HTMLButtonElement;
  const fpsLabel = document.getElementById('fps-label') as HTMLSpanElement;

  const syncLabels = () => {
    const s = substrate.getState();
    (document.getElementById('val-snow')!).textContent = `${Math.round(s.snowAmount * 100)}%`;
    (document.getElementById('val-depth')!).textContent = `${Math.round(s.snowThicknessMeters * 100)} cm`;
    (document.getElementById('val-plow')!).textContent = `${Math.round(s.plowLevel * 100)}%`;
    (document.getElementById('val-wet')!).textContent = `${Math.round(s.wetness * 100)}%`;
    (document.getElementById('val-puddle')!).textContent = `${Math.round(s.puddleAmount * 100)}%`;
    (document.getElementById('val-rain')!).textContent = `${Math.round(s.rainIntensity * 100)}%`;
    (document.getElementById('val-wear')!).textContent = `${Math.round(s.roadWear * 100)}%`;
    slSnow.value = String(s.snowAmount);
    slDepth.value = String(s.snowThicknessMeters);
    slPlow.value = String(s.plowLevel);
    slWet.value = String(s.wetness);
    slPuddle.value = String(s.puddleAmount);
    slRain.value = String(s.rainIntensity);
    slWear.value = String(s.roadWear);
  };

  const applyPreset = (name: string) => {
    const p = PRESETS[name];
    if (!p) return;
    substrate.setState(p);
    syncLabels();
    document.querySelectorAll('.preset-btn').forEach((b) => {
      b.classList.toggle('active', (b as HTMLElement).dataset.preset === name);
    });
  };

  document.querySelectorAll('.preset-btn').forEach((btn) => {
    btn.addEventListener('click', () => applyPreset((btn as HTMLElement).dataset.preset!));
  });
  slSnow.addEventListener('input', () => { substrate.setState({ snowAmount: Number(slSnow.value) }); syncLabels(); });
  slDepth.addEventListener('input', () => { substrate.setState({ snowThicknessMeters: Number(slDepth.value) }); syncLabels(); });
  slPlow.addEventListener('input', () => { substrate.setState({ plowLevel: Number(slPlow.value) }); syncLabels(); });
  slWet.addEventListener('input', () => { substrate.setState({ wetness: Number(slWet.value) }); syncLabels(); });
  slPuddle.addEventListener('input', () => { substrate.setState({ puddleAmount: Number(slPuddle.value) }); syncLabels(); });
  slRain.addEventListener('input', () => { substrate.setState({ rainIntensity: Number(slRain.value) }); syncLabels(); });
  slWear.addEventListener('input', () => { substrate.setState({ roadWear: Number(slWear.value) }); syncLabels(); });
  selViz.addEventListener('change', () => substrate.setVisualizationMode(selViz.value as SubstrateVizMode));
  btnToggle.addEventListener('click', () => {
    const next = !substrate.isEnabled();
    substrate.setEnabled(next);
    btnToggle.textContent = next ? 'ON' : 'OFF';
    btnToggle.classList.toggle('off', !next);
  });

  // Expose lightweight harness for automated WebGPU visual verification
  (window as any).__WEBSUBSTRATE_DEMO__ = {
    isWebGPU,
    applyPreset,
    setViz: (m: SubstrateVizMode) => {
      selViz.value = m;
      substrate.setVisualizationMode(m);
    },
    setCamera: (x: number, y: number, z: number, tx: number, ty: number, tz: number) => {
      camera.position.set(x, y, z);
      controls.target.set(tx, ty, tz);
      controls.update();
    },
  };

  window.addEventListener('resize', () => {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  let lastT = performance.now();
  let frames = 0;
  let fpsAccum = 0;

  const animate = () => {
    requestAnimationFrame(animate);
    const now = performance.now();
    const dt = Math.min(0.1, (now - lastT) / 1000);
    lastT = now;

    controls.update();
    substrate.update(dt);
    renderer.render(scene, camera);

    frames++;
    fpsAccum += dt;
    if (fpsAccum >= 0.5) {
      fpsLabel.textContent = `${Math.round(frames / fpsAccum)} FPS`;
      frames = 0;
      fpsAccum = 0;
    }
  };
  syncLabels();
  animate();
}

initDemo().catch(console.error);
