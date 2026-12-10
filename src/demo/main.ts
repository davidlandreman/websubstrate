import * as THREE from 'three';
import { MeshStandardNodeMaterial, WebGPURenderer } from 'three/webgpu';
import {
  Fn,
  abs,
  bumpMap,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  float,
  length,
  max,
  mix,
  normalMap,
  normalWorldGeometry,
  normalize,
  positionWorld,
  pow,
  sign,
  struct,
  texture,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import {
  SURFACE_FIELD_CHANNELS,
  SubstrateSystem,
  applySnowEdgeTaper,
  buildStochasticTiling,
  makeGridAtlasRect,
  sampleStochastic,
  sampleStochasticNormal,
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
  const data = new Uint16Array(w * h * 4);
  const toHalf = THREE.DataUtils.toHalfFloat;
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
      const cloudWave = Math.max(0, Math.sin(az * 3.0 + t * 5.0) * Math.cos(az * 5.0 - t * 3.0));
      const cloud = elev > 0.04 ? Math.pow(cloudWave, 2.2) * (1 - t * 0.5) * 0.95 : 0;
      const sunDot = Math.max(0, dir.dot(sunDir));
      const sunDisk = Math.pow(sunDot, 48) * 5.5 + Math.pow(sunDot, 6) * 0.55;
      const r = elev > 0 ? 0.24 + 0.62 * Math.pow(1 - t, 1.5) + cloud + sunDisk * 1.05 : 0.14;
      const g = elev > 0 ? 0.44 + 0.48 * Math.pow(1 - t, 1.4) + cloud + sunDisk * 0.98 : 0.16;
      const b = elev > 0 ? 0.85 + 0.14 * Math.pow(1 - t, 1.2) + cloud + sunDisk * 0.85 : 0.20;
      data[idx + 0] = toHalf(r * 1.45);
      data[idx + 1] = toHalf(g * 1.45);
      data[idx + 2] = toHalf(b * 1.45);
      data[idx + 3] = toHalf(1.0);
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.HalfFloatType);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.LinearSRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

interface PackedPbrTextures {
  readonly albedo: THREE.Texture;
  readonly normal: THREE.Texture;
  /** Channel-packed linear map: R = height/bump, G = roughness. */
  readonly rh: THREE.Texture;
}

interface StreamablePbrSlot {
  readonly name: string;
  albedo: THREE.Texture;
  normal: THREE.Texture;
  rh: THREE.Texture;
  /** Persistent TSL TextureNodes swapped in-place when 4K arrives (zero shader recompile!). */
  readonly albedoNode: any;
  readonly normalNode: any;
  readonly rhNode: any;
  onUpgrade?: (next: PackedPbrTextures) => void;
}

/**
 * Decodes a WebP image completely off the main thread via `createImageBitmap` so progressive
 * 512px -> 4K streaming never blocks animation frames or stalls camera interaction.
 */
async function loadBitmapTexture(
  url: string,
  srgb: boolean,
  maxAniso: number,
): Promise<THREE.Texture> {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`Failed to fetch texture ${url} (${res.status})`);
  const blob = await res.blob();
  const bitmap = await createImageBitmap(blob);
  const tex = new THREE.Texture(bitmap);
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.anisotropy = maxAniso;
  tex.generateMipmaps = true;
  tex.flipY = true;
  tex.needsUpdate = true;
  return tex;
}

async function loadPackedPbrSet(
  name: string,
  tier: '512' | '4k',
  maxAniso: number,
): Promise<PackedPbrTextures> {
  const [albedo, normal, rh] = await Promise.all([
    loadBitmapTexture(`/textures/${name}_albedo_${tier}.webp`, true, maxAniso),
    loadBitmapTexture(`/textures/${name}_normal_${tier}.webp`, false, maxAniso),
    loadBitmapTexture(`/textures/${name}_rh_${tier}.webp`, false, maxAniso),
  ]);
  return { albedo, normal, rh };
}

function createStreamableSlot(name: string, initial: PackedPbrTextures): StreamablePbrSlot {
  const albedoNode = texture(initial.albedo);
  const normalNode = texture(initial.normal);
  const rhNode = texture(initial.rh);
  albedoNode.mergeable = false;
  normalNode.mergeable = false;
  rhNode.mergeable = false;
  return {
    name,
    albedo: initial.albedo,
    normal: initial.normal,
    rh: initial.rh,
    albedoNode,
    normalNode,
    rhNode,
  };
}

function upgradeStreamableSlot(slot: StreamablePbrSlot, next: PackedPbrTextures): void {
  const prevA = slot.albedo;
  const prevN = slot.normal;
  const prevRH = slot.rh;

  slot.albedo = next.albedo;
  slot.normal = next.normal;
  slot.rh = next.rh;
  slot.albedoNode.value = next.albedo;
  slot.normalNode.value = next.normal;
  slot.rhNode.value = next.rh;
  slot.onUpgrade?.(next);

  // Free replaced 512px GPU textures & ImageBitmaps immediately
  prevA.dispose();
  prevN.dispose();
  prevRH.dispose();
  (prevA.image as ImageBitmap | undefined)?.close?.();
  (prevN.image as ImageBitmap | undefined)?.close?.();
  (prevRH.image as ImageBitmap | undefined)?.close?.();
}

interface DemoPbrOptions {
  readonly tint?: string;
  readonly normalScale?: number;
  readonly bumpScale?: number;
  readonly roughnessRange?: readonly [number, number];
  readonly metalness?: number;
  readonly cavityRange?: readonly [number, number];
  readonly uvScale?: readonly [number, number];
  /** Use WebSubstrate's 3-tap hexagonal stochastic tiling in world XZ (zero repetition on meadows/terrain). */
  readonly stochasticWorldTileMeters?: number;
  /** Use WebSubstrate's 3-tap hexagonal stochastic tiling in UV space (zero repetition on curved roads). */
  readonly stochasticUv?: boolean;
  /** Optional distance uniform (m) where 3-tap stochastic tiling collapses smoothly to 1-tap. */
  readonly uStochasticLodDist?: any;
  /** Use seamless world triplanar projection (ideal for organic boulders & rocks). */
  readonly triplanarTileMeters?: number;
}

const DemoBasePbrStruct = struct(
  {
    color: 'vec3',
    rh: 'vec2',
  },
  'DemoBasePbrSample',
);

/**
 * Builds a streamable 512p -> 4K PBR `MeshStandardNodeMaterial` using channel-packed `RH`
 * (`R = height`, `G = roughness`) + persistent `TextureNode`s so 4K upgrades happen in place
 * with zero WebGPU shader recompilation!
 *
 * Evaluates albedo + RH ONCE per fragment via a shared struct so stochastic/triplanar tiling
 * never samples the same 4K map multiple times per pixel!
 */
function createStreamablePbrSurface(
  slot: StreamablePbrSlot,
  opts: DemoPbrOptions = {},
): { material: MeshStandardNodeMaterial; heightNode: any } {
  const mat = new MeshStandardNodeMaterial({
    color: '#ffffff',
    roughness: 0.85,
    metalness: opts.metalness ?? 0.02,
  });

  const tintColor = new THREE.Color(opts.tint ?? '#ffffff');
  const tintVec = vec3(tintColor.r, tintColor.g, tintColor.b);
  const nScale = opts.normalScale ?? 1.25;
  const bScale = opts.bumpScale ?? 0.65;
  const rRange = opts.roughnessRange ?? [0.55, 0.96];
  const cav = opts.cavityRange ?? [0.86, 1.08];

  const { albedoNode, normalNode: normalTexNode, rhNode } = slot;

  // Mode 1: Tile-free 3-tap hexagonal stochastic tiling in world XZ (meadow grass terrain)
  if (opts.stochasticWorldTileMeters) {
    const invT = 1.0 / opts.stochasticWorldTileMeters;
    const makeLod = () =>
      opts.uStochasticLodDist
        ? { camDist: length(cameraPosition.sub(positionWorld)), uSingleTapDist: opts.uStochasticLodDist }
        : undefined;

    const baseSample: any = (Fn(() => {
      const tile = buildStochasticTiling(positionWorld.xz.mul(invT), 0.72, makeLod());
      const rh = sampleStochastic(rhNode, tile);
      const col = sampleStochastic(albedoNode, tile).rgb.mul(tintVec).mul(mix(cav[0], cav[1], rh.x));
      const rough = clamp(mix(rRange[0], rRange[1], rh.g), rRange[0], rRange[1]);
      return DemoBasePbrStruct(col, vec2(rough, rh.x));
    })() as any).toVar();

    mat.colorNode = baseSample.get('color');
    mat.roughnessNode = baseSample.get('rh').x;
    mat.metalnessNode = float(opts.metalness ?? 0.0);
    const heightNode = baseSample.get('rh').y;

    mat.normalNode = Fn(() => {
      const tile = buildStochasticTiling(positionWorld.xz.mul(invT), 0.72, makeLod());
      const n01 = sampleStochasticNormal(normalTexNode, tile);
      const nTS = n01.mul(2.0).sub(1.0);
      const wN = normalize(
        normalWorldGeometry.add(vec3(nTS.x.mul(nScale), float(0.0), nTS.y.mul(nScale).negate())),
      );
      return normalize(cameraViewMatrix.mul(vec4(wN, 0.0)).xyz);
    })();

    return { material: mat, heightNode };
  }

  // Mode 1b: Tile-free 3-tap hexagonal stochastic tiling in UV space (curved asphalt road)
  if (opts.stochasticUv) {
    const scaleX = opts.uvScale?.[0] ?? 1.0;
    const scaleY = opts.uvScale?.[1] ?? 1.0;
    const getUv = () => (scaleX === 1.0 && scaleY === 1.0 ? uv() : uv().mul(vec2(scaleX, scaleY)));
    const makeLod = () =>
      opts.uStochasticLodDist
        ? { camDist: length(cameraPosition.sub(positionWorld)), uSingleTapDist: opts.uStochasticLodDist }
        : undefined;

    const baseSample: any = (Fn(() => {
      const tile = buildStochasticTiling(getUv(), 0.72, makeLod());
      const rh = sampleStochastic(rhNode, tile);
      const col = sampleStochastic(albedoNode, tile).rgb.mul(tintVec).mul(mix(cav[0], cav[1], rh.x));
      const rough = clamp(mix(rRange[0], rRange[1], rh.g), rRange[0], rRange[1]);
      return DemoBasePbrStruct(col, vec2(rough, rh.x));
    })() as any).toVar();

    mat.colorNode = baseSample.get('color');
    mat.roughnessNode = baseSample.get('rh').x;
    mat.metalnessNode = float(opts.metalness ?? 0.02);
    const heightNode = baseSample.get('rh').y;

    mat.normalNode = Fn(() => {
      const tile = buildStochasticTiling(getUv(), 0.72, makeLod());
      const n01 = sampleStochasticNormal(normalTexNode, tile);
      return normalMap(n01, vec2(nScale, nScale));
    })();

    return { material: mat, heightNode };
  }

  // Mode 2: Seamless world-space triplanar projection (organic curved boulders)
  if (opts.triplanarTileMeters) {
    const invT = float(1.0 / opts.triplanarTileMeters);
    const getTriW = (wNorm: any) => {
      const w = pow(abs(wNorm), vec3(4.0));
      return w.div(max(w.x.add(w.y).add(w.z), float(0.0001)));
    };
    const sampleTri = (texNode: any) => {
      const wNorm = normalize(normalWorldGeometry);
      const w = getTriW(wNorm);
      return texNode
        .sample(positionWorld.zy.mul(invT))
        .mul(w.x)
        .add(texNode.sample(positionWorld.xz.mul(invT)).mul(w.y))
        .add(texNode.sample(positionWorld.xy.mul(invT)).mul(w.z));
    };

    const baseSample: any = (Fn(() => {
      const rh = sampleTri(rhNode);
      const col = sampleTri(albedoNode).rgb.mul(tintVec).mul(mix(cav[0], cav[1], rh.x));
      const rough = clamp(mix(rRange[0], rRange[1], rh.g), rRange[0], rRange[1]);
      return DemoBasePbrStruct(col, vec2(rough, rh.x));
    })() as any).toVar();

    mat.colorNode = baseSample.get('color');
    mat.roughnessNode = baseSample.get('rh').x;
    mat.metalnessNode = float(opts.metalness ?? 0.03);
    const heightNode = baseSample.get('rh').y;

    mat.normalNode = Fn(() => {
      const wNorm = normalize(normalWorldGeometry);
      const w = getTriW(wNorm);
      const absN = abs(wNorm);
      const tXRaw = normalTexNode.sample(positionWorld.zy.mul(invT)).xyz.mul(2.0).sub(1.0);
      const tYRaw = normalTexNode.sample(positionWorld.xz.mul(invT)).xyz.mul(2.0).sub(1.0);
      const tZRaw = normalTexNode.sample(positionWorld.xy.mul(invT)).xyz.mul(2.0).sub(1.0);
      const sc = vec2(nScale, nScale);
      const tX = vec3(tXRaw.xy.mul(sc), tXRaw.z);
      const tY = vec3(tYRaw.xy.mul(sc), tYRaw.z);
      const tZ = vec3(tZRaw.xy.mul(sc), tZRaw.z);
      const nX = vec3(tX.x.add(wNorm.z), tX.y.add(wNorm.y), absN.x.mul(tX.z));
      const nY = vec3(tY.x.add(wNorm.x), tY.y.add(wNorm.z), absN.y.mul(tY.z));
      const nZ = vec3(tZ.x.add(wNorm.x), tZ.y.add(wNorm.y), absN.z.mul(tZ.z));
      const worldN = normalize(
        vec3(nX.z.mul(sign(wNorm.x)), nX.y, nX.x)
          .mul(w.x)
          .add(vec3(nY.x, nY.z.mul(sign(wNorm.y)), nY.y).mul(w.y))
          .add(vec3(nZ.x, nZ.y, nZ.z.mul(sign(wNorm.z))).mul(w.z)),
      );
      return normalize(cameraViewMatrix.mul(vec4(worldN, 0.0)).xyz);
    })();

    return { material: mat, heightNode };
  }

  // Mode 3: Architectural UV-mapped PBR (sidewalks, brick walls, roof slates, awning)
  const scaleX = opts.uvScale?.[0] ?? 1.0;
  const scaleY = opts.uvScale?.[1] ?? 1.0;
  const getUv = () => (scaleX === 1.0 && scaleY === 1.0 ? uv() : uv().mul(vec2(scaleX, scaleY)));

  const baseSample: any = (Fn(() => {
    const pUv = getUv();
    const rh = rhNode.sample(pUv);
    const col = albedoNode.sample(pUv).rgb.mul(tintVec).mul(mix(cav[0], cav[1], rh.x));
    const rough = clamp(mix(rRange[0], rRange[1], rh.g), rRange[0], rRange[1]);
    return DemoBasePbrStruct(col, vec2(rough, rh.x));
  })() as any).toVar();

  mat.colorNode = baseSample.get('color');
  mat.roughnessNode = baseSample.get('rh').x;
  mat.metalnessNode = float(opts.metalness ?? 0.02);
  const heightNode = baseSample.get('rh').y;

  mat.normalNode = Fn(() => {
    const pUv = getUv();
    const mapped = normalMap(normalTexNode.sample(pUv), vec2(nScale, nScale));
    return bumpMap(rhNode.sample(pUv).x, float(bScale), mapped);
  })();

  return { material: mat, heightNode };
}

/**
 * Re-projects box/extruded geometry UVs cleanly into real-world meters per face so every
 * texture (bricks, concrete slabs, slate shingles, awning canvas) tiles at physical scale.
 */
function applyMeterBoxUVs(
  geo: THREE.BufferGeometry,
  tileMeters: number,
  options?: { roofSlopeSign?: 1 | -1 },
): THREE.BufferGeometry {
  const pos = geo.getAttribute('position') as THREE.BufferAttribute;
  const norm = geo.getAttribute('normal') as THREE.BufferAttribute;
  const uvAttr = geo.getAttribute('uv') as THREE.BufferAttribute;
  const inv = 1 / Math.max(0.05, tileMeters);
  const slopeSign = options?.roofSlopeSign;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    const nx = norm.getX(i);
    const ny = norm.getY(i);
    const nz = norm.getZ(i);
    const ax = Math.abs(nx);
    const ay = Math.abs(ny);
    const az = Math.abs(nz);

    if (ay >= ax && ay >= az) {
      if (slopeSign !== undefined) {
        uvAttr.setXY(i, (slopeSign * z) * inv, (slopeSign * x) * inv);
      } else {
        uvAttr.setXY(i, x * inv, z * inv);
      }
    } else if (ax >= az) {
      uvAttr.setXY(i, z * inv, y * inv);
    } else {
      uvAttr.setXY(i, x * inv, y * inv);
    }
  }
  uvAttr.needsUpdate = true;
  return geo;
}

const nextAnimationFrame = () => new Promise<void>((resolve) => requestAnimationFrame(() => resolve()));

async function initDemo(): Promise<void> {
  const bootStart = performance.now();
  const canvas = document.getElementById('app-canvas') as HTMLCanvasElement;
  const renderer = new WebGPURenderer({ canvas, antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
  renderer.shadowMap.enabled = true;

  // Kick off instant 512px preview texture fetches + 2K street decal atlas IN PARALLEL with WebGPU init!
  const previewNames = ['snow', 'asphalt', 'sidewalk', 'roof_slates', 'brick', 'grass', 'awning', 'rock'] as const;
  const previewsPromise = Promise.all(previewNames.map((n) => loadPackedPbrSet(n, '512', 8)));
  const decalAtlasPromise = Promise.all([
    loadBitmapTexture('/textures/street_decals_albedo.webp', true, 8),
    loadBitmapTexture('/textures/street_decals_normal.webp', false, 8),
    loadBitmapTexture('/textures/street_decals_rmh.webp', false, 8),
  ]);

  await renderer.init();
  const isWebGPU = Boolean((renderer.backend as { isWebGPUBackend?: boolean } | null)?.isWebGPUBackend);
  const backendLabel = isWebGPU ? 'WebGPU' : 'WebGL2';
  const badge = document.getElementById('backend-badge');
  if (badge) badge.textContent = `${backendLabel} · Streaming 4K`;

  const maxAniso = Math.min(8, renderer.getMaxAnisotropy?.() ?? 8);
  const [previewSets, [decalAlbedo, decalNormal, decalRmh]] = await Promise.all([
    previewsPromise,
    decalAtlasPromise,
  ]);
  for (const t of [decalAlbedo, decalNormal, decalRmh]) {
    t.wrapS = THREE.ClampToEdgeWrapping;
    t.wrapT = THREE.ClampToEdgeWrapping;
    t.anisotropy = maxAniso;
  }
  const slots = new Map<string, StreamablePbrSlot>();
  previewNames.forEach((name, idx) => {
    const p = previewSets[idx];
    p.albedo.anisotropy = maxAniso;
    p.normal.anisotropy = maxAniso;
    p.rh.anisotropy = maxAniso;
    slots.set(name, createStreamableSlot(name, p));
  });

  const texAsphalt = slots.get('asphalt')!;
  const texSidewalk = slots.get('sidewalk')!;
  const texGrass = slots.get('grass')!;
  const texBrick = slots.get('brick')!;
  const texRoofSlates = slots.get('roof_slates')!;
  const texAwning = slots.get('awning')!;
  const texRock = slots.get('rock')!;
  const texSnow = slots.get('snow')!;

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
  controls.minDistance = 4;
  controls.maxDistance = 65;

  const sun = new THREE.DirectionalLight('#fff2dc', 2.85);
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

  // Initialize WebSubstrate with packed RH snow textures + 4x4 (2048x2048) street & wear PBR decal atlas!
  const substrate = new SubstrateSystem({
    field: { resolution: 512, minX: -24, minZ: -24, spanMeters: 48 },
    decals: {
      maxDecals: 192,
      atlas: {
        albedo: decalAlbedo,
        normal: decalNormal,
        rmh: decalRmh,
      },
    },
    initialState: PRESETS.blizzard,
    snowTextures: {
      albedo: texSnow.albedo,
      normal: texSnow.normal,
      roughnessHeight: texSnow.rh,
      tileMeters: 3.4,
      normalScale: 1.45,
    },
  });
  substrate.setSunDirection(sun.position.clone().normalize());
  texSnow.onUpgrade = (next) => {
    substrate.setSnowTextures({
      albedo: next.albedo,
      normal: next.normal,
      roughnessHeight: next.rh,
      tileMeters: 3.4,
      normalScale: 1.45,
    });
  };

  // Stamp plowed driving lanes, dual tire-wear tracks, puddle basins & awning shelter into WorldSurfaceField!
  const roadPoints = Array.from({ length: 40 }, (_, i) => {
    const z = -23 + (46 * i) / 39;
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

  substrate.surfaceField.stampPolyline(roadPoints, 4.35, SURFACE_FIELD_CHANNELS.PLOWED, 0.98, 0.56);
  for (const laneCenter of [-1.85, 1.85]) {
    substrate.surfaceField.stampPolyline(offsetLine(roadPoints, laneCenter - 0.65), 0.42, SURFACE_FIELD_CHANNELS.TIRE_WEAR, 0.95, 0.55);
    substrate.surfaceField.stampPolyline(offsetLine(roadPoints, laneCenter + 0.65), 0.42, SURFACE_FIELD_CHANNELS.TIRE_WEAR, 0.95, 0.55);
  }
  substrate.surfaceField.stampCircle(-2.2, 4.5, 3.2, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.95, 0.5);
  substrate.surfaceField.stampCircle(2.6, -5.0, 3.6, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.9, 0.5);
  substrate.surfaceField.stampCircle(0.2, 10.2, 2.8, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.85, 0.45);
  substrate.surfaceField.stampCircle(-6.2, -1.5, 2.4, SURFACE_FIELD_CHANNELS.PUDDLE_BASIN, 0.8, 0.45);
  substrate.surfaceField.stampPolygon(
    [
      { x: 6.15, z: -4.05 },
      { x: 8.65, z: -4.05 },
      { x: 8.65, z: 2.05 },
      { x: 6.15, z: 2.05 },
    ],
    SURFACE_FIELD_CHANNELS.SHELTER,
    1.0,
    0.85,
  );
  substrate.surfaceField.commit();

  // --- Stamp Projected PBR Street & Wear Decals (4x4 atlas, evaluated BEFORE wetness/puddles & 3D snow!) ---
  const DECAL_DOUBLE_YELLOW    = makeGridAtlasRect(0, 0, 4, 4, 0.002);
  const DECAL_WHITE_LINE       = makeGridAtlasRect(1, 0, 4, 4, 0.002);
  const DECAL_CROSSWALK_BAR    = makeGridAtlasRect(2, 0, 4, 4, 0.004);
  const DECAL_LANE_ARROW       = makeGridAtlasRect(3, 0, 4, 4, 0.004);
  const DECAL_MANHOLE          = makeGridAtlasRect(0, 1, 4, 4, 0.004);
  const DECAL_STORM_DRAIN      = makeGridAtlasRect(1, 1, 4, 4, 0.004);
  const DECAL_OIL_SLICK        = makeGridAtlasRect(3, 1, 4, 4, 0.004);
  const DECAL_ALLIGATOR_CRACKS = makeGridAtlasRect(0, 2, 4, 4, 0.004);
  const DECAL_TAR_SEAM         = makeGridAtlasRect(1, 2, 4, 4, 0.004);
  const DECAL_POTHOLE          = makeGridAtlasRect(2, 2, 4, 4, 0.004);
  const DECAL_SKID_MARKS       = makeGridAtlasRect(3, 2, 4, 4, 0.004);
  const DECAL_PATCH_TRENCH     = makeGridAtlasRect(0, 3, 4, 4, 0.004);
  const DECAL_PATCH_LSHAPE     = makeGridAtlasRect(1, 3, 4, 4, 0.004);
  const DECAL_PATCH_COLDBLOB   = makeGridAtlasRect(2, 3, 4, 4, 0.004);
  const DECAL_PATCH_POLYGON    = makeGridAtlasRect(3, 3, 4, 4, 0.004);

  // Helper to place a road-aligned point at longitudinal z & lateral offset (right = positive)
  const roadFrameAt = (z: number, lat: number) => {
    const cx = Math.sin(z * 0.1) * 2.2;
    const tx = Math.cos(z * 0.1) * 0.22;
    const tz = 1.0;
    const invL = 1 / Math.hypot(tx, tz);
    const ux = tx * invL;
    const uz = tz * invL;
    const rx = uz;
    const rz = -ux;
    return {
      x: cx + rx * lat,
      z: z + rz * lat,
      yaw: Math.atan2(ux, uz),
    };
  };

  // 1. Older pre-repaint asphalt repair patches (1:1 isotropic UV aspect so asphalt stone grain never stretches!)
  for (const [rect, pz, plat, pw, pl, rotOff, thresh, pDepth] of [
    // L-shaped older sun-faded DOT cutout
    [DECAL_PATCH_LSHAPE,   11.6, -1.65, 2.65, 2.55,  0.14, 0.10, 0.008],
    // Asymmetric 5-sided chamfered utility cutout
    [DECAL_PATCH_POLYGON,  -7.2,  1.65, 2.30, 2.20, -0.22, 0.22, 0.008],
    // Narrow elongated transverse utility trench (1:1 square box -> ~0.95m x 3.1m narrow trench, zero stretching!)
    [DECAL_PATCH_TRENCH,  -13.8, -1.25, 3.35, 3.45,  1.32, 0.36, 0.007],
    // Organic hand-shoveled cold-patch blob in right wheel track
    [DECAL_PATCH_COLDBLOB,  8.9,  2.15, 1.65, 1.55,  0.55, 0.48, 0.009],
    // Secondary L-shaped stepped corner repair near far sidewalk
    [DECAL_PATCH_LSHAPE,  -16.8,  2.05, 2.45, 2.35,  1.72, 0.62, 0.008],
    // Small organic cold-patch near centerline north of crosswalk
    [DECAL_PATCH_COLDBLOB, -4.1,  1.15, 1.35, 1.25, -0.82, 0.72, 0.009],
  ] as const) {
    const f = roadFrameAt(pz, plat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: pw,
      length: pl,
      yaw: f.yaw + rotOff,
      atlasRect: rect,
      opacity: 1.0,
      normalStrength: 1.15,
      heightBias: 0.01,
      wearResistance: 0.90,
      parallaxDepth: pDepth,
      shadowStrength: 0.38,
      wearThreshold: thresh,
      wearHardCut: true,
    });
  }

  // 2. Continuous curved double-yellow centerline (cleanly breaks across the townhouse crosswalk!)
  const roadNorthPts = roadPoints.filter((p) => p.z <= -3.3);
  const roadSouthPts = roadPoints.filter((p) => p.z >= 1.3);
  for (const seg of [roadNorthPts, roadSouthPts]) {
    substrate.decals.stampRibbon(seg, {
      y: 0.05,
      lateralOffset: 0.0,
      width: 0.42,
      dashLength: 2.35,
      gapLength: 0,
      overlap: 0.14,
      atlasRect: DECAL_DOUBLE_YELLOW,
      opacity: 0.94,
      normalStrength: 0.14,
      heightBias: 0.05,
      wearResistance: 0.16,
    });
  }

  // 3. Solid white gutter/shoulder fog lines (buried organically under 3D curb snowbanks in winter!)
  for (const sideLat of [-3.78, 3.78]) {
    substrate.decals.stampRibbon(roadPoints, {
      y: 0.05,
      lateralOffset: sideLat,
      width: 0.24,
      dashLength: 2.85,
      gapLength: 0,
      overlap: 0.16,
      atlasRect: DECAL_WHITE_LINE,
      opacity: 0.88,
      normalStrength: 0.12,
      heightBias: 0.04,
      wearResistance: 0.20,
    });
  }

  // 4. Pedestrian zebra crosswalk & lane stop bars in front of the townhouse storefront (z = -1.0)
  for (const barLat of [-3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0]) {
    const f = roadFrameAt(-1.0, barLat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: 0.56,
      length: 2.55,
      yaw: f.yaw,
      atlasRect: DECAL_CROSSWALK_BAR,
      opacity: 0.92,
      normalStrength: 0.16,
      heightBias: 0.06,
      wearResistance: 0.15,
    });
  }
  for (const [sz, slat] of [
    [1.35, 1.85],
    [-3.35, -1.85],
  ] as const) {
    const f = roadFrameAt(sz, slat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: 3.15,
      length: 0.44,
      yaw: f.yaw,
      atlasRect: DECAL_CROSSWALK_BAR,
      opacity: 0.90,
      normalStrength: 0.14,
      heightBias: 0.05,
      wearResistance: 0.2,
    });
  }

  // 5. Directional MUTCD lane arrows in both travel lanes
  for (const [az, alat, flip] of [
    [6.6, 1.85, Math.PI],
    [-10.2, 1.85, Math.PI],
    [-8.4, -1.85, 0],
    [9.6, -1.85, 0],
  ] as const) {
    const f = roadFrameAt(az, alat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: 1.25,
      length: 2.85,
      yaw: f.yaw + flip,
      atlasRect: DECAL_LANE_ARROW,
      opacity: 0.88,
      normalStrength: 0.14,
      heightBias: 0.05,
      wearResistance: 0.22,
    });
  }

  // 6. Ornate cast-iron city manhole covers (metallic specular + recessed rings catching rain & snow!)
  for (const [mz, mlat, mrot] of [
    [5.2, 0.85, 0.4],
    [-9.4, -0.78, 1.85],
  ] as const) {
    const f = roadFrameAt(mz, mlat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: 0.98,
      length: 0.98,
      yaw: f.yaw + mrot,
      atlasRect: DECAL_MANHOLE,
      opacity: 1.0,
      normalStrength: 2.1,
      heightBias: 0.04,
      wearResistance: 0.96,
      parallaxDepth: 0.042,
      shadowStrength: 0.78,
      maxDistance: 85,
    });
  }

  // 7. Curbside cast-iron storm drain grates right beside the puddle basins (recessed slots fill FIRST!)
  for (const [gz, glat] of [
    [4.4, -4.02],
    [-4.8, 4.02],
    [10.2, 4.02],
  ] as const) {
    const f = roadFrameAt(gz, glat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: 0.72,
      length: 1.08,
      yaw: f.yaw,
      atlasRect: DECAL_STORM_DRAIN,
      opacity: 1.0,
      normalStrength: 2.15,
      heightBias: -0.24,
      wearResistance: 0.98,
      parallaxDepth: 0.068,
      shadowStrength: 0.88,
      maxDistance: 80,
    });
  }

  // 8. Glossy iridescent engine oil slick underneath the parked red car's front bay!
  {
    const oilZ = 2.65;
    const f = roadFrameAt(oilZ, -2.35);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: 1.45,
      length: 2.05,
      yaw: f.yaw + 0.22,
      atlasRect: DECAL_OIL_SLICK,
      opacity: 0.92,
      normalStrength: 0.05,
      heightBias: 0.0,
      wearResistance: 0.95,
      maxDistance: 75,
    });
  }

  // 9. High-res wear-driven recessed alligator fatigue cracks (appear progressively with roadWear!)
  for (const [cz, clat, cw, cl, crot, op, thresh] of [
    [7.4, 2.35, 2.3, 2.1, 0.35, 0.92, 0.18],
    [-4.6, -2.25, 2.4, 2.2, -0.55, 0.90, 0.32],
    [14.2, -1.9, 2.6, 2.3, 1.15, 0.88, 0.46],
    [-12.8, 2.1, 2.5, 2.1, -1.1, 0.88, 0.60],
    [2.6, 2.65, 1.95, 1.85, 2.1, 0.84, 0.72],
  ] as const) {
    const f = roadFrameAt(cz, clat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: cw,
      length: cl,
      yaw: f.yaw + crot,
      atlasRect: DECAL_ALLIGATOR_CRACKS,
      opacity: op,
      normalStrength: 1.05,
      heightBias: -0.18,
      wearResistance: 0.95,
      parallaxDepth: 0.018,
      shadowStrength: 0.55,
      wearThreshold: thresh,
      maxDistance: 85,
    });
  }

  // 10. Longitudinal asphalt joint fracture seams along driving-lane joints (progressive onset!)
  for (const [sz, slat, sw, sl, srot, thresh] of [
    [9.2, 0.92, 1.55, 4.4, 0.04, 0.12],
    [3.8, -0.98, 1.5, 4.2, -0.05, 0.28],
    [-6.2, 0.88, 1.55, 4.5, 0.03, 0.44],
    [-13.5, -1.15, 1.5, 4.4, -0.04, 0.58],
    [15.8, 1.25, 1.5, 4.2, 0.05, 0.70],
  ] as const) {
    const f = roadFrameAt(sz, slat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: sw,
      length: sl,
      yaw: f.yaw + srot,
      atlasRect: DECAL_TAR_SEAM,
      opacity: 0.90,
      normalStrength: 1.0,
      heightBias: -0.18,
      wearResistance: 0.95,
      parallaxDepth: 0.016,
      shadowStrength: 0.52,
      wearThreshold: thresh,
      maxDistance: 85,
    });
  }

  // 11. Deep POM spalled asphalt potholes (appear at medium-to-high roadWear; fill with puddles & snow FIRST!)
  for (const [hz, hlat, hw, hl, hrot, thresh] of [
    [6.15, 2.75, 1.05, 0.85, 0.42, 0.42],
    [-5.55, -2.55, 1.15, 0.92, -0.68, 0.62],
    [12.9, 1.55, 0.95, 0.78, 1.25, 0.76],
  ] as const) {
    const f = roadFrameAt(hz, hlat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: hw,
      length: hl,
      yaw: f.yaw + hrot,
      atlasRect: DECAL_POTHOLE,
      opacity: 0.96,
      normalStrength: 2.2,
      heightBias: -0.26,
      wearResistance: 0.98,
      parallaxDepth: 0.046,
      shadowStrength: 0.82,
      wearThreshold: thresh,
      maxDistance: 75,
    });
  }

  // 12. Recent post-paint utility trench & cold-patch repairs (1:1 isotropic boxes so stone grain stays razor crisp!)
  for (const [rect, pz, plat, pw, pl, rotOff, thresh] of [
    // Narrow utility trench cutting diagonally across centerline & lane (~1.05m x 3.6m visible trench, 1:1 UVs!)
    [DECAL_PATCH_TRENCH,   14.8,  0.45, 3.85, 3.95,  1.22, 0.54],
    // Irregular cold-patch blob slapped right over a worn shoulder / white fog line at >= 68% wear!
    [DECAL_PATCH_COLDBLOB,  4.1,  3.45, 1.45, 1.35, -0.35, 0.68],
    // Chamfered polygon repair near south curve at >= 78% wear!
    [DECAL_PATCH_POLYGON,  17.4, -2.15, 2.05, 1.95,  0.48, 0.78],
  ] as const) {
    const f = roadFrameAt(pz, plat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: pw,
      length: pl,
      yaw: f.yaw + rotOff,
      atlasRect: rect,
      opacity: 1.0,
      normalStrength: 1.1,
      heightBias: 0.01,
      wearResistance: 0.94,
      parallaxDepth: 0.007,
      shadowStrength: 0.35,
      wearThreshold: thresh,
      wearHardCut: true,
    });
  }

  // 13. Dual braking tire skid marks crossing cleanly onto both crosswalk stop bars!
  for (const [kz, klat, kw, kl, kflip, thresh] of [
    [2.75, 1.85, 1.72, 3.8, Math.PI, 0.25],
    [-4.75, -1.85, 1.72, 3.8, 0.0, 0.48],
  ] as const) {
    const f = roadFrameAt(kz, klat);
    substrate.decals.addDecal({
      x: f.x,
      y: 0.05,
      z: f.z,
      width: kw,
      length: kl,
      yaw: f.yaw + kflip,
      atlasRect: DECAL_SKID_MARKS,
      opacity: 0.85,
      normalStrength: 0.25,
      heightBias: -0.02,
      wearResistance: 0.95,
      wearThreshold: thresh,
    });
  }

  substrate.decals.commit();

  // 1. Subdivided meadow ground terrain (plain flat plane — WorldSnowEnvelope automatically suppresses
  // buried terrain displacement beneath the elevated road & sidewalks with zero manual trenching!)
  const terrainGeo = new THREE.PlaneGeometry(46, 46, 128, 128);
  terrainGeo.rotateX(-Math.PI / 2);
  const terrainPbr = createStreamablePbrSurface(texGrass, {
    tint: '#d9ebd0',
    normalScale: 1.5,
    bumpScale: 0.72,
    roughnessRange: [0.76, 0.96],
    metalness: 0.0,
    cavityRange: [0.78, 1.12],
    stochasticWorldTileMeters: 2.6,
    uStochasticLodDist: substrate.uStochasticLodMeters,
  });
  substrate.enhanceMaterial(terrainPbr.material, {
    preset: 'terrain_turf',
    heightNode: terrainPbr.heightNode,
  });
  const terrain = new THREE.Mesh(terrainGeo, terrainPbr.material);
  terrain.position.y = -0.09;
  terrain.receiveShadow = true;
  scene.add(terrain);

  // 2. Curved subdivided asphalt road ribbon (hexagonal stochastic asphalt!)
  const roadWidth = 9.0;
  const roadSegsL = 120;
  const roadSegsW = 64;
  const roadPos: number[] = [];
  const roadNorm: number[] = [];
  const roadUv: number[] = [];
  const roadIdx: number[] = [];
  const roadTileM = 3.2;
  for (let i = 0; i <= roadSegsL; i++) {
    const t = i / roadSegsL;
    const z = -23 + 46 * t;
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
      roadUv.push(lat / roadTileM, (t * 46) / roadTileM);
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
  const roadPbr = createStreamablePbrSurface(texAsphalt, {
    tint: '#d6dce3',
    normalScale: 1.65,
    bumpScale: 0.78,
    roughnessRange: [0.62, 0.96],
    metalness: 0.02,
    cavityRange: [0.80, 1.12],
    stochasticUv: true,
    uStochasticLodDist: substrate.uStochasticLodMeters,
  });
  substrate.enhanceMaterial(roadPbr.material, {
    preset: 'asphalt_road',
    heightNode: roadPbr.heightNode,
  });
  const roadMesh = new THREE.Mesh(roadGeo, roadPbr.material);
  roadMesh.receiveShadow = true;
  scene.add(roadMesh);

  // 3. Swept curved concrete sidewalks with rolled street-side curbs, 1.5% drainage pitch,
  //    true perpendicular cross-sections, arc-length meter UVs & opt-in WebSubstrate sidewalkJoints!
  const sidewalkPbr = createStreamablePbrSurface(texSidewalk, {
    tint: '#e4e2dc',
    normalScale: 1.15,
    bumpScale: 0.45,
    roughnessRange: [0.64, 0.92],
    metalness: 0.01,
    cavityRange: [0.84, 1.08],
    uvScale: [1 / 2.6, 1 / 2.6],
  });
  substrate.enhanceMaterial(sidewalkPbr.material, {
    preset: 'concrete_sidewalk',
    heightNode: sidewalkPbr.heightNode,
    sidewalkJoints: {
      slabLengthMeters: 1.65,
      curbWidthMeters: 0.24,
      sidewalkWidthMeters: 3.28,
      jointWidthMeters: 0.018,
      curbSeamWidthMeters: 0.028,
      slabVariation: 0.58,
      broomFinishStrength: 0.48,
      edgeWear: 0.65,
      bevelNormalStrength: 1.0,
    },
  });

  // Cross-section profile from street gutter toe (d = -0.02) over rolled curb nose (uM = 0)
  // across the 1.5% pitched concrete walkway out to the buried grass-side edge (d = 3.40).
  const swProfile: readonly [number, number, number][] = [
    [-0.02, 0.0, -0.22], // Gutter toe tucked beneath asphalt (y = 0.05)
    [0.0, 0.055, -0.165], // Asphalt-to-curb contact line
    [0.045, 0.145, -0.065], // Battered/sloped street-side curb face
    [0.085, 0.198, -0.018], // Rolled curb shoulder bend
    [0.125, 0.214, 0.018], // Curb nose top
    [0.24, 0.218, 0.12], // Mid curb beam
    [0.36, 0.221, 0.24], // Curb-to-walkway longitudinal expansion strip
    [0.72, 0.227, 0.6],
    [1.12, 0.233, 1.0],
    [1.56, 0.24, 1.44],
    [2.02, 0.247, 1.9],
    [2.48, 0.254, 2.36],
    [2.94, 0.26, 2.82],
    [3.37, 0.266, 3.25], // Outer grass-side top lip (crisp walkway normal!)
    [3.4, 0.245, 3.28], // Subtle 2 cm outer concrete bevel
    [3.4, -0.1, 3.28], // Outer vertical anchor tucked below meadow (-0.09)
  ];

  const sidewalks: THREE.Mesh[] = [];
  const swSegsL = 120;
  const profN = swProfile.length;
  for (const side of [-1, 1] as const) {
    const pos: number[] = [];
    const uvs: number[] = [];
    const idx: number[] = [];
    let arcS = 0;
    let prevX = 0;
    let prevZ = 0;

    for (let i = 0; i <= swSegsL; i++) {
      const t = i / swSegsL;
      const z = -23 + 46 * t;
      const cx = Math.sin(z * 0.1) * 2.2;
      const dxdz = Math.cos(z * 0.1) * 0.22;
      const invLen = 1 / Math.hypot(dxdz, 1);
      const rx = invLen;
      const rz = -dxdz * invLen;

      // Track true cumulative arc length along the sidewalk mid-strip so transverse joints
      // stay uniformly spaced and strictly perpendicular to the road curve!
      const refLat = side * (roadWidth * 0.5 + 1.5);
      const refX = cx + rx * refLat;
      const refZ = z + rz * refLat;
      if (i > 0) {
        arcS += Math.hypot(refX - prevX, refZ - prevZ);
      }
      prevX = refX;
      prevZ = refZ;

      for (let j = 0; j < profN; j++) {
        const [d, y, uM] = swProfile[j];
        const lat = side * (roadWidth * 0.5 + d);
        pos.push(cx + rx * lat, y, z + rz * lat);
        uvs.push(uM, arcS);
      }
    }

    for (let i = 0; i < swSegsL; i++) {
      for (let j = 0; j < profN - 1; j++) {
        const a = i * profN + j;
        const b = a + 1;
        const c = a + profN;
        const d = c + 1;
        if (side > 0) {
          idx.push(a, c, b, b, c, d);
        } else {
          idx.push(a, b, c, b, d, c);
        }
      }
    }

    // Close front & back diorama cross-section end caps cleanly
    const appendEndCap = (ringIdx: number, flipNormal: boolean) => {
      const base = pos.length / 3;
      const ringStart = ringIdx * profN;
      // Add duplicated cap vertices (sharp end-cap normals) + bottom baseline vertex
      const firstP = ringStart;
      pos.push(pos[firstP * 3], -0.1, pos[firstP * 3 + 2]);
      uvs.push(0, 0);
      for (let j = 0; j < profN; j++) {
        const src = ringStart + j;
        pos.push(pos[src * 3], pos[src * 3 + 1], pos[src * 3 + 2]);
        uvs.push(swProfile[j][0], pos[src * 3 + 1]);
      }
      for (let j = 0; j < profN - 1; j++) {
        const p0 = base;
        const p1 = base + 1 + j;
        const p2 = base + 1 + j + 1;
        if (flipNormal) idx.push(p0, p2, p1);
        else idx.push(p0, p1, p2);
      }
    };
    appendEndCap(0, side < 0);
    appendEndCap(swSegsL, side > 0);

    const swGeo = new THREE.BufferGeometry();
    swGeo.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
    swGeo.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
    swGeo.setIndex(idx);
    swGeo.computeVertexNormals();
    const sw = new THREE.Mesh(swGeo, sidewalkPbr.material);
    sw.castShadow = true;
    sw.receiveShadow = true;
    scene.add(sw);
    sidewalks.push(sw);
  }

  // Storefront concrete apron matching the poured sidewalk concrete (without a street curb beam)
  const porchPbr = createStreamablePbrSurface(texSidewalk, {
    tint: '#e4e2dc',
    normalScale: 1.15,
    bumpScale: 0.45,
    roughnessRange: [0.64, 0.92],
    metalness: 0.01,
    cavityRange: [0.84, 1.08],
    uvScale: [1 / 2.6, 1 / 2.6],
  });
  substrate.enhanceMaterial(porchPbr.material, {
    preset: 'concrete_sidewalk',
    heightNode: porchPbr.heightNode,
    sidewalkJoints: {
      slabLengthMeters: 1.65,
      curbWidthMeters: 0,
      sidewalkWidthMeters: 2.6,
      slabVariation: 0.45,
      broomFinishStrength: 0.4,
      edgeWear: 0.25,
    },
  });
  const porchApronGeo = applyMeterBoxUVs(new THREE.BoxGeometry(2.6, 0.26, 6.8, 12, 1, 24), 1.0);
  const porchApron = new THREE.Mesh(porchApronGeo, porchPbr.material);
  porchApron.position.set(7.25, 0.128, -1.0);
  porchApron.castShadow = true;
  porchApron.receiveShadow = true;
  scene.add(porchApron);

  substrate.captureSurfaceHeights([terrain, roadMesh, ...sidewalks, porchApron]);

  // 4. Brick townhouse + Slate Shingle roof + Woven Canvas storefront awning
  const wallPbr = createStreamablePbrSurface(texBrick, {
    tint: '#f5eae4',
    normalScale: 1.75,
    bumpScale: 0.9,
    roughnessRange: [0.68, 0.95],
    metalness: 0.0,
    cavityRange: [0.76, 1.12],
  });
  substrate.enhanceMaterial(wallPbr.material, {
    preset: 'building_wall',
    heightNode: wallPbr.heightNode,
  });
  const houseGeo = applyMeterBoxUVs(new THREE.BoxGeometry(6.5, 5.2, 7.2, 8, 4, 8), 2.4);
  const house = new THREE.Mesh(houseGeo, wallPbr.material);
  house.position.set(11.6, 2.6, -1.0);
  house.castShadow = true;
  house.receiveShadow = true;
  scene.add(house);

  const gableShape = new THREE.Shape();
  gableShape.moveTo(-3.25, 0);
  gableShape.lineTo(3.25, 0);
  gableShape.lineTo(0, 1.98);
  gableShape.closePath();
  const gableGeo = new THREE.ExtrudeGeometry(gableShape, { depth: 7.2, bevelEnabled: false });
  gableGeo.translate(0, 0, -3.6);
  gableGeo.computeVertexNormals();
  applyMeterBoxUVs(gableGeo, 2.4);
  const gableMesh = new THREE.Mesh(gableGeo, wallPbr.material);
  gableMesh.position.set(11.6, 5.2, -1.0);
  gableMesh.castShadow = true;
  gableMesh.receiveShadow = true;
  scene.add(gableMesh);

  const roofPbr = createStreamablePbrSurface(texRoofSlates, {
    tint: '#cfd8e2',
    normalScale: 1.85,
    bumpScale: 0.95,
    roughnessRange: [0.56, 0.90],
    metalness: 0.04,
    cavityRange: [0.74, 1.14],
  });
  substrate.enhanceMaterial(roofPbr.material, {
    preset: 'roof',
    snowDisplacementScale: 1.2,
    useEdgeTaper: true,
    heightNode: roofPbr.heightNode,
  });
  const roofGeoL = applySnowEdgeTaper(
    applyMeterBoxUVs(new THREE.BoxGeometry(4.4, 0.22, 7.8, 16, 1, 20), 2.8, { roofSlopeSign: 1 }),
    { taperDistanceMeters: 0.75, subdivideUpward: false },
  );
  const roofSlopeL = new THREE.Mesh(roofGeoL, roofPbr.material);
  roofSlopeL.position.set(9.9, 6.2, -1.0);
  roofSlopeL.rotation.z = 0.52;
  roofSlopeL.castShadow = true;
  roofSlopeL.receiveShadow = true;
  scene.add(roofSlopeL);

  const roofGeoR = applySnowEdgeTaper(
    applyMeterBoxUVs(new THREE.BoxGeometry(4.4, 0.22, 7.8, 16, 1, 20), 2.8, { roofSlopeSign: -1 }),
    { taperDistanceMeters: 0.75, subdivideUpward: false },
  );
  const roofSlopeR = new THREE.Mesh(roofGeoR, roofPbr.material);
  roofSlopeR.position.set(13.3, 6.2, -1.0);
  roofSlopeR.rotation.z = -0.52;
  roofSlopeR.castShadow = true;
  roofSlopeR.receiveShadow = true;
  scene.add(roofSlopeR);

  const awningPbr = createStreamablePbrSurface(texAwning, {
    tint: '#529ec4',
    normalScale: 1.35,
    bumpScale: 0.62,
    roughnessRange: [0.68, 0.92],
    metalness: 0.02,
    cavityRange: [0.84, 1.08],
  });
  substrate.enhanceMaterial(awningPbr.material, {
    preset: 'roof',
    snowDisplacementScale: 0.75,
    useEdgeTaper: true,
    heightNode: awningPbr.heightNode,
  });
  const awningGeo = applySnowEdgeTaper(
    applyMeterBoxUVs(new THREE.BoxGeometry(2.6, 0.14, 6.2, 10, 1, 16), 1.35, { roofSlopeSign: 1 }),
    { taperDistanceMeters: 0.55, subdivideUpward: false },
  );
  const awning = new THREE.Mesh(awningGeo, awningPbr.material);
  awning.position.set(7.4, 2.75, -1.0);
  awning.rotation.z = 0.22;
  awning.castShadow = true;
  awning.receiveShadow = true;
  scene.add(awning);

  // 5. Seamless triplanar mossy granite boulders
  const rockPbr = createStreamablePbrSurface(texRock, {
    tint: '#dde0d8',
    normalScale: 1.65,
    bumpScale: 0.85,
    roughnessRange: [0.72, 0.96],
    metalness: 0.02,
    cavityRange: [0.76, 1.12],
    triplanarTileMeters: 2.2,
  });
  substrate.enhanceMaterial(rockPbr.material, {
    preset: 'metal_prop',
    porosity: 0.75,
    snowDisplacementScale: 0.95,
    heightNode: rockPbr.heightNode,
  });
  for (const [rx, rz, rs] of [
    [-10.5, 4.5, 1.4],
    [-12.2, 2.2, 0.95],
    [-9.2, -6.5, 1.2],
  ]) {
    const rock = new THREE.Mesh(new THREE.IcosahedronGeometry(rs, 3), rockPbr.material);
    rock.position.set(rx, rs * 0.45, rz);
    rock.scale.set(1.25, 0.72, 1.05);
    rock.castShadow = true;
    rock.receiveShadow = true;
    scene.add(rock);
  }

  // Stylized parked car
  const carMat = new MeshStandardNodeMaterial({ color: '#b83b32', roughness: 0.24, metalness: 0.48 });
  substrate.enhanceMaterial(carMat, {
    preset: 'vehicle_body',
    snowWeight: 0.95,
    snowDisplacementScale: 0.9,
    useEdgeTaper: true,
  });
  const carGroup = new THREE.Group();
  const carZ = 2.0;
  const carRoadX = Math.sin(carZ * 0.1) * 2.2;
  carGroup.position.set(carRoadX - 2.45, 0, carZ);
  carGroup.rotation.y = Math.atan(Math.cos(carZ * 0.1) * 0.22);
  const carBodyGeo = applySnowEdgeTaper(new THREE.BoxGeometry(1.9, 0.72, 4.2, 10, 2, 16), {
    taperDistanceMeters: 0.38,
    subdivideUpward: false,
  });
  const carBody = new THREE.Mesh(carBodyGeo, carMat);
  carBody.position.set(0, 0.66, 0);
  carBody.castShadow = true;
  carBody.receiveShadow = true;
  carGroup.add(carBody);
  const carCabGeo = applySnowEdgeTaper(new THREE.BoxGeometry(1.65, 0.62, 2.1, 10, 2, 10), {
    taperDistanceMeters: 0.38,
    subdivideUpward: false,
  });
  const carCab = new THREE.Mesh(carCabGeo, carMat);
  carCab.position.set(0, 1.32, -0.4);
  carCab.castShadow = true;
  carCab.receiveShadow = true;
  carGroup.add(carCab);
  scene.add(carGroup);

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

  // Render first fully textured 512px frame immediately!
  syncLabels();
  controls.update();
  renderer.render(scene, camera);
  const firstFrameMs = Math.round(performance.now() - bootStart);

  let streamed4kCount = 0;
  let full4kMs = -1;

  (window as any).__WEBSUBSTRATE_DEMO__ = {
    isWebGPU,
    getTiming: () => ({
      firstFrameMs,
      streamed4kCount,
      totalMaterials: previewNames.length,
      is4kReady: streamed4kCount === previewNames.length,
      full4kMs,
    }),
    applyPreset,
    setState: (patch: Partial<SubstrateWeatherState>) => {
      substrate.setState(patch);
      syncLabels();
    },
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
  animate();

  // Stream full 4K (4096x4096) textures seamlessly in the background in visual priority order:
  // pipeline up to 3 off-main-thread ImageBitmap decodes concurrently while uploading 1 material
  // per animation frame so 60 FPS interaction never stutters and full 4K completes quickly!
  void (async () => {
    const queue = previewNames.map((name) => ({ name }));
    const inFlight = new Map<string, Promise<PackedPbrTextures>>();
    const maxConcurrent = 3;
    let nextFetchIdx = 0;
    const pumpFetches = () => {
      while (inFlight.size < maxConcurrent && nextFetchIdx < queue.length) {
        const name = queue[nextFetchIdx++].name;
        inFlight.set(name, loadPackedPbrSet(name, '4k', maxAniso));
      }
    };
    pumpFetches();

    for (const { name } of queue) {
      try {
        const full4k = await inFlight.get(name)!;
        inFlight.delete(name);
        pumpFetches();
        await nextAnimationFrame();
        const slot = slots.get(name)!;
        upgradeStreamableSlot(slot, full4k);
        streamed4kCount++;
        if (badge) {
          badge.textContent =
            streamed4kCount === previewNames.length
              ? `${backendLabel} · 4K PBR`
              : `${backendLabel} · 4K ${streamed4kCount}/${previewNames.length}`;
        }
      } catch (err) {
        inFlight.delete(name);
        pumpFetches();
        console.warn(`[WebSubstrate Demo] Failed to stream 4K ${name}:`, err);
      }
    }
    full4kMs = Math.round(performance.now() - bootStart);
  })();
}

initDemo().catch(console.error);
