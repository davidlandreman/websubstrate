import * as THREE from 'three';
import { texture, uniform } from 'three/tsl';
import type { Point2D } from './WorldSurfaceField';

export type DecalSurfaceMask = 'ground' | 'wall' | 'all';

const SURFACE_MASK_VALUE: Readonly<Record<DecalSurfaceMask, number>> = {
  ground: 0.0,
  wall: 1.0,
  all: 2.0,
};

/** UV sub-rectangle inside a decal PBR atlas (`[uMin, vMin, uSpan, vSpan]` in `[0, 1]`). */
export interface DecalAtlasRect {
  readonly u: number;
  readonly v: number;
  readonly w: number;
  readonly h: number;
}

/**
 * Helper to compute an exact `[u, v, w, h]` atlas sub-rect for a uniform grid atlas
 * (row 0 = top row of image when `flipY = true`, matching image editing coordinates).
 */
export function makeGridAtlasRect(
  col: number,
  rowFromTop: number,
  cols: number,
  rows: number,
  inset = 0.004,
): DecalAtlasRect {
  const cellW = 1 / cols;
  const cellH = 1 / rows;
  const u = col * cellW + inset;
  // OpenGL / Three.js V=1 is top of image, V=0 is bottom
  const v = 1 - (rowFromTop + 1) * cellH + inset;
  return {
    u,
    v,
    w: Math.max(0.001, cellW - inset * 2),
    h: Math.max(0.001, cellH - inset * 2),
  };
}

/** Optional PBR texture atlas bound to `WorldDecalSystem`. */
export interface SubstrateDecalAtlas {
  /** sRGB RGBA atlas: RGB = decal albedo, A = opacity mask. */
  readonly albedo: THREE.Texture;
  /** Optional linear OpenGL tangent-space normal atlas. */
  readonly normal?: THREE.Texture | null;
  /**
   * Optional linear packed PBR map:
   *   - R = micro-height `[0, 1]` (used for Height-Lerp wetness, puddles & snow!)
   *   - G = roughness `[0, 1]`
   *   - B = metalness `[0, 1]`
   *   - A = PBR roughness/metalness override strength `[0, 1]` (0 = inherit base surface, 1 = full override)
   */
  readonly rmh?: THREE.Texture | null;
}

/** Descriptor for a single world-space projected PBR decal box. */
export interface ProjectedDecalDesc {
  /** World-space center `(x, y, z)` in meters. */
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** Decal width along local X (meters, perpendicular to travel direction). */
  readonly width: number;
  /** Decal length along local Z (meters, along travel direction). */
  readonly length: number;
  /** Vertical projection box half-height in meters (default 0.35 m; prevents bleeding onto overhead awnings/roofs!). */
  readonly halfHeightY?: number;
  /** Rotation around world +Y in radians (0 = local +Z aligned with world +Z). */
  readonly yaw?: number;
  /** Atlas UV sub-rectangle (defaults to full `[0, 0, 1, 1]`). */
  readonly atlasRect?: DecalAtlasRect;
  /** Linear or hex RGB tint multiplier (default `#ffffff`). */
  readonly tint?: string | THREE.Color;
  /** Master decal opacity multiplier in `[0, 1]` (default `1.0`). */
  readonly opacity?: number;
  /** Tangent-space normal perturbation strength (0 = inherit road/base normal, 1.0 = full decal normal; default `0.75`). */
  readonly normalStrength?: number;
  /**
   * Signed micro-height bias added to `baseSlab.height` (e.g. `-0.28` for recessed storm drains
   * so rainwater & snow fill slots first; `+0.08` for proud thermoplastic paint / raised manhole rims).
   * Default `0.0`.
   */
  readonly heightBias?: number;
  /** Which surface orientations accept this decal (default `'ground'`, upward faces `ny > 0.55`). */
  readonly surface?: DecalSurfaceMask;
  /**
   * Resistance to road tire wear abrasion in `[0, 1]` (`0` = paint scuffs in wheel tracks,
   * `1` = iron manholes / fresh oil resist tire abrasion; default `0.35`).
   */
  readonly wearResistance?: number;
  /**
   * Real-world 3D Parallax Occlusion Mapping (POM) relief depth in meters driven by `rmh.r` height
   * (e.g. `0.0` for flat paint, `0.035` for cast-iron manholes, `0.08` for deep storm drain grates).
   * Default `0.0` (skips POM steps for zero overhead on flat markings).
   */
  readonly parallaxDepth?: number;
  /**
   * Directional heightfield micro-self-shadowing strength in `[0, 1]` along the live sun vector
   * (enhances 3D bump & recessed slot contrast; default `0.55` when `parallaxDepth > 0`, else `0.0`).
   */
  readonly shadowStrength?: number;
  /**
   * When `true`, this decal represents street wear & tear (alligator cracks, tar seams, potholes,
   * skid marks, asphalt repair patches) whose opacity scales dynamically with global `roadWear`!
   * Default `false`.
   */
  readonly wearDriven?: boolean;
  /**
   * Optional progressive `roadWear` onset threshold in `(0, 0.92]` (implies `wearDriven: true`).
   * At `roadWear < wearThreshold`, the decal is completely hidden (0% wear = pristine road);
   * above `wearThreshold`, it either fades in smoothly or snaps to 100% opaque when `wearHardCut: true`.
   * Default `0.06` when `wearDriven` is `true`, else `0.0` (always visible).
   */
  readonly wearThreshold?: number;
  /**
   * When `true` (with `wearThreshold` or `wearDriven`), the decal pops in cleanly at full opacity
   * (`step(wearThreshold, roadWear)`) rather than semi-transparently fading in — ideal for solid
   * asphalt repair patches and utility trench cuts! Default `false`.
   */
  readonly wearHardCut?: boolean;
  /**
   * Optional per-decal maximum draw distance in meters (`0` = inherit global `lod.decalCullMaxMeters`).
   * Lets small detail decals (manholes, drains, potholes, cracks: e.g. `65-85m`) fade and early-out
   * cleanly at bird's-eye city zoom while macro lane lines stay visible farther!
   */
  readonly maxDistance?: number;
}

export interface WallDecalDesc {
  /** World-space center `(x, y, z)` on or near the wall surface (meters). */
  readonly x: number;
  readonly y: number;
  readonly z: number;
  /** Horizontal width along the wall face in meters. */
  readonly width: number;
  /** Vertical height along the wall face in meters. */
  readonly height: number;
  /** Projection depth perpendicular to the wall in meters (default `0.45`; prevents bleeding through thin walls). */
  readonly depth?: number;
  /**
   * Outward wall normal XZ `(normalX, normalZ)` pointing away from the facade.
   * Mutually optional with `yaw` (`yaw = Math.atan2(normalX, normalZ)`).
   */
  readonly normalX?: number;
  readonly normalZ?: number;
  /** Outward facing yaw in radians (`0` = facing `+Z`, `PI/2` = facing `+X`). Ignored when `normalX`/`normalZ` are provided. */
  readonly yaw?: number;
  /** Atlas UV sub-rectangle (defaults to full `[0, 0, 1, 1]`). */
  readonly atlasRect?: DecalAtlasRect;
  /** Linear or hex RGB tint multiplier (default `#ffffff`). */
  readonly tint?: string | THREE.Color;
  /** Master decal opacity multiplier in `[0, 1]` (default `1.0`). */
  readonly opacity?: number;
  /** Tangent-space normal perturbation strength (default `0.75`). */
  readonly normalStrength?: number;
  /** Signed micro-height bias added to `baseSlab.height` (e.g. `-0.25` for recessed cracks). */
  readonly heightBias?: number;
  /** Optional 3D POM relief depth in meters (default `0.0`). */
  readonly parallaxDepth?: number;
  /** Optional directional micro-self-shadowing strength in `[0, 1]`. */
  readonly shadowStrength?: number;
  /** Optional per-decal maximum draw distance in meters (`0` = inherit global `decalCullMaxMeters`). */
  readonly maxDistance?: number;
}

export interface DecalRibbonOptions {
  /** World Y elevation of the ribbon surface (e.g. `0.05` for road surface). */
  readonly y: number;
  /** Lateral offset perpendicular to the polyline in meters (right = positive). */
  readonly lateralOffset?: number;
  /** Decal ribbon width across the road in meters. */
  readonly width: number;
  /** Length of each stamped segment / dash in meters. */
  readonly dashLength: number;
  /** Gap between consecutive dashes in meters (`0` for continuous solid lines). */
  readonly gapLength?: number;
  /** Slight longitudinal overlap for continuous lines to eliminate sub-pixel seams (default `0.06` when `gapLength === 0`). */
  readonly overlap?: number;
  /** Vertical projection half-height in meters (default `0.3`). */
  readonly halfHeightY?: number;
  readonly atlasRect?: DecalAtlasRect;
  readonly tint?: string | THREE.Color;
  readonly opacity?: number;
  readonly normalStrength?: number;
  readonly heightBias?: number;
  readonly wearResistance?: number;
}

export interface WorldDecalResources {
  /**
   * Unified sampler-free `RGBA32Float` DataTexture (`gridRes × (gridRes + decalRows)`):
   *   - Rows `[0 .. gridRes - 1]`: 2D spatial acceleration grid; each cell `(cx, cz)` stores up to 4
   *     overlapping decal indices `(s0, s1, s2, s3)` (`-1` = empty, `-2` in `s3` = cell overflow fallback).
   *   - Rows `[gridRes .. height - 1]`: packed decal records (`DECALS_PER_ROW = 8` decals/row × `5` texels).
   */
  readonly dataTexture: THREE.DataTexture;
  readonly albedoAtlasNode: any;
  readonly normalAtlasNode: any;
  readonly rmhAtlasNode: any;
  readonly uDecalCount: ReturnType<typeof uniform<'int'>>;
  readonly uHasAtlas: ReturnType<typeof uniform<'float'>>;
  readonly uHasNormalAtlas: ReturnType<typeof uniform<'float'>>;
  readonly uHasRmhAtlas: ReturnType<typeof uniform<'float'>>;
  /** `(minX, minZ, invSpanX, invSpanZ)` covering all active decals for instant AABB early-out & cell lookup. */
  readonly uGridBounds: ReturnType<typeof uniform<'vec4'>>;
  readonly gridRes: number;
  readonly decalsPerRow: number;
  readonly texelsPerDecal: number;
  readonly maxDecals: number;
}

export interface WorldDecalSystemOptions {
  /** Maximum simultaneous projected decals (default `128`). */
  readonly maxDecals?: number;
  /** Optional initial PBR decal atlas. */
  readonly atlas?: SubstrateDecalAtlas;
}

const GRID_RES = 64;
const TEXELS_PER_DECAL = 6;
const DECALS_PER_ROW = 10; // 10 * 6 = 60 <= 64 texels per row

interface DecalBoundsXZ {
  minX: number;
  maxX: number;
  minZ: number;
  maxZ: number;
}

function makeFallbackTex(rgba: [number, number, number, number], srgb: boolean): THREE.DataTexture {
  const tex = new THREE.DataTexture(new Uint8Array(rgba), 1, 1, THREE.RGBAFormat);
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

const tmpColor = new THREE.Color();

/**
 * GPU-driven projected PBR decal registry for `SubstrateSystem` with a built-in
 * **64×64 2D spatial acceleration grid** packed inside the same `RGBA32Float` DataTexture
 * (zero extra texture bindings, zero extra samplers!).
 *
 * Fragments outside the decal bounding box or in empty cells execute **0 decal iterations**
 * (O(1) early-out), while fragments under decals test only the 1–4 overlapping decals in their cell!
 */
export class WorldDecalSystem {
  readonly maxDecals: number;
  readonly resources: WorldDecalResources;

  private readonly data: Float32Array;
  private readonly texHeight: number;
  private readonly decalBounds: DecalBoundsXZ[] = [];
  private count = 0;
  private dirty = false;

  private readonly fallbackAlbedo = makeFallbackTex([255, 255, 255, 0], true);
  private readonly fallbackNormal = makeFallbackTex([128, 128, 255, 255], false);
  private readonly fallbackRmh = makeFallbackTex([128, 190, 0, 0], false);

  constructor(opts: WorldDecalSystemOptions = {}) {
    this.maxDecals = Math.max(1, Math.min(512, Math.floor(opts.maxDecals ?? 128)));
    const decalRows = Math.ceil(this.maxDecals / DECALS_PER_ROW);
    this.texHeight = GRID_RES + decalRows;
    this.data = new Float32Array(GRID_RES * this.texHeight * 4);

    // Initialize spatial grid cells to empty (-1)
    this.clearGridCells();

    const dataTex = new THREE.DataTexture(
      this.data,
      GRID_RES,
      this.texHeight,
      THREE.RGBAFormat,
      THREE.FloatType,
    );
    dataTex.colorSpace = THREE.NoColorSpace;
    dataTex.wrapS = THREE.ClampToEdgeWrapping;
    dataTex.wrapT = THREE.ClampToEdgeWrapping;
    dataTex.minFilter = THREE.NearestFilter;
    dataTex.magFilter = THREE.NearestFilter;
    dataTex.generateMipmaps = false;
    dataTex.needsUpdate = true;

    const makeSlot = (tex: THREE.Texture) => {
      const n = texture(tex);
      n.mergeable = false;
      return n;
    };

    this.resources = {
      dataTexture: dataTex,
      albedoAtlasNode: makeSlot(this.fallbackAlbedo),
      normalAtlasNode: makeSlot(this.fallbackNormal),
      rmhAtlasNode: makeSlot(this.fallbackRmh),
      uDecalCount: uniform(0, 'int'),
      uHasAtlas: uniform(0.0),
      uHasNormalAtlas: uniform(0.0),
      uHasRmhAtlas: uniform(0.0),
      uGridBounds: uniform(new THREE.Vector4(1e6, 1e6, 1.0, 1.0)),
      gridRes: GRID_RES,
      decalsPerRow: DECALS_PER_ROW,
      texelsPerDecal: TEXELS_PER_DECAL,
      maxDecals: this.maxDecals,
    };

    if (opts.atlas) {
      this.setAtlas(opts.atlas);
    }
  }

  private clearGridCells(): void {
    const gridFloats = GRID_RES * GRID_RES * 4;
    this.data.fill(-1.0, 0, gridFloats);
  }

  /** Bind or clear the PBR decal texture atlas dynamically with ZERO WebGPU shader recompiles. */
  setAtlas(atlas: SubstrateDecalAtlas | null): void {
    const r = this.resources;
    r.albedoAtlasNode.value = atlas?.albedo ?? this.fallbackAlbedo;
    r.normalAtlasNode.value = atlas?.normal ?? this.fallbackNormal;
    r.rmhAtlasNode.value = atlas?.rmh ?? this.fallbackRmh;
    r.uHasAtlas.value = atlas?.albedo ? 1.0 : 0.0;
    r.uHasNormalAtlas.value = atlas?.normal ? 1.0 : 0.0;
    r.uHasRmhAtlas.value = atlas?.rmh ? 1.0 : 0.0;
  }

  /** Number of decals currently registered. */
  getCount(): number {
    return this.count;
  }

  /** Remove all decals (call `commit()` to sync to GPU). */
  clear(): void {
    this.count = 0;
    this.decalBounds.length = 0;
    this.dirty = true;
  }

  /** Add a single oriented projected PBR decal box. Returns its index, or `-1` if full. */
  addDecal(desc: ProjectedDecalDesc): number {
    if (this.count >= this.maxDecals) return -1;
    const w = Math.max(0.02, desc.width);
    const l = Math.max(0.02, desc.length);
    const hy = Math.max(0.02, desc.halfHeightY ?? 0.35);
    const yaw = desc.yaw ?? 0;
    const cosY = Math.cos(yaw);
    const sinY = Math.sin(yaw);
    const rect = desc.atlasRect ?? { u: 0, v: 0, w: 1, h: 1 };

    if (desc.tint instanceof THREE.Color) {
      tmpColor.copy(desc.tint);
    } else if (typeof desc.tint === 'string') {
      tmpColor.set(desc.tint);
    } else {
      tmpColor.setRGB(1, 1, 1);
    }

    const opacity = clamp01(desc.opacity ?? 1.0);
    const normalStrength = Math.max(0, Math.min(3.0, desc.normalStrength ?? 0.75));
    const heightBias = Math.max(-0.5, Math.min(0.5, desc.heightBias ?? 0.0));
    const surfaceMask = SURFACE_MASK_VALUE[desc.surface ?? 'ground'];
    const wearResist = clamp01(desc.wearResistance ?? 0.35);
    const parallaxDepth = Math.max(0, Math.min(0.25, desc.parallaxDepth ?? 0.0));
    const shadowStrength = clamp01(desc.shadowStrength ?? (parallaxDepth > 0.001 ? 0.55 : 0.0));

    const idx = this.count++;
    const row = GRID_RES + Math.floor(idx / DECALS_PER_ROW);
    const colBase = (idx % DECALS_PER_ROW) * TEXELS_PER_DECAL;
    const o = (row * GRID_RES + colBase) * 4;
    const d = this.data;

    // Texel 0: (centerX, centerY, centerZ, invHalfHeightY)
    d[o + 0] = desc.x;
    d[o + 1] = desc.y;
    d[o + 2] = desc.z;
    d[o + 3] = 1.0 / hy;

    // Texel 1: (invHalfW, invHalfL, cosYaw, sinYaw)
    d[o + 4] = 2.0 / w;
    d[o + 5] = 2.0 / l;
    d[o + 6] = cosY;
    d[o + 7] = sinY;

    // Texel 2: (uvMinX, uvMinY, uvSpanX, uvSpanY)
    d[o + 8] = rect.u;
    d[o + 9] = rect.v;
    d[o + 10] = rect.w;
    d[o + 11] = rect.h;

    // Texel 3: (tintR, tintG, tintB, opacity)
    d[o + 12] = tmpColor.r;
    d[o + 13] = tmpColor.g;
    d[o + 14] = tmpColor.b;
    d[o + 15] = opacity;

    // Texel 4: (normalStrength, heightBias, surfaceMask, wearResistance)
    d[o + 16] = normalStrength;
    d[o + 17] = heightBias;
    d[o + 18] = surfaceMask;
    d[o + 19] = wearResist;

    // Texel 5: (parallaxDepthMeters, shadowStrength, signedWearThreshold, perDecalMaxDistance)
    // signedWearThreshold: 0 -> permanent; >0 -> smooth onset; <0 -> binary full-opacity pop at |t|!
    // perDecalMaxDistance: 0 -> use global decalCullMaxMeters; >0 -> fade & skip beyond distance (m)!
    const absThresh =
      desc.wearThreshold !== undefined && desc.wearThreshold > 0
        ? Math.max(0.02, Math.min(0.92, desc.wearThreshold))
        : desc.wearDriven
          ? 0.06
          : 0.0;
    const signedThresh = absThresh > 0 && desc.wearHardCut ? -absThresh : absThresh;
    const perDecalMaxDist =
      desc.maxDistance !== undefined && Number.isFinite(desc.maxDistance) && desc.maxDistance > 0
        ? Math.max(5.0, desc.maxDistance)
        : 0.0;
    d[o + 20] = parallaxDepth;
    d[o + 21] = shadowStrength;
    d[o + 22] = signedThresh;
    d[o + 23] = perDecalMaxDist;

    // Conservative rotated world-XZ bounding box for spatial grid binning
    const absCos = Math.abs(cosY);
    const absSin = Math.abs(sinY);
    const extX = 0.5 * (w * absCos + l * absSin) + 0.04;
    const extZ = 0.5 * (w * absSin + l * absCos) + 0.04;
    this.decalBounds[idx] = {
      minX: desc.x - extX,
      maxX: desc.x + extX,
      minZ: desc.z - extZ,
      maxZ: desc.z + extZ,
    };

    this.dirty = true;
    return idx;
  }

  /**
   * Add a vertical projected PBR wall decal (building cracks, water stains, grime streaks,
   * posters, signage) mapped cleanly in `(horizontalAlongWall, verticalY)` coordinates on
   * any arbitrarily rotated facade. Returns its index, or `-1` if full.
   */
  addWallDecal(desc: WallDecalDesc): number {
    let yaw = desc.yaw ?? 0;
    if (desc.normalX !== undefined || desc.normalZ !== undefined) {
      const nx = desc.normalX ?? 0;
      const nz = desc.normalZ ?? 1;
      if (nx * nx + nz * nz > 1e-8) {
        yaw = Math.atan2(nx, nz);
      }
    }
    return this.addDecal({
      x: desc.x,
      y: desc.y,
      z: desc.z,
      width: desc.width,
      length: Math.max(0.06, desc.depth ?? 0.45),
      halfHeightY: Math.max(0.04, desc.height * 0.5),
      yaw,
      atlasRect: desc.atlasRect,
      tint: desc.tint,
      opacity: desc.opacity,
      normalStrength: desc.normalStrength ?? 0.75,
      heightBias: desc.heightBias ?? 0.0,
      surface: 'wall',
      wearResistance: 1.0,
      parallaxDepth: desc.parallaxDepth ?? 0.0,
      shadowStrength: desc.shadowStrength,
      maxDistance: desc.maxDistance,
    });
  }

  /**
   * Stamp a dashed or continuous road-marking ribbon along an arbitrary 2D curved polyline
   * with automatic tangent-aligned yaw and optional lateral lane offset!
   */
  stampRibbon(points: readonly Point2D[], opts: DecalRibbonOptions): number {
    if (points.length < 2) return 0;
    const latOff = opts.lateralOffset ?? 0;
    const dashLen = Math.max(0.2, opts.dashLength);
    const gapLen = Math.max(0, opts.gapLength ?? 0);
    const overlap = opts.overlap ?? (gapLen === 0 ? 0.08 : 0);
    const stepLen = dashLen + gapLen;

    const samples: Array<{ x: number; z: number; tx: number; tz: number; s: number }> = [];
    let totalLen = 0;
    for (let i = 0; i < points.length; i++) {
      const prev = points[Math.max(0, i - 1)];
      const next = points[Math.min(points.length - 1, i + 1)];
      const dx = next.x - prev.x;
      const dz = next.z - prev.z;
      const tLen = Math.hypot(dx, dz) || 1;
      const tx = dx / tLen;
      const tz = dz / tLen;
      const rx = -tz;
      const rz = tx;
      const x = points[i].x + rx * latOff;
      const z = points[i].z + rz * latOff;
      if (i > 0) {
        const p = samples[i - 1];
        totalLen += Math.hypot(x - p.x, z - p.z);
      }
      samples.push({ x, z, tx, tz, s: totalLen });
    }
    if (totalLen < 0.05) return 0;

    const sampleAt = (dist: number) => {
      const clamped = Math.max(0, Math.min(totalLen, dist));
      let lo = 0;
      let hi = samples.length - 1;
      while (lo + 1 < hi) {
        const mid = (lo + hi) >> 1;
        if (samples[mid].s <= clamped) lo = mid;
        else hi = mid;
      }
      const a = samples[lo];
      const b = samples[hi];
      const span = Math.max(1e-5, b.s - a.s);
      const t = (clamped - a.s) / span;
      const tx = a.tx + (b.tx - a.tx) * t;
      const tz = a.tz + (b.tz - a.tz) * t;
      const tLen = Math.hypot(tx, tz) || 1;
      return {
        x: a.x + (b.x - a.x) * t,
        z: a.z + (b.z - a.z) * t,
        yaw: Math.atan2(tx / tLen, tz / tLen),
      };
    };

    let added = 0;
    for (let d = dashLen * 0.5; d < totalLen - 0.1; d += stepLen) {
      const p = sampleAt(d);
      const idx = this.addDecal({
        x: p.x,
        y: opts.y,
        z: p.z,
        width: opts.width,
        length: dashLen + overlap,
        halfHeightY: opts.halfHeightY ?? 0.3,
        yaw: p.yaw,
        atlasRect: opts.atlasRect,
        tint: opts.tint,
        opacity: opts.opacity,
        normalStrength: opts.normalStrength ?? 0.15,
        heightBias: opts.heightBias ?? 0.04,
        surface: 'ground',
        wearResistance: opts.wearResistance ?? 0.2,
      });
      if (idx < 0) break;
      added++;
    }
    return added;
  }

  /**
   * Rebuilds the 64×64 2D spatial acceleration grid and uploads all decals to the GPU DataTexture.
   */
  commit(): void {
    if (!this.dirty) return;
    this.dirty = false;
    this.resources.uDecalCount.value = this.count;

    this.clearGridCells();

    if (this.count === 0) {
      this.resources.uGridBounds.value.set(1e6, 1e6, 1.0, 1.0);
      this.resources.dataTexture.needsUpdate = true;
      return;
    }

    // 1. Compute tight world-XZ AABB over all registered decals
    let minX = Infinity;
    let maxX = -Infinity;
    let minZ = Infinity;
    let maxZ = -Infinity;
    for (let i = 0; i < this.count; i++) {
      const b = this.decalBounds[i];
      if (b.minX < minX) minX = b.minX;
      if (b.maxX > maxX) maxX = b.maxX;
      if (b.minZ < minZ) minZ = b.minZ;
      if (b.maxZ > maxZ) maxZ = b.maxZ;
    }
    const pad = 0.2;
    minX -= pad;
    maxX += pad;
    minZ -= pad;
    maxZ += pad;
    const spanX = Math.max(1.0, maxX - minX);
    const spanZ = Math.max(1.0, maxZ - minZ);
    const invSpanX = 1.0 / spanX;
    const invSpanZ = 1.0 / spanZ;
    this.resources.uGridBounds.value.set(minX, minZ, invSpanX, invSpanZ);

    // 2. Rasterize each decal's conservative XZ bounds into the 64×64 spatial grid
    const d = this.data;
    const maxCell = GRID_RES - 1;
    for (let i = 0; i < this.count; i++) {
      const b = this.decalBounds[i];
      const cx0 = Math.max(0, Math.min(maxCell, Math.floor((b.minX - minX) * invSpanX * GRID_RES)));
      const cx1 = Math.max(0, Math.min(maxCell, Math.floor((b.maxX - minX) * invSpanX * GRID_RES)));
      const cz0 = Math.max(0, Math.min(maxCell, Math.floor((b.minZ - minZ) * invSpanZ * GRID_RES)));
      const cz1 = Math.max(0, Math.min(maxCell, Math.floor((b.maxZ - minZ) * invSpanZ * GRID_RES)));

      for (let cz = cz0; cz <= cz1; cz++) {
        const rowBase = cz * GRID_RES;
        for (let cx = cx0; cx <= cx1; cx++) {
          const cellOff = (rowBase + cx) * 4;
          if (d[cellOff + 3] < -1.5) continue; // Already marked overflow
          if (d[cellOff + 0] < -0.5) {
            d[cellOff + 0] = i;
          } else if (d[cellOff + 1] < -0.5) {
            d[cellOff + 1] = i;
          } else if (d[cellOff + 2] < -0.5) {
            d[cellOff + 2] = i;
          } else if (d[cellOff + 3] < -0.5) {
            d[cellOff + 3] = i;
          } else {
            // >4 decals overlap this exact cell: mark overflow sentinel (-2.0) for exact linear fallback
            d[cellOff + 3] = -2.0;
          }
        }
      }
    }

    this.resources.dataTexture.needsUpdate = true;
  }

  /** Diagnostic helper: inspect spatial grid occupancy & overflow stats (for tests & profiling). */
  getSpatialGridStats(): { occupiedCells: number; overflowCells: number; totalCells: number; maxPerCell: number } {
    const d = this.data;
    const totalCells = GRID_RES * GRID_RES;
    let occupiedCells = 0;
    let overflowCells = 0;
    let maxPerCell = 0;
    for (let i = 0; i < totalCells; i++) {
      const o = i * 4;
      if (d[o + 3] < -1.5) {
        occupiedCells++;
        overflowCells++;
        maxPerCell = 5;
        continue;
      }
      let n = 0;
      if (d[o + 0] >= -0.5) n++;
      if (d[o + 1] >= -0.5) n++;
      if (d[o + 2] >= -0.5) n++;
      if (d[o + 3] >= -0.5) n++;
      if (n > 0) occupiedCells++;
      if (n > maxPerCell) maxPerCell = n;
    }
    return { occupiedCells, overflowCells, totalCells, maxPerCell };
  }

  dispose(): void {
    this.resources.dataTexture.dispose();
    this.fallbackAlbedo.dispose();
    this.fallbackNormal.dispose();
    this.fallbackRmh.dispose();
  }
}

function clamp01(v: number): number {
  return Number.isFinite(v) ? (v < 0 ? 0 : v > 1 ? 1 : v) : 0;
}
