import * as THREE from 'three';
import { clamp, texture, uniform, vec2 } from 'three/tsl';

export type SurfaceFieldChannel = 0 | 1 | 2 | 3;

export const SURFACE_FIELD_CHANNELS = {
  /** R: Plowed / traffic snow clearance [0 = full snow, 1 = cleared lane]. Edge gradient creates snow berms! */
  PLOWED: 0 as SurfaceFieldChannel,
  /** G: Road tire-track wear & asphalt polishing [0 = fresh, 1 = heavily worn wheel path]. */
  TIRE_WEAR: 1 as SurfaceFieldChannel,
  /** B: Puddle drainage basin / moisture accumulation [0 = dry crown, 1 = deep puddle basin]. */
  PUDDLE_BASIN: 2 as SurfaceFieldChannel,
  /** A: Overhead shelter / roof / tree canopy mask [0 = open sky, 1 = sheltered from snow & rain]. */
  SHELTER: 3 as SurfaceFieldChannel,
} as const;

export interface WorldSurfaceFieldOptions {
  /** Texture resolution (square power-of-two, default 512). */
  readonly resolution?: number;
  /** World-space minimum X coordinate (meters, default -260). */
  readonly minX?: number;
  /** World-space minimum Z coordinate (meters, default -260). */
  readonly minZ?: number;
  /** World-space square span in meters (default 520). */
  readonly spanMeters?: number;
}

export interface WorldSurfaceFieldResources {
  readonly texture: THREE.DataTexture;
  readonly texNode: any;
  /** vec4(minX, minZ, 1 / spanMeters, 1 / spanMeters) */
  readonly uBounds: ReturnType<typeof uniform<'vec4'>>;
  /** vec2(1 / resolution, spanMeters / resolution) */
  readonly uTexelInfo: ReturnType<typeof uniform<'vec2'>>;
  readonly uHasField: ReturnType<typeof uniform<'float'>>;
}

export interface Point2D {
  readonly x: number;
  readonly z: number;
}

/**
 * Reusable 2D World-Space Runtime Virtual Texture (RVT) Surface Field for WebSubstrate.
 *
 * Runs 100% headlessly in Node/Vitest (zero DOM canvas dependency) and uploads to WebGPU
 * as a single RGBA8 linear DataTexture sampled across roads, buildings, terrain, and Webnite props:
 *   - R: Plowed lane / snow clearance mask (boundary gradient naturally forms 3D snow berms!)
 *   - G: Driving-lane tire track wear & asphalt polishing
 *   - B: Low-lying puddle drainage basins
 *   - A: Overhead shelter / awning / bridge cover mask
 */
export class WorldSurfaceField {
  readonly resolution: number;
  readonly minX: number;
  readonly minZ: number;
  readonly spanMeters: number;
  readonly resources: WorldSurfaceFieldResources;

  private readonly data: Uint8Array;
  private dirty = false;

  constructor(opts: WorldSurfaceFieldOptions = {}) {
    this.resolution = opts.resolution ?? 512;
    this.minX = opts.minX ?? -260;
    this.minZ = opts.minZ ?? -260;
    this.spanMeters = Math.max(1, opts.spanMeters ?? 520);

    this.data = new Uint8Array(this.resolution * this.resolution * 4);

    const tex = new THREE.DataTexture(
      this.data,
      this.resolution,
      this.resolution,
      THREE.RGBAFormat,
    );
    tex.colorSpace = THREE.NoColorSpace;
    tex.wrapS = THREE.ClampToEdgeWrapping;
    tex.wrapT = THREE.ClampToEdgeWrapping;
    tex.magFilter = THREE.LinearFilter;
    tex.minFilter = THREE.LinearFilter;
    tex.generateMipmaps = false;
    tex.needsUpdate = true;

    this.resources = {
      texture: tex,
      texNode: texture(tex),
      uBounds: uniform(
        new THREE.Vector4(this.minX, this.minZ, 1 / this.spanMeters, 1 / this.spanMeters),
      ),
      uTexelInfo: uniform(
        new THREE.Vector2(1 / this.resolution, this.spanMeters / this.resolution),
      ),
      uHasField: uniform(0.0),
    };
  }

  /** Reset all 4 channels to `[r, g, b, a]` in [0, 1]. */
  clear(r = 0, g = 0, b = 0, a = 0): void {
    const rb = Math.max(0, Math.min(255, Math.round(r * 255)));
    const gb = Math.max(0, Math.min(255, Math.round(g * 255)));
    const bb = Math.max(0, Math.min(255, Math.round(b * 255)));
    const ab = Math.max(0, Math.min(255, Math.round(a * 255)));
    const d = this.data;
    for (let i = 0; i < d.length; i += 4) {
      d[i + 0] = rb;
      d[i + 1] = gb;
      d[i + 2] = bb;
      d[i + 3] = ab;
    }
    this.dirty = true;
  }

  /**
   * Stamp a smooth circular brush into a single channel (uses max-blend by default
   * so overlapping strokes never blow out or create seams).
   */
  stampCircle(
    cx: number,
    cz: number,
    radiusMeters: number,
    channel: SurfaceFieldChannel,
    intensity = 1.0,
    edgeSoftness = 0.35,
  ): void {
    if (radiusMeters <= 0 || intensity <= 0) return;
    const invSpan = this.resolution / this.spanMeters;
    const uCenter = (cx - this.minX) * invSpan;
    const vCenter = (cz - this.minZ) * invSpan;
    const rPx = radiusMeters * invSpan;

    const px0 = Math.max(0, Math.floor(uCenter - rPx - 1));
    const px1 = Math.min(this.resolution - 1, Math.ceil(uCenter + rPx + 1));
    const pz0 = Math.max(0, Math.floor(vCenter - rPx - 1));
    const pz1 = Math.min(this.resolution - 1, Math.ceil(vCenter + rPx + 1));

    const inner = Math.max(0, radiusMeters * (1 - Math.max(0.01, Math.min(1, edgeSoftness))));
    const denom = Math.max(1e-4, radiusMeters - inner);
    const cellMeters = this.spanMeters / this.resolution;
    const d = this.data;

    for (let py = pz0; py <= pz1; py++) {
      const wz = this.minZ + (py + 0.5) * cellMeters;
      const dz = wz - cz;
      for (let px = px0; px <= px1; px++) {
        const wx = this.minX + (px + 0.5) * cellMeters;
        const dx = wx - cx;
        const dist = Math.hypot(dx, dz);
        if (dist >= radiusMeters) continue;
        const t = dist <= inner ? 1.0 : 1.0 - (dist - inner) / denom;
        const smooth = t * t * (3 - 2 * t);
        const val = Math.min(255, Math.round(smooth * intensity * 255));
        const off = (py * this.resolution + px) * 4 + channel;
        if (val > d[off]) {
          d[off] = val;
        }
      }
    }
    this.dirty = true;
  }

  /**
   * Stamp a smooth ribbon along a 2D polyline (ideal for curved road lanes, plowed snow paths,
   * dual tire-wear tracks, and curb puddle channels).
   */
  stampPolyline(
    points: readonly Point2D[],
    halfWidthMeters: number,
    channel: SurfaceFieldChannel,
    intensity = 1.0,
    edgeSoftness = 0.48,
  ): void {
    if (points.length < 2 || halfWidthMeters <= 0 || intensity <= 0) return;
    const invSpan = this.resolution / this.spanMeters;
    const cellMeters = this.spanMeters / this.resolution;
    const padMeters = halfWidthMeters + cellMeters;
    const inner = Math.max(0, halfWidthMeters * (1 - Math.max(0.02, Math.min(1, edgeSoftness))));
    const denom = Math.max(1e-4, halfWidthMeters - inner);
    const d = this.data;

    for (let s = 0; s < points.length - 1; s++) {
      const a = points[s];
      const b = points[s + 1];
      const segDx = b.x - a.x;
      const segDz = b.z - a.z;
      const segLenSq = segDx * segDx + segDz * segDz;
      if (segLenSq < 1e-6) continue;

      const minWx = Math.min(a.x, b.x) - padMeters;
      const maxWx = Math.max(a.x, b.x) + padMeters;
      const minWz = Math.min(a.z, b.z) - padMeters;
      const maxWz = Math.max(a.z, b.z) + padMeters;

      const px0 = Math.max(0, Math.floor((minWx - this.minX) * invSpan));
      const px1 = Math.min(this.resolution - 1, Math.ceil((maxWx - this.minX) * invSpan));
      const pz0 = Math.max(0, Math.floor((minWz - this.minZ) * invSpan));
      const pz1 = Math.min(this.resolution - 1, Math.ceil((maxWz - this.minZ) * invSpan));

      for (let py = pz0; py <= pz1; py++) {
        const wz = this.minZ + (py + 0.5) * cellMeters;
        for (let px = px0; px <= px1; px++) {
          const wx = this.minX + (px + 0.5) * cellMeters;
          const proj = Math.max(
            0,
            Math.min(1, ((wx - a.x) * segDx + (wz - a.z) * segDz) / segLenSq),
          );
          const cx = a.x + segDx * proj;
          const cz = a.z + segDz * proj;
          const dist = Math.hypot(wx - cx, wz - cz);
          if (dist >= halfWidthMeters) continue;

          const t = dist <= inner ? 1.0 : 1.0 - (dist - inner) / denom;
          const smooth = t * t * (3 - 2 * t);
          const val = Math.min(255, Math.round(smooth * intensity * 255));
          const off = (py * this.resolution + px) * 4 + channel;
          if (val > d[off]) {
            d[off] = val;
          }
        }
      }
    }
    this.dirty = true;
  }

  /**
   * Stamp a filled 2D polygon into a channel (useful for plowed plazas/parking lots
   * or sheltered canopies/overhangs), with smooth edge feathering in meters so snowbanks
   * and wetness transitions taper organically instead of forming jagged stair-steps.
   */
  stampPolygon(
    poly: readonly Point2D[],
    channel: SurfaceFieldChannel,
    intensity = 1.0,
    featherMeters = 0.65,
  ): void {
    if (poly.length < 3 || intensity <= 0) return;
    let minWx = Infinity;
    let maxWx = -Infinity;
    let minWz = Infinity;
    let maxWz = -Infinity;
    for (const p of poly) {
      if (p.x < minWx) minWx = p.x;
      if (p.x > maxWx) maxWx = p.x;
      if (p.z < minWz) minWz = p.z;
      if (p.z > maxWz) maxWz = p.z;
    }

    const feather = Math.max(0, featherMeters);
    const invSpan = this.resolution / this.spanMeters;
    const cellMeters = this.spanMeters / this.resolution;
    const pad = feather * 0.5 + cellMeters;
    const px0 = Math.max(0, Math.floor((minWx - pad - this.minX) * invSpan));
    const px1 = Math.min(this.resolution - 1, Math.ceil((maxWx + pad - this.minX) * invSpan));
    const pz0 = Math.max(0, Math.floor((minWz - pad - this.minZ) * invSpan));
    const pz1 = Math.min(this.resolution - 1, Math.ceil((maxWz + pad - this.minZ) * invSpan));

    const maxIntensity = Math.min(1, intensity);
    const d = this.data;
    const n = poly.length;

    for (let py = pz0; py <= pz1; py++) {
      const wz = this.minZ + (py + 0.5) * cellMeters;
      for (let px = px0; px <= px1; px++) {
        const wx = this.minX + (px + 0.5) * cellMeters;
        let inside = false;
        let minEdgeDistSq = Infinity;
        for (let i = 0, j = n - 1; i < n; j = i++) {
          const pi = poly[i];
          const pj = poly[j];
          if (
            pi.z > wz !== pj.z > wz &&
            wx < ((pj.x - pi.x) * (wz - pi.z)) / (pj.z - pi.z + 1e-12) + pi.x
          ) {
            inside = !inside;
          }
          if (feather > 1e-4) {
            const edx = pi.x - pj.x;
            const edz = pi.z - pj.z;
            const lenSq = edx * edx + edz * edz;
            const proj =
              lenSq > 1e-10
                ? Math.max(0, Math.min(1, ((wx - pj.x) * edx + (wz - pj.z) * edz) / lenSq))
                : 0;
            const cx = pj.x + edx * proj;
            const cz = pj.z + edz * proj;
            const d2 = (wx - cx) * (wx - cx) + (wz - cz) * (wz - cz);
            if (d2 < minEdgeDistSq) minEdgeDistSq = d2;
          }
        }

        let mask: number;
        if (feather <= 1e-4) {
          if (!inside) continue;
          mask = 1.0;
        } else {
          const signedDist = (inside ? 1 : -1) * Math.sqrt(minEdgeDistSq);
          // Smoothly ramp across [-0.35 * feather, +0.65 * feather] around the polygon boundary
          const t = (signedDist + feather * 0.35) / feather;
          if (t <= 0) continue;
          const clamped = t >= 1 ? 1 : t;
          mask = clamped * clamped * (3 - 2 * clamped);
        }

        const val = Math.min(255, Math.round(mask * maxIntensity * 255));
        const off = (py * this.resolution + px) * 4 + channel;
        if (val > d[off]) {
          d[off] = val;
        }
      }
    }
    this.dirty = true;
  }

  /** Commit stamped changes to the GPU DataTexture. */
  commit(): void {
    if (!this.dirty) return;
    this.dirty = false;
    this.resources.uHasField.value = 1.0;
    this.resources.texture.needsUpdate = true;
  }

  /** CPU diagnostic readback of normalized [r, g, b, a] at world (x, z). */
  sampleCPU(x: number, z: number): { plowed: number; tireWear: number; puddleBasin: number; shelter: number } {
    const u = Math.max(0, Math.min(0.9999, (x - this.minX) / this.spanMeters));
    const v = Math.max(0, Math.min(0.9999, (z - this.minZ) / this.spanMeters));
    const px = Math.floor(u * this.resolution);
    const py = Math.floor(v * this.resolution);
    const off = (py * this.resolution + px) * 4;
    return {
      plowed: this.data[off + 0] / 255,
      tireWear: this.data[off + 1] / 255,
      puddleBasin: this.data[off + 2] / 255,
      shelter: this.data[off + 3] / 255,
    };
  }

  /** TSL helper: sample this WorldSurfaceField at a world XZ coordinate (`vec2`) via explicit mip 0 (legal inside any `If`). */
  sampleNode(worldXZ: any): any {
    const uvCoord = clamp(
      worldXZ.sub(this.resources.uBounds.xy).mul(this.resources.uBounds.zw),
      vec2(0.002),
      vec2(0.998),
    );
    return this.resources.texNode.sample(uvCoord).level(0).mul(this.resources.uHasField);
  }

  dispose(): void {
    this.resources.texture.dispose();
  }
}
