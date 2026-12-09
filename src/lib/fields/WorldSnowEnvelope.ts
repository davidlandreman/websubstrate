import * as THREE from 'three';
import { clamp, min, texture, uniform, vec2 } from 'three/tsl';

export interface WorldSnowEnvelopeOptions {
  /** Texture resolution (square, default 256). */
  readonly resolution?: number;
  /** World-space minimum X coordinate (meters, default -260). */
  readonly minX?: number;
  /** World-space minimum Z coordinate (meters, default -260). */
  readonly minZ?: number;
  /** World-space square span in meters (default 520). */
  readonly spanMeters?: number;
}

export interface SnowEnvelopeCaptureOptions {
  /** Minimum upward triangle face normal Y to include in the ground snow envelope (default 0.45). */
  readonly minNormalY?: number;
  /**
   * Maximum height step (meters) smoothed across by snow diffusion (default 1.25).
   * Steps up to ~50% of this value (curbs, sidewalks, gutters, ditches) receive full Gaussian
   * averaging as snow deepens, while taller vertical walls/cliffs above this limit stay crisp.
   */
  readonly maxStepMeters?: number;
  /** Optional world-space Y ceiling; triangles above this height (e.g. tall roofs/awnings) are ignored. */
  readonly maxHeightMeters?: number;
  /** Medium diffusion radius in meters for moderate snowfall (default 0.75). */
  readonly mediumBlurMeters?: number;
  /** Wide diffusion radius in meters for deep snowfall (default 1.9). */
  readonly wideBlurMeters?: number;
}

export interface WorldSnowEnvelopeResources {
  readonly texture: THREE.DataTexture;
  readonly texNode: any;
  /** vec4(minX, minZ, 1 / spanMeters, 1 / spanMeters) */
  readonly uBounds: ReturnType<typeof uniform<'vec4'>>;
  /** vec2(1 / resolution, spanMeters / resolution) */
  readonly uTexelInfo: ReturnType<typeof uniform<'vec2'>>;
  readonly uHasEnvelope: ReturnType<typeof uniform<'float'>>;
}

/**
 * Multi-scale World-Space Diffused Snow Height Envelope for WebSubstrate.
 *
 * Captures rigid underlying ground/road/sidewalk/curb heights into a compact RGBA16F DataTexture
 * and precomputes height-clamped Gaussian diffusion at medium and wide radii:
 *   - R: Crisp underlying surface height `H_base(x, z)`
 *   - G: Medium-smoothed height envelope `H_med(x, z)` (softens curbs & seams in moderate snow)
 *   - B: Wide-smoothed height envelope `H_wide(x, z)` (averages curbs, steps & ditches in deep snow)
 *   - A: Validity mask (1 inside captured geometry, 0 outside)
 *
 * Runs 100% headlessly in Node/Vitest (zero DOM or extra render-pass dependency) and uses
 * `THREE.HalfFloatType` for universal hardware bilinear filtering across WebGPU & WebGL2.
 */
export class WorldSnowEnvelope {
  readonly resolution: number;
  readonly minX: number;
  readonly minZ: number;
  readonly spanMeters: number;
  readonly resources: WorldSnowEnvelopeResources;

  private readonly halfData: Uint16Array;
  private readonly baseHeights: Float32Array;
  private readonly medHeights: Float32Array;
  private readonly wideHeights: Float32Array;
  private readonly validMask: Uint8Array;

  constructor(opts: WorldSnowEnvelopeOptions = {}) {
    this.resolution = Math.max(16, opts.resolution ?? 256);
    this.minX = opts.minX ?? -260;
    this.minZ = opts.minZ ?? -260;
    this.spanMeters = Math.max(1, opts.spanMeters ?? 520);

    const count = this.resolution * this.resolution;
    this.halfData = new Uint16Array(count * 4);
    this.baseHeights = new Float32Array(count);
    this.medHeights = new Float32Array(count);
    this.wideHeights = new Float32Array(count);
    this.validMask = new Uint8Array(count);

    const tex = new THREE.DataTexture(
      this.halfData,
      this.resolution,
      this.resolution,
      THREE.RGBAFormat,
      THREE.HalfFloatType,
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
      uHasEnvelope: uniform(0.0),
    };
  }

  /** Reset envelope data and disable envelope smoothing until recaptured. */
  clear(): void {
    this.baseHeights.fill(0);
    this.medHeights.fill(0);
    this.wideHeights.fill(0);
    this.validMask.fill(0);
    this.halfData.fill(0);
    this.resources.uHasEnvelope.value = 0.0;
    this.resources.texture.needsUpdate = true;
  }

  /**
   * Capture upward-facing heights from one or more Three.js Object3Ds (e.g. terrain, roads,
   * sidewalks, curbs, steps, or a whole scene with `maxHeightMeters`) and precompute
   * multi-scale bilateral-smoothed height envelopes so snowfall progressively averages out
   * rigid underlying geometry transitions.
   */
  captureFromObjects(
    objects: THREE.Object3D | readonly THREE.Object3D[],
    options: SnowEnvelopeCaptureOptions = {},
  ): void {
    const res = this.resolution;
    const count = res * res;
    const minNormalY = options.minNormalY ?? 0.45;
    const maxStep = Math.max(0.05, options.maxStepMeters ?? 1.25);
    const maxHeight = options.maxHeightMeters;
    const medBlur = Math.max(0.1, options.mediumBlurMeters ?? 0.75);
    const wideBlur = Math.max(medBlur, options.wideBlurMeters ?? 1.9);

    const base = this.baseHeights;
    const valid = this.validMask;
    base.fill(-Infinity);
    valid.fill(0);

    const invSpan = res / this.spanMeters;
    const cellMeters = this.spanMeters / res;

    const va = new THREE.Vector3();
    const vb = new THREE.Vector3();
    const vc = new THREE.Vector3();
    const e1 = new THREE.Vector3();
    const e2 = new THREE.Vector3();
    const fn = new THREE.Vector3();

    const roots = Array.isArray(objects) ? objects : [objects];
    const rasterizeMesh = (mesh: THREE.Mesh) => {
      if (!mesh.visible) return;
      const geo = mesh.geometry as THREE.BufferGeometry | undefined;
      if (!geo) return;
      const posAttr = geo.getAttribute('position') as THREE.BufferAttribute | undefined;
      if (!posAttr || posAttr.count < 3) return;

      const idxAttr = geo.getIndex();
      const triCount = idxAttr ? Math.floor(idxAttr.count / 3) : Math.floor(posAttr.count / 3);
      const matW = mesh.matrixWorld;

      for (let t = 0; t < triCount; t++) {
        const i0 = idxAttr ? idxAttr.getX(t * 3) : t * 3;
        const i1 = idxAttr ? idxAttr.getX(t * 3 + 1) : t * 3 + 1;
        const i2 = idxAttr ? idxAttr.getX(t * 3 + 2) : t * 3 + 2;

        va.fromBufferAttribute(posAttr, i0).applyMatrix4(matW);
        vb.fromBufferAttribute(posAttr, i1).applyMatrix4(matW);
        vc.fromBufferAttribute(posAttr, i2).applyMatrix4(matW);

        if (maxHeight !== undefined && Math.min(va.y, vb.y, vc.y) > maxHeight) continue;

        e1.subVectors(vb, va);
        e2.subVectors(vc, va);
        fn.crossVectors(e1, e2);
        const len = fn.length();
        if (len < 1e-8) continue;
        if (fn.y / len < minNormalY) continue;

        const minWx = Math.min(va.x, vb.x, vc.x);
        const maxWx = Math.max(va.x, vb.x, vc.x);
        const minWz = Math.min(va.z, vb.z, vc.z);
        const maxWz = Math.max(va.z, vb.z, vc.z);

        const px0 = Math.max(0, Math.floor((minWx - this.minX) * invSpan));
        const px1 = Math.min(res - 1, Math.ceil((maxWx - this.minX) * invSpan));
        const pz0 = Math.max(0, Math.floor((minWz - this.minZ) * invSpan));
        const pz1 = Math.min(res - 1, Math.ceil((maxWz - this.minZ) * invSpan));
        if (px0 > px1 || pz0 > pz1) continue;

        // Precompute 2D XZ barycentric denominator
        const v0x = vb.x - va.x;
        const v0z = vb.z - va.z;
        const v1x = vc.x - va.x;
        const v1z = vc.z - va.z;
        const denom = v0x * v1z - v1x * v0z;
        if (Math.abs(denom) < 1e-10) continue;
        const invDenom = 1 / denom;

        for (let py = pz0; py <= pz1; py++) {
          const wz = this.minZ + (py + 0.5) * cellMeters;
          const v2z = wz - va.z;
          const rowOff = py * res;
          for (let px = px0; px <= px1; px++) {
            const wx = this.minX + (px + 0.5) * cellMeters;
            const v2x = wx - va.x;
            const u = (v2x * v1z - v1x * v2z) * invDenom;
            const v = (v0x * v2z - v2x * v0z) * invDenom;
            if (u < -1e-3 || v < -1e-3 || u + v > 1.001) continue;
            const w = 1 - u - v;
            const y = w * va.y + u * vb.y + v * vc.y;
            if (maxHeight !== undefined && y > maxHeight) continue;
            const idx = rowOff + px;
            if (y > base[idx]) {
              base[idx] = y;
              valid[idx] = 1;
            }
          }
        }
      }
    };

    for (const root of roots) {
      root.updateWorldMatrix(true, true);
      root.traverse((obj: THREE.Object3D) => {
        if ((obj as THREE.Mesh).isMesh) {
          rasterizeMesh(obj as THREE.Mesh);
        }
      });
    }

    let hasAnyValid = false;
    for (let i = 0; i < count; i++) {
      if (valid[i]) {
        hasAnyValid = true;
      } else {
        base[i] = 0;
      }
    }

    if (!hasAnyValid) {
      this.clear();
      return;
    }

    // Separable height-clamped Gaussian diffusion at medium & wide radii
    const tmp = new Float32Array(count);
    this.bilateralBlur(base, this.medHeights, tmp, valid, medBlur / cellMeters, maxStep);
    this.bilateralBlur(base, this.wideHeights, tmp, valid, wideBlur / cellMeters, maxStep);

    // Pack RGBA16F texture (R=base, G=medium, B=wide, A=valid)
    const toHalf = THREE.DataUtils.toHalfFloat;
    const half = this.halfData;
    const med = this.medHeights;
    const wide = this.wideHeights;
    for (let i = 0; i < count; i++) {
      const off = i * 4;
      half[off + 0] = toHalf(base[i]);
      half[off + 1] = toHalf(med[i]);
      half[off + 2] = toHalf(wide[i]);
      half[off + 3] = toHalf(valid[i] ? 1.0 : 0.0);
    }

    this.resources.uHasEnvelope.value = 1.0;
    this.resources.texture.needsUpdate = true;
  }

  private bilateralBlur(
    src: Float32Array,
    dst: Float32Array,
    tmp: Float32Array,
    valid: Uint8Array,
    sigmaPx: number,
    maxStep: number,
  ): void {
    const res = this.resolution;
    const s = Math.max(0.5, sigmaPx);
    const rad = Math.min(32, Math.max(1, Math.ceil(s * 2.2)));
    const spatial = new Float32Array(rad + 1);
    const invTwoSigSq = 0.5 / (s * s);
    for (let d = 0; d <= rad; d++) {
      spatial[d] = Math.exp(-d * d * invTwoSigSq);
    }

    const stepLo = maxStep * 0.5;
    const invStepSpan = 1 / Math.max(1e-4, maxStep - stepLo);
    const rangeWeight = (diff: number): number => {
      if (diff <= stepLo) return 1.0;
      if (diff >= maxStep) return 0.0;
      const t = (diff - stepLo) * invStepSpan;
      return 1.0 - t * t * (3 - 2 * t);
    };

    // Horizontal pass (src -> tmp)
    for (let y = 0; y < res; y++) {
      const row = y * res;
      for (let x = 0; x < res; x++) {
        const idx = row + x;
        if (!valid[idx]) {
          tmp[idx] = 0;
          continue;
        }
        const hC = src[idx];
        let sum = hC * spatial[0];
        let wSum = spatial[0];
        for (let d = 1; d <= rad; d++) {
          const wS = spatial[d];
          const xl = x - d;
          if (xl >= 0 && valid[row + xl]) {
            const hL = src[row + xl];
            const w = wS * rangeWeight(Math.abs(hL - hC));
            sum += hL * w;
            wSum += w;
          }
          const xr = x + d;
          if (xr < res && valid[row + xr]) {
            const hR = src[row + xr];
            const w = wS * rangeWeight(Math.abs(hR - hC));
            sum += hR * w;
            wSum += w;
          }
        }
        tmp[idx] = sum / wSum;
      }
    }

    // Vertical pass (tmp -> dst)
    for (let y = 0; y < res; y++) {
      const row = y * res;
      for (let x = 0; x < res; x++) {
        const idx = row + x;
        if (!valid[idx]) {
          dst[idx] = 0;
          continue;
        }
        const hC = tmp[idx];
        let sum = hC * spatial[0];
        let wSum = spatial[0];
        for (let d = 1; d <= rad; d++) {
          const wS = spatial[d];
          const yu = y - d;
          if (yu >= 0 && valid[yu * res + x]) {
            const hU = tmp[yu * res + x];
            const w = wS * rangeWeight(Math.abs(hU - hC));
            sum += hU * w;
            wSum += w;
          }
          const yd = y + d;
          if (yd < res && valid[yd * res + x]) {
            const hD = tmp[yd * res + x];
            const w = wS * rangeWeight(Math.abs(hD - hC));
            sum += hD * w;
            wSum += w;
          }
        }
        dst[idx] = sum / wSum;
      }
    }
  }

  /** CPU diagnostic readback of `{ base, medium, wide, valid }` heights at world `(x, z)`. */
  sampleCPU(x: number, z: number): { base: number; medium: number; wide: number; valid: number } {
    const u = Math.max(0, Math.min(0.9999, (x - this.minX) / this.spanMeters));
    const v = Math.max(0, Math.min(0.9999, (z - this.minZ) / this.spanMeters));
    const px = Math.floor(u * this.resolution);
    const py = Math.floor(v * this.resolution);
    const idx = py * this.resolution + px;
    return {
      base: this.baseHeights[idx],
      medium: this.medHeights[idx],
      wide: this.wideHeights[idx],
      valid: this.validMask[idx] ? 1 : 0,
    };
  }

  /** TSL helper: sample `(hBase, hMed, hWide, valid)` at a world XZ coordinate (`vec2`) via explicit mip 0. */
  sampleNode(worldXZ: any): any {
    const uvCoord = clamp(
      worldXZ.sub(this.resources.uBounds.xy).mul(this.resources.uBounds.zw),
      vec2(0.002),
      vec2(0.998),
    );
    return this.resources.texNode.sample(uvCoord).level(0);
  }

  /**
   * TSL helper: sample the local 1-texel minimum `hBase` around `worldXZ`.
   * On any continuous exposed surface (flat, sloped, or concave), `hMin <= worldPos.y`;
   * only vertices occluded underneath an overlying road/sidewalk/plaza satisfy `hMin > worldPos.y`.
   */
  sampleMinBaseNode(worldXZ: any): any {
    const step = this.resources.uTexelInfo.y;
    const hC = this.sampleNode(worldXZ).x;
    const hL = this.sampleNode(worldXZ.sub(vec2(step, 0.0))).x;
    const hR = this.sampleNode(worldXZ.add(vec2(step, 0.0))).x;
    const hD = this.sampleNode(worldXZ.sub(vec2(0.0, step))).x;
    const hU = this.sampleNode(worldXZ.add(vec2(0.0, step))).x;
    return min(hC, min(min(hL, hR), min(hD, hU)));
  }

  dispose(): void {
    this.resources.texture.dispose();
  }
}
