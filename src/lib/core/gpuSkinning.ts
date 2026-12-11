import * as THREE from 'three';
import {
  attribute,
  clamp,
  dot,
  float,
  max,
  mix,
  normalGeometry,
  normalize,
  positionGeometry,
  texture,
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

/** Vertex attribute (`vec4`, Float32): 4 bone indices in `[0 .. boneCount - 1]` for GPU crowd skinning. */
export const CROWD_SKIN_INDEX_ATTR = 'aCrowdSkinIndex';
/** Vertex attribute (`vec4`, Float32): 4 normalized bone weights summing to `1.0`. */
export const CROWD_SKIN_WEIGHT_ATTR = 'aCrowdSkinWeight';
/**
 * Per-instance attribute (`InstancedBufferAttribute`, `vec4`):
 *  - `x`: primary animation frame index (`0 .. frameCount - 1`)
 *  - `y`: secondary animation frame index (`0 .. frameCount - 1`)
 *  - `z`: blend weight `[0 .. 1]` between frameA (`x`) and frameB (`y`)
 *  - `w`: reserved / per-instance height scale multiplier (`> 0`, default `1.0`)
 */
export const CROWD_ANIM_ATTR = 'aCrowdAnim';

export interface GpuBoneAnimTextureData {
  readonly texture: THREE.DataTexture;
  readonly data: Uint16Array;
  readonly boneCount: number;
  readonly frameCount: number;
}

/**
 * Create a core-WebGPU-compatible `HalfFloatType` RGBA `DataTexture` storing baked 3x4 affine
 * skinning matrices (`width = boneCount * 3`, `height = frameCount`).
 * Uses `NearestFilter` so every texel read via `texture(...).level(0)` is bit-exact with zero bleed!
 */
export function createGpuBoneAnimTexture(
  boneCount: number,
  frameCount: number,
): GpuBoneAnimTextureData {
  const bCount = Math.max(1, Math.floor(boneCount));
  const fCount = Math.max(1, Math.floor(frameCount));
  const width = bCount * 3;
  const data = new Uint16Array(width * fCount * 4);
  const toHalf = THREE.DataUtils.toHalfFloat;
  const h1 = toHalf(1.0);
  const h0 = toHalf(0.0);

  // Initialize every bone on every frame to identity 3x4 matrix
  for (let f = 0; f < fCount; f++) {
    for (let b = 0; b < bCount; b++) {
      const base = (f * width + b * 3) * 4;
      // row 0: [1, 0, 0, 0]
      data[base + 0] = h1; data[base + 1] = h0; data[base + 2] = h0; data[base + 3] = h0;
      // row 1: [0, 1, 0, 0]
      data[base + 4] = h0; data[base + 5] = h1; data[base + 6] = h0; data[base + 7] = h0;
      // row 2: [0, 0, 1, 0]
      data[base + 8] = h0; data[base + 9] = h0; data[base + 10] = h1; data[base + 11] = h0;
    }
  }

  const tex = new THREE.DataTexture(data, width, fCount, THREE.RGBAFormat, THREE.HalfFloatType);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;

  return { texture: tex, data, boneCount: bCount, frameCount: fCount };
}

/**
 * Pack one frame of `boneCount` affine skinning matrices (`bone.matrixWorld * boneInverse`)
 * into row `frameIndex` of a `GpuBoneAnimTextureData`.
 */
export function packBoneMatricesRow(
  animTex: GpuBoneAnimTextureData,
  frameIndex: number,
  boneSkinMatrices: readonly THREE.Matrix4[],
): void {
  const { data, boneCount, frameCount } = animTex;
  if (frameIndex < 0 || frameIndex >= frameCount) return;
  const width = boneCount * 3;
  const toHalf = THREE.DataUtils.toHalfFloat;

  for (let b = 0; b < boneCount; b++) {
    const m = boneSkinMatrices[b]?.elements;
    const base = (frameIndex * width + b * 3) * 4;
    if (!m) continue;
    // THREE.Matrix4 is column-major (`m[0..3]` = col 0, `m[4..7]` = col 1, `m[8..11]` = col 2, `m[12..15]` = col 3)
    // Pack as 3 row vectors for ultra-fast GPU `dot(row, pos4)`!
    // row 0: (m[0], m[4], m[8], m[12])
    data[base + 0] = toHalf(m[0]);
    data[base + 1] = toHalf(m[4]);
    data[base + 2] = toHalf(m[8]);
    data[base + 3] = toHalf(m[12]);
    // row 1: (m[1], m[5], m[9], m[13])
    data[base + 4] = toHalf(m[1]);
    data[base + 5] = toHalf(m[5]);
    data[base + 6] = toHalf(m[9]);
    data[base + 7] = toHalf(m[13]);
    // row 2: (m[2], m[6], m[10], m[14])
    data[base + 8] = toHalf(m[2]);
    data[base + 9] = toHalf(m[6]);
    data[base + 10] = toHalf(m[10]);
    data[base + 11] = toHalf(m[14]);
  }
}

export interface GpuSkinningGraphHandle {
  readonly skinnedPositionNode: any;
  readonly skinnedNormalNode: any;
  setBoneAnimTexture(tex: THREE.DataTexture | null, boneCount: number, frameCount: number): void;
  dispose(): void;
}

/**
 * Build a reusable WebGPU TSL vertex-stage GPU Bone-Palette Skinning graph for `InstancedMesh`
 * crowds (zero CPU bone updates!). Supports smooth frame-to-frame interpolation (`aCrowdAnim.xyz`)
 * and hot-swappable `HalfFloatType` bone animation textures with zero shader recompilation.
 */
export function buildGpuSkinningNodes(
  initialTex?: THREE.DataTexture | null,
  initialBoneCount = 24,
  initialFrameCount = 1,
): GpuSkinningGraphHandle {
  const fallback = createGpuBoneAnimTexture(1, 1);
  const activeTex = initialTex ?? fallback.texture;

  const uBoneCount = uniform(Math.max(1, initialBoneCount));
  const uFrameCount = uniform(Math.max(1, initialFrameCount));
  const uActive = uniform(initialTex ? 1.0 : 0.0);
  const texNodes: any[] = [];

  const aIdx: any = attribute(CROWD_SKIN_INDEX_ATTR, 'vec4');
  const aWgt: any = attribute(CROWD_SKIN_WEIGHT_ATTR, 'vec4');
  const aAnim: any = attribute(CROWD_ANIM_ATTR, 'vec4');

  const invTexW: any = float(1.0).div(max(uBoneCount.mul(3.0), float(3.0)));
  const invTexH: any = float(1.0).div(max(uFrameCount, float(1.0)));

  const vFrameA: any = clamp(aAnim.x, float(0.0), uFrameCount.sub(1.0)).add(0.5).mul(invTexH);
  const vFrameB: any = clamp(aAnim.y, float(0.0), uFrameCount.sub(1.0)).add(0.5).mul(invTexH);
  const frameBlend: any = clamp(aAnim.z, float(0.0), float(1.0));

  const sampleBoneRow = (boneIdxNode: any, rowOffset: number, vCoord: any) => {
    const uCoord: any = boneIdxNode.mul(3.0).add(float(rowOffset + 0.5)).mul(invTexW);
    const tn: any = texture(activeTex, vec2(uCoord, vCoord));
    texNodes.push(tn);
    return tn.level(0);
  };

  const sampleBlendedBoneRows = (boneIdxNode: any): [any, any, any] => {
    const r0A = sampleBoneRow(boneIdxNode, 0, vFrameA);
    const r1A = sampleBoneRow(boneIdxNode, 1, vFrameA);
    const r2A = sampleBoneRow(boneIdxNode, 2, vFrameA);

    const r0B = sampleBoneRow(boneIdxNode, 0, vFrameB);
    const r1B = sampleBoneRow(boneIdxNode, 1, vFrameB);
    const r2B = sampleBoneRow(boneIdxNode, 2, vFrameB);

    return [
      mix(r0A, r0B, frameBlend),
      mix(r1A, r1B, frameBlend),
      mix(r2A, r2B, frameBlend),
    ];
  };

  // Linear Blend Skinning across 4 weighted bone influences (blending 3x4 affine rows directly!)
  const [b0r0, b0r1, b0r2] = sampleBlendedBoneRows(aIdx.x);
  const [b1r0, b1r1, b1r2] = sampleBlendedBoneRows(aIdx.y);
  const [b2r0, b2r1, b2r2] = sampleBlendedBoneRows(aIdx.z);
  const [b3r0, b3r1, b3r2] = sampleBlendedBoneRows(aIdx.w);

  const wSum: any = max(aWgt.x.add(aWgt.y).add(aWgt.z).add(aWgt.w), float(1e-5));
  const w0: any = aWgt.x.div(wSum);
  const w1: any = aWgt.y.div(wSum);
  const w2: any = aWgt.z.div(wSum);
  const w3: any = aWgt.w.div(wSum);

  const mRow0: any = b0r0.mul(w0).add(b1r0.mul(w1)).add(b2r0.mul(w2)).add(b3r0.mul(w3));
  const mRow1: any = b0r1.mul(w0).add(b1r1.mul(w1)).add(b2r1.mul(w2)).add(b3r1.mul(w3));
  const mRow2: any = b0r2.mul(w0).add(b1r2.mul(w1)).add(b2r2.mul(w2)).add(b3r2.mul(w3));

  const pos4: any = vec4(positionGeometry, float(1.0));
  const skinnedPos: any = vec3(dot(mRow0, pos4), dot(mRow1, pos4), dot(mRow2, pos4));
  const skinnedNormRaw: any = vec3(
    dot(mRow0.xyz, normalGeometry),
    dot(mRow1.xyz, normalGeometry),
    dot(mRow2.xyz, normalGeometry),
  );
  const skinnedNorm: any = normalize(skinnedNormRaw);

  const skinnedPositionNode: any = mix(positionGeometry, skinnedPos, uActive);
  const skinnedNormalNode: any = normalize(mix(normalGeometry, skinnedNorm, uActive));

  return {
    skinnedPositionNode,
    skinnedNormalNode,
    setBoneAnimTexture(tex: THREE.DataTexture | null, boneCount: number, frameCount: number) {
      const target = tex ?? fallback.texture;
      for (const tn of texNodes) {
        tn.value = target;
      }
      uBoneCount.value = Math.max(1, boneCount);
      uFrameCount.value = Math.max(1, frameCount);
      uActive.value = tex ? 1.0 : 0.0;
    },
    dispose() {
      fallback.texture.dispose();
    },
  };
}
