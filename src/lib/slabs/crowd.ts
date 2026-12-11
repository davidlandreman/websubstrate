import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  abs,
  attribute,
  clamp,
  dot,
  float,
  Fn,
  instanceIndex,
  max,
  mix,
  normalLocal,
  positionLocal,
  referenceAttribute,
  texture,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { buildGpuSkinningNodes, type GpuSkinningGraphHandle } from '../core/gpuSkinning';

/**
 * Per-vertex float attribute identifying semantic material part inside a merged crowd archetype mesh:
 *  - `0`: Skin (face, neck, arms, hands, legs)
 *  - `1`: Hair (opaque volume core / silhouette)
 *  - `2`: Top garment (blazer, hoodie, sweater, t-shirt, tank)
 *  - `3`: Bottom garment (jeans, trousers, shorts, skirt)
 *  - `4`: Footwear / leather / trim
 */
export const CROWD_PART_ATTR = 'aCrowdPart';
export const CROWD_PALETTE_SLOTS = 5;

export interface CrowdPaletteTextureData {
  readonly texture: THREE.DataTexture;
  readonly data: Uint8Array;
  readonly maxInstances: number;
}

/**
 * Create a compact `RGBA8` per-instance 5-color citizen palette texture (`width = 5`, `height = maxInstances`).
 * Sampled in the vertex stage via `instanceIndex` -> ZERO extra vertex buffers and ZERO fragment texture taps!
 */
export function createCrowdPaletteTexture(maxInstances: number): CrowdPaletteTextureData {
  const cap = Math.max(1, Math.floor(maxInstances));
  const data = new Uint8Array(CROWD_PALETTE_SLOTS * cap * 4);
  for (let i = 0; i < data.length; i += 4) {
    data[i] = 180;
    data[i + 1] = 180;
    data[i + 2] = 180;
    data[i + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, CROWD_PALETTE_SLOTS, cap, THREE.RGBAFormat, THREE.UnsignedByteType);
  tex.minFilter = THREE.NearestFilter;
  tex.magFilter = THREE.NearestFilter;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.generateMipmaps = false;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return { texture: tex, data, maxInstances: cap };
}

const _tmpPalCol = new THREE.Color();

export const CROWD_PALETTE_BYTES_PER_INSTANCE = CROWD_PALETTE_SLOTS * 4;

/**
 * Encode one citizen's 5 sRGB colors (`skin, hair, top, bottom, shoe`) once into a 20-byte
 * `Uint8Array` (at spawn or outfit change) so per-frame crowd binning is a single 20-byte copy!
 */
export function encodeCrowdPaletteBytes(
  colors: {
    readonly skin: THREE.ColorRepresentation;
    readonly hair: THREE.ColorRepresentation;
    readonly top: THREE.ColorRepresentation;
    readonly bottom: THREE.ColorRepresentation;
    readonly shoe: THREE.ColorRepresentation;
  },
  target: Uint8Array = new Uint8Array(CROWD_PALETTE_BYTES_PER_INSTANCE),
  byteOffset = 0,
): Uint8Array {
  const list = [colors.skin, colors.hair, colors.top, colors.bottom, colors.shoe];
  const toByte = (v: number) => Math.round(Math.max(0, Math.min(1, Math.pow(Math.max(0, v), 1 / 2.2))) * 255);
  for (let s = 0; s < CROWD_PALETTE_SLOTS; s++) {
    _tmpPalCol.set(list[s]);
    const o = byteOffset + s * 4;
    target[o] = toByte(_tmpPalCol.r);
    target[o + 1] = toByte(_tmpPalCol.g);
    target[o + 2] = toByte(_tmpPalCol.b);
    target[o + 3] = 255;
  }
  return target;
}

/** Zero-math 20-byte copy of a citizen's pre-encoded palette into row `instanceId`. */
export function copyCrowdInstancePaletteBytes(
  palette: CrowdPaletteTextureData,
  instanceId: number,
  encoded20Bytes: Uint8Array,
): void {
  if (instanceId < 0 || instanceId >= palette.maxInstances) return;
  palette.data.set(encoded20Bytes, instanceId * CROWD_PALETTE_BYTES_PER_INSTANCE);
}

/** Write one citizen's 5 sRGB colors (`skin, hair, top, bottom, shoe`) into row `instanceId` of the palette texture. */
export function setCrowdInstancePalette(
  palette: CrowdPaletteTextureData,
  instanceId: number,
  colors: {
    readonly skin: THREE.ColorRepresentation;
    readonly hair: THREE.ColorRepresentation;
    readonly top: THREE.ColorRepresentation;
    readonly bottom: THREE.ColorRepresentation;
    readonly shoe: THREE.ColorRepresentation;
  },
): void {
  if (instanceId < 0 || instanceId >= palette.maxInstances) return;
  encodeCrowdPaletteBytes(colors, palette.data, instanceId * CROWD_PALETTE_BYTES_PER_INSTANCE);
}

export interface SubstrateCrowdMaterialParams {
  /** Shared `HalfFloatType` GPU bone-matrix animation texture (`createGpuBoneAnimTexture`). */
  readonly boneAnimTexture?: THREE.DataTexture | null;
  readonly boneCount?: number;
  readonly frameCount?: number;
  /** Per-instance 5-color citizen palette texture (`createCrowdPaletteTexture`). */
  readonly paletteTexture?: THREE.DataTexture | null;
  readonly maxInstances?: number;
  /** Enable GPU bone-palette skinning in the vertex shader (default `true`). */
  readonly enableGpuSkinning?: boolean;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
}

export interface SubstrateCrowdMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  setBoneAnimTexture(tex: THREE.DataTexture | null, boneCount: number, frameCount: number): void;
  setPaletteTexture(tex: THREE.DataTexture | null, maxInstances: number): void;
  setStylized(amount: number): void;
  dispose(): void;
}

/**
 * Ultra-fast, Single-Draw-Call Instanced Crowd PBR Material (`LOD 2 / LOD 3`) for Three.js WebGPU.
 *
 * Combines:
 *  - GPU Bone-Palette Skinning (0 ms CPU bone updates for 1,000+ animated citizens!)
 *  - Vertex-stage 5-part per-instance palette lookup (`skin, hair, top, bottom, shoe`) -> ZERO fragment texture taps!
 *  - Per-part physically-calibrated roughness & Charlie microfiber sheen (glossy hair/leather, matte/sheen cloth, warm skin)
 */
export function createSubstrateCrowdMaterial(
  options: SubstrateCrowdMaterialParams = {},
): SubstrateCrowdMaterialHandle {
  const enableGpuSkinning = options.enableGpuSkinning !== false;
  const fallbackPalette = createCrowdPaletteTexture(1);
  const activePalette = options.paletteTexture ?? fallbackPalette.texture;

  const uMaxInstances = uniform(Math.max(1, options.maxInstances ?? 1));
  const uStylized = uniform(options.stylized ?? 0.0);

  let skinGraph: GpuSkinningGraphHandle | null = null;
  if (enableGpuSkinning) {
    skinGraph = buildGpuSkinningNodes(
      options.boneAnimTexture ?? null,
      options.boneCount ?? 23,
      options.frameCount ?? 1,
    );
  }

  // --- VERTEX STAGE: Per-Instance Palette Lookup (`skin / hair / top / bottom / shoe`) ---
  const aPart: any = attribute(CROWD_PART_ATTR, 'float');
  const aVtxAO: any = attribute('color', 'vec3');
  const uSlot: any = clamp(aPart, float(0.0), float(4.0)).add(0.5).div(float(CROWD_PALETTE_SLOTS));
  const vInst: any = float(instanceIndex).add(0.5).div(max(uMaxInstances, float(1.0)));

  const paletteTexNode: any = texture(activePalette, vec2(uSlot, vInst));
  const partColorVert: any = paletteTexNode.level(0).xyz.mul(aVtxAO);

  const vPartColor: any = varying(partColorVert, 'vCrowdPartColor');
  const vPartId: any = varying(aPart, 'vCrowdPartId');

  // --- FRAGMENT STAGE: Lightweight Per-Part Physical PBR (ZERO texture fetches!) ---
  const isHair: any = clamp(float(1.0).sub(abs(vPartId.sub(1.0))), 0.0, 1.0);
  const isTop: any = clamp(float(1.0).sub(abs(vPartId.sub(2.0))), 0.0, 1.0);
  const isBottom: any = clamp(float(1.0).sub(abs(vPartId.sub(3.0))), 0.0, 1.0);
  const isShoe: any = clamp(float(1.0).sub(abs(vPartId.sub(4.0))), 0.0, 1.0);
  const isCloth: any = clamp(isTop.add(isBottom), 0.0, 1.0);

  let partRough: any = float(0.50); // Skin base roughness
  partRough = mix(partRough, float(0.38), isHair);
  partRough = mix(partRough, float(0.84), isCloth);
  partRough = mix(partRough, float(0.42), isShoe);

  const luma: any = dot(vPartColor, vec3(0.2126, 0.7152, 0.0722));
  const sheenTint: any = mix(vPartColor, vec3(luma), float(0.30)).mul(0.60).add(vec3(0.24));
  const clothSheen: any = isCloth.mul(0.36).mul(float(1.0).sub(uStylized.mul(0.5)));

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.72,
    metalness: 0.0,
    side: THREE.FrontSide,
  });

  if (skinGraph) {
    // CRITICAL WebGPU InstancedMesh ordering:
    // Three.js `NodeMaterial.setupPosition` runs `instancedMesh(object)` BEFORE `this.positionNode`.
    // Assigning GPU-skinned local vertices & normals BEFORE `baseSetupPosition(builder)` guarantees
    // bone skinning executes in character-local space FIRST, and `instancedMesh(object)` then applies
    // `instanceMatrix` (position, yaw, scale + exact normal matrix!) cleanly on top!
    const sg = skinGraph;
    const baseSetupPosition = material.setupPosition.bind(material);
    material.setupPosition = (builder: any) => {
      positionLocal.assign(sg.skinnedPositionNode);
      normalLocal.assign(sg.skinnedNormalNode);
      return baseSetupPosition(builder);
    };

    // Shadow pass uses `castShadowPositionNode` (which runs after `instancedMesh`), so apply
    // `instanceMatrix * vec4(skinnedLocal, 1.0)` explicitly when casting shadows from an `InstancedMesh`!
    (material as any).castShadowPositionNode = Fn(([], builder: any) => {
      const p = sg.skinnedPositionNode;
      if (builder?.object?.isInstancedMesh) {
        const instMat: any = referenceAttribute('instanceMatrix', 'mat4');
        return instMat.mul(vec4(p, float(1.0))).xyz;
      }
      return p;
    })();
  }

  material.colorNode = vec4(vPartColor, float(1.0));
  material.roughnessNode = partRough;
  material.sheenNode = sheenTint.mul(clothSheen);
  material.sheenRoughnessNode = float(0.62);

  return {
    material,
    setBoneAnimTexture(tex: THREE.DataTexture | null, boneCount: number, frameCount: number) {
      skinGraph?.setBoneAnimTexture(tex, boneCount, frameCount);
    },
    setPaletteTexture(tex: THREE.DataTexture | null, maxInstances: number) {
      paletteTexNode.value = tex ?? fallbackPalette.texture;
      uMaxInstances.value = Math.max(1, maxInstances);
    },
    setStylized(amount: number) {
      uStylized.value = Math.max(0, Math.min(1, amount));
    },
    dispose() {
      skinGraph?.dispose();
      fallbackPalette.texture.dispose();
      material.dispose();
    },
  };
}
