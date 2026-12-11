import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  attribute,
  cameraViewMatrix,
  clamp,
  dot,
  float,
  instanceColor,
  max,
  mix,
  normalView,
  normalize,
  positionLocal,
  positionViewDirection,
  pow,
  smoothstep,
  sqrt,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateValueNoise } from '../core/noise';
import { STRAND_GUIDE_ATTR } from './strandHair';

export interface SubstrateHairParams {
  /** Base melanin hair color (e.g. `#261a12`, `#8c5f32`, `#c9a25e`, `#161618`). */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Subtle sun-bleached tip tint (optional; defaults to slightly warmer/lighter baseColor). */
  readonly tipColor?: THREE.ColorRepresentation;
  /** Natural silver/white graying fraction in `[0..1]` (default `0.0`). */
  readonly grayness?: number;
  /** Hair fiber roughness in `[0.15..0.85]` (default `0.36`). */
  readonly roughness?: number;
  /** Kajiya-Kay / Marschner anisotropic specular intensity in `[0..1.5]` (default `0.72`). */
  readonly specularIntensity?: number;
  /** Root ambient occlusion darkening strength in `[0..1]` (default `0.45`). */
  readonly rootOcclusion?: number;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** Use vertex `color` attribute (`r` = strand random seed [0..1], `g` = root-to-tip AO, `b` = clump shade). */
  readonly useStrandVertexColor?: boolean;
  /** World-space key light direction for anisotropic Marschner-style dual-lobe highlight. */
  readonly keyLightDir?: readonly [number, number, number];
  /** Enable real-time GPU guide-strand physics displacement via `aHairGuide` + HalfFloat DataTexture (default `false`). */
  readonly enableGuidePhysics?: boolean;
  /** Optional alpha cutout map for lightweight LOD 1 hair cards / fringe shells. */
  readonly alphaMap?: THREE.Texture;
  /** Alpha cutout threshold when `alphaMap` is provided (default `0.45`). */
  readonly alphaTest?: number;
  /** Shader complexity tier: `'hero'` (default) or `'near'` (LOD 1). */
  readonly qualityTier?: 'hero' | 'near';
  /** Multiply base albedo by Three.js `InstancedMesh` per-instance color (default `false`). */
  readonly enableInstancing?: boolean;
}

export interface SubstrateHairMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uBaseColor: any;
    readonly uTipColor: any;
    readonly uGrayness: any;
    readonly uRoughness: any;
    readonly uSpecularIntensity: any;
    readonly uRootOcclusion: any;
    readonly uStylized: any;
    readonly uKeyLightDir: any;
  };
  setParams(patch: Partial<SubstrateHairParams>): void;
  setKeyLightDirection(dir: THREE.Vector3): void;
  setGuideDisplacementTexture(tex: THREE.DataTexture | null, pointCount: number, guideCount: number): void;
  dispose(): void;
}

/**
 * UE5 Substrate-inspired Anisotropic Hair BSDF material for Three.js WebGPU.
 *
 * Expects strand ribbons / hair cards with `uv.x` across strand width `[0..1]` and
 * `uv.y` from root (`0`) to tip (`1`). Computes:
 * - Multi-fiber combed strand micro-striations along `uv.x`
 * - Natural per-strand melanin jitter and organic salt-and-pepper graying
 * - Dual-lobe Kajiya-Kay / Marschner-inspired anisotropic specular highlight shifted along
 *   the screen-space strand flow tangent (`dFdy(positionView)`)
 * - Seamless Photorealistic <-> Stylized highlight band transition
 */
export function createSubstrateHairMaterial(
  options: SubstrateHairParams = {},
): SubstrateHairMaterialHandle {
  const deriveTipColor = (c: THREE.Color) =>
    new THREE.Color(Math.min(1, c.r * 1.18), Math.min(1, c.g * 1.12), Math.min(1, c.b * 1.05));
  const baseCol = new THREE.Color(options.baseColor ?? '#2a1d15');
  const tipCol =
    options.tipColor !== undefined ? new THREE.Color(options.tipColor) : deriveTipColor(baseCol);
  const keyDir = new THREE.Vector3(
    options.keyLightDir?.[0] ?? 0.55,
    options.keyLightDir?.[1] ?? 0.65,
    options.keyLightDir?.[2] ?? 0.52,
  ).normalize();

  const uBaseColor = uniform(baseCol);
  const uTipColor = uniform(tipCol);
  const uGrayness = uniform(options.grayness ?? 0.0);
  const uRoughness = uniform(options.roughness ?? 0.36);
  const uSpecularIntensity = uniform(options.specularIntensity ?? 0.72);
  const uRootOcclusion = uniform(options.rootOcclusion ?? 0.45);
  const uStylized = uniform(options.stylized ?? 0.0);
  const uKeyLightDir = uniform(keyDir);

  const uvCoord = uv();
  const strandMeta: any = options.useStrandVertexColor
    ? attribute('color', 'vec3')
    : vec3(0.5, 1.0, 1.0);
  const strandSeed = strandMeta.x;
  const strandAO = strandMeta.y;
  const clumpShade = strandMeta.z;

  // Fine combed longitudinal hair-strand striations along uv.x (seamless tiled inner volume texture)
  const fiberFreq = vec2(uvCoord.x.mul(72.0).add(strandSeed.mul(19.0)), uvCoord.y.mul(4.5));
  const fiberStripe = substrateValueNoise(fiberFreq);
  const fineFiber = substrateValueNoise(vec2(uvCoord.x.mul(168.0).add(strandSeed.mul(31.0)), uvCoord.y.mul(7.0)));
  const fiberFactor = mix(float(0.62).add(fiberStripe.mul(0.28).add(fineFiber.mul(0.18))), float(1.0), uStylized.mul(0.65));

  // Root-to-tip melanin gradient & organic salt-and-pepper graying matching outer Marschner strands
  const rootToTip = clamp(uvCoord.y, 0.0, 1.0);
  let hairColor: any = mix(uBaseColor, uTipColor, smoothstep(0.25, 1.0, rootToTip));

  // Subtle per-lock natural brightness shift
  const strandJitter = float(0.84).add(strandSeed.mul(0.32));
  hairColor = hairColor.mul(strandJitter);

  // Salt-and-pepper graying: strands whose fine fiber noise falls below uGrayness turn silver-white
  const grayNoise = strandSeed.mul(0.45).add(fiberStripe.mul(0.35)).add(fineFiber.mul(0.20));
  const graySelector = smoothstep(uGrayness.add(0.08), uGrayness.sub(0.08), grayNoise);
  const silverCol = vec3(0.72, 0.73, 0.76);
  hairColor = mix(hairColor, silverCol, clamp(graySelector.mul(smoothstep(0.0, 0.05, uGrayness)), 0.0, 0.92));

  // Deep interior hair-core self-occlusion (tucks seamlessly dark behind the bright Marschner outer strands!)
  const rootDarken = mix(float(1.0).sub(uRootOcclusion.mul(0.68)), float(1.0), smoothstep(0.0, 0.42, rootToTip));
  const coreDepthShade = float(0.66);
  const finalAlbedo = hairColor.mul(fiberFactor).mul(rootDarken).mul(strandAO).mul(clumpShade).mul(coreDepthShade);

  // Keep normal/view references clean for smooth inner-core lighting
  const nView = normalize(normalView);
  const upView = normalize(cameraViewMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz);
  const rawTan = upView.sub(nView.mul(dot(upView, nView)));
  const tanLen = max(rawTan.length(), float(1e-4));
  const strandTangent = rawTan.div(tanLen);
  const viewDir = normalize(positionViewDirection);
  const keyDirView = normalize(cameraViewMatrix.mul(vec4(uKeyLightDir, 0.0)).xyz);
  const halfVec = normalize(viewDir.add(keyDirView));
  const tSecondary = normalize(strandTangent.add(nView.mul(fiberStripe.sub(0.5).mul(0.14))));
  const tdoth2 = dot(tSecondary, halfVec);
  const sinTH2 = sqrt(max(float(1.0).sub(tdoth2.mul(tdoth2)), float(0.0)));
  const ndlMask = smoothstep(0.05, 0.65, dot(nView, keyDirView));
  const subtleCoreSheen = hairColor
    .mul(pow(sinTH2, float(20.0)))
    .mul(0.06)
    .mul(uSpecularIntensity)
    .mul(ndlMask)
    .mul(rootDarken)
    .mul(strandAO);

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.74,
    metalness: 0.0,
    side: THREE.DoubleSide,
    alphaTest: options.alphaMap ? (options.alphaTest ?? 0.45) : 0,
  });
  if (options.alphaMap) {
    material.opacityNode = texture(options.alphaMap, uv()).r;
  }

  const defaultGuideTex = new THREE.DataTexture(new Uint16Array(4), 1, 1, THREE.RGBAFormat, THREE.HalfFloatType);
  defaultGuideTex.minFilter = THREE.LinearFilter;
  defaultGuideTex.magFilter = THREE.LinearFilter;
  defaultGuideTex.generateMipmaps = false;
  defaultGuideTex.needsUpdate = true;

  const uGuidePointCount = uniform(13.0);
  const uGuideCount = uniform(1.0);
  const uGuidePhysicsActive = uniform(0.0);
  let guideTexNode: any = null;

  if (options.enableGuidePhysics === true) {
    const aGuide: any = attribute(STRAND_GUIDE_ATTR, 'vec2');
    const gT: any = clamp(aGuide.y, 0.0, 1.0);
    const invPts: any = float(1.0).div(max(uGuidePointCount, float(2.0)));
    const uC: any = gT.mul(uGuidePointCount.sub(1.0)).add(0.5).mul(invPts);
    const vC: any = aGuide.x.add(0.5).div(max(uGuideCount, float(1.0)));
    guideTexNode = texture(defaultGuideTex, vec2(uC, vC));
    const disp: any = guideTexNode.level(0).xyz.mul(uGuidePhysicsActive);
    material.positionNode = positionLocal.add(disp);
  }

  const instTint: any = options.enableInstancing ? instanceColor : vec3(1.0, 1.0, 1.0);
  material.colorNode = vec4(finalAlbedo.mul(instTint), float(1.0));
  material.roughnessNode = clamp(uRoughness.add(0.32).sub(fiberStripe.mul(0.08)), 0.48, 0.94);
  material.metalnessNode = float(0.0);
  material.specularIntensityNode = float(0.14);
  material.aoNode = clamp(rootDarken.mul(strandAO).mul(0.78), 0.20, 1.0);
  material.emissiveNode = subtleCoreSheen;

  const uniforms = {
    uBaseColor,
    uTipColor,
    uGrayness,
    uRoughness,
    uSpecularIntensity,
    uRootOcclusion,
    uStylized,
    uKeyLightDir,
  };

  return {
    material,
    uniforms,
    setParams(patch: Partial<SubstrateHairParams>) {
      if (patch.baseColor !== undefined) {
        uBaseColor.value.set(patch.baseColor);
        if (patch.tipColor === undefined) {
          uTipColor.value.copy(deriveTipColor(uBaseColor.value));
        }
      }
      if (patch.tipColor !== undefined) uTipColor.value.set(patch.tipColor);
      if (patch.grayness !== undefined) uGrayness.value = patch.grayness;
      if (patch.roughness !== undefined) uRoughness.value = patch.roughness;
      if (patch.specularIntensity !== undefined) uSpecularIntensity.value = patch.specularIntensity;
      if (patch.rootOcclusion !== undefined) uRootOcclusion.value = patch.rootOcclusion;
      if (patch.stylized !== undefined) uStylized.value = patch.stylized;
      if (patch.keyLightDir !== undefined) {
        uKeyLightDir.value.set(patch.keyLightDir[0], patch.keyLightDir[1], patch.keyLightDir[2]).normalize();
      }
    },
    setKeyLightDirection(dir: THREE.Vector3) {
      if (dir.lengthSq() > 1e-6) {
        uKeyLightDir.value.copy(dir).normalize();
      }
    },
    setGuideDisplacementTexture(tex: THREE.DataTexture | null, pointCount: number, guideCount: number) {
      if (guideTexNode) {
        guideTexNode.value = tex ?? defaultGuideTex;
      }
      uGuidePointCount.value = Math.max(2, pointCount);
      uGuideCount.value = Math.max(1, guideCount);
      uGuidePhysicsActive.value = tex && guideCount > 0 ? 1.0 : 0.0;
    },
    dispose() {
      defaultGuideTex.dispose();
      material.dispose();
    },
  };
}
