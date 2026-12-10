import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  attribute,
  cameraViewMatrix,
  clamp,
  dot,
  float,
  max,
  mix,
  normalView,
  normalize,
  positionViewDirection,
  pow,
  smoothstep,
  sqrt,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateValueNoise } from '../core/noise';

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
  const baseCol = new THREE.Color(options.baseColor ?? '#2a1d15');
  const tipCol =
    options.tipColor !== undefined
      ? new THREE.Color(options.tipColor)
      : baseCol.clone().lerp(new THREE.Color('#c8a47c'), 0.16);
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

  // Longitudinal combed fiber grooves across the hair card width (uv.x)
  const fiberFreq = vec2(uvCoord.x.mul(22.0).add(strandSeed.mul(19.0)), uvCoord.y.mul(3.5));
  const fiberStripe = substrateValueNoise(fiberFreq);
  const fineFiber = substrateValueNoise(vec2(uvCoord.x.mul(48.0).add(strandSeed.mul(31.0)), uvCoord.y.mul(5.0)));
  const fiberFactor = mix(float(0.76).add(fiberStripe.mul(0.28).add(fineFiber.mul(0.14))), float(1.0), uStylized.mul(0.65));

  // Root-to-tip melanin gradient & organic per-strand salt-and-pepper graying
  const rootToTip = clamp(uvCoord.y, 0.0, 1.0);
  let hairColor: any = mix(uBaseColor, uTipColor, smoothstep(0.25, 1.0, rootToTip));

  // Subtle per-strand natural brightness shift
  const strandJitter = float(0.84).add(strandSeed.mul(0.32));
  hairColor = hairColor.mul(strandJitter);

  // Salt-and-pepper graying: strands whose random seed falls below uGrayness turn silver-white
  const graySelector = smoothstep(uGrayness.add(0.08), uGrayness.sub(0.08), strandSeed.mul(0.92).add(fiberStripe.mul(0.08)));
  const silverCol = vec3(0.78, 0.79, 0.81);
  hairColor = mix(hairColor, silverCol, clamp(graySelector.mul(smoothstep(0.0, 0.05, uGrayness)), 0.0, 0.92));

  // Root occlusion + clump depth
  const rootDarken = mix(float(1.0).sub(uRootOcclusion.mul(0.62)), float(1.0), smoothstep(0.0, 0.35, rootToTip));
  const finalAlbedo = hairColor.mul(fiberFactor).mul(rootDarken).mul(strandAO).mul(clumpShade);

  // Smooth Kajiya-Kay / Marschner-inspired dual-lobe anisotropic specular along vertical hair flow
  // (using smooth view-up tangent projected onto normalView instead of faceted dFdy!)
  const nView = normalize(normalView);
  const upView = normalize(cameraViewMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz);
  const rawTan = upView.sub(nView.mul(dot(upView, nView)));
  const tanLen = max(rawTan.length(), float(1e-4));
  const strandTangent = rawTan.div(tanLen);

  const viewDir = normalize(positionViewDirection);
  const keyDirView = normalize(cameraViewMatrix.mul(vec4(uKeyLightDir, 0.0)).xyz);
  const halfVec = normalize(viewDir.add(keyDirView));

  // Primary shifted tangent (R lobe) & secondary shifted tangent (TRT hair-tinted lobe)
  const shiftNoise = fiberStripe.sub(0.5).mul(0.14);
  const tPrimary = normalize(strandTangent.add(nView.mul(shiftNoise.add(0.10))));
  const tSecondary = normalize(strandTangent.add(nView.mul(shiftNoise.sub(0.12))));

  const tdoth1 = dot(tPrimary, halfVec);
  const sinTH1 = sqrt(max(float(1.0).sub(tdoth1.mul(tdoth1)), float(0.0)));
  const tdoth2 = dot(tSecondary, halfVec);
  const sinTH2 = sqrt(max(float(1.0).sub(tdoth2.mul(tdoth2)), float(0.0)));

  const expPrimary = mix(float(72.0), float(22.0), clamp(uRoughness, 0.15, 0.9));
  const expSecondary = mix(float(28.0), float(10.0), clamp(uRoughness, 0.15, 0.9));
  const ndlMask = smoothstep(0.02, 0.55, dot(nView, keyDirView));

  const primaryLobe = pow(sinTH1, expPrimary).mul(0.09);
  const secondaryLobe = pow(sinTH2, expSecondary).mul(0.14);

  // Stylized graphic angel-ring halo band when uStylized > 0
  const stylizedBand = smoothstep(0.88, 0.96, sinTH1).mul(0.16);

  // Scale specular gently with hair color so dark black/espresso hair stays rich & never blows out white!
  const specTint = hairColor.mul(0.85).add(vec3(0.08, 0.075, 0.07));
  const realisticSpec = specTint
    .mul(primaryLobe)
    .add(hairColor.mul(1.15).mul(secondaryLobe));
  const stylizedSpec = specTint.mul(1.15).mul(stylizedBand);

  const anisotropicSpec = mix(realisticSpec, stylizedSpec, uStylized)
    .mul(uSpecularIntensity)
    .mul(ndlMask)
    .mul(rootDarken)
    .mul(strandAO);

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.48,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });

  material.colorNode = vec4(finalAlbedo, float(1.0));
  material.roughnessNode = clamp(uRoughness.add(0.14).sub(fiberStripe.mul(0.06)), 0.22, 0.9);
  material.metalnessNode = float(0.0);
  material.emissiveNode = anisotropicSpec;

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
          uTipColor.value.copy(uBaseColor.value).lerp(new THREE.Color('#c8a47c'), 0.16);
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
    dispose() {
      material.dispose();
    },
  };
}
