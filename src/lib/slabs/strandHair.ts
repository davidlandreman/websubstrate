import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  attribute,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  cross,
  dot,
  float,
  length,
  max,
  mix,
  modelViewMatrix,
  modelWorldMatrixInverse,
  normalize,
  positionLocal,
  positionViewDirection,
  pow,
  smoothstep,
  sqrt,
  uniform,
  varying,
  vec3,
  vec4,
} from 'three/tsl';

/**
 * Vertex attribute names consumed by `createSubstrateStrandHairMaterial`:
 *  - `position` (`vec3`): centerline 3D point along the hair strand curve
 *  - `aStrandTangent` (`vec3`): unit 3D hair growth tangent (root -> tip)
 *  - `aStrandParams` (`vec4`):
 *      - `x`: ribbon side sign (`-1.0` left edge, `+1.0` right edge)
 *      - `y`: normalized curve parameter `t in [0..1]` (`0` = root, `1` = tip)
 *      - `z`: physical strand half-radius in meters (e.g. `0.00055` for scalp hair)
 *      - `w`: per-strand deterministic random seed in `[0..1]`
 *  - `aStrandAO` (`vec3`):
 *      - `x`: root/depth ambient occlusion `[0..1]`
 *      - `y`: clump shading variation `[0..1]`
 *      - `z`: tip/follicle softness weight `[0..1]`
 */
export const STRAND_TANGENT_ATTR = 'aStrandTangent';
export const STRAND_PARAMS_ATTR = 'aStrandParams';
export const STRAND_AO_ATTR = 'aStrandAO';

export interface SubstrateStrandHairParams {
  /** Base melanin hair color. */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Optional sun-bleached tip tint (defaults to warmer/lighter baseColor). */
  readonly tipColor?: THREE.ColorRepresentation;
  /** Natural per-strand salt-and-pepper graying fraction in `[0..1]` (default `0.0`). */
  readonly grayness?: number;
  /** Cuticle roughness in `[0.15..0.85]` (default `0.34`). */
  readonly roughness?: number;
  /** Marschner R/TT/TRT dual-scattering specular intensity in `[0..1.5]` (default `0.78`). */
  readonly specularIntensity?: number;
  /** Root ambient occlusion depth in `[0..1]` (default `0.55`). */
  readonly rootOcclusion?: number;
  /** Minimum screen-space half-width factor (`meters per meter of camera distance`, default `0.00048`) to prevent sub-pixel shimmering. */
  readonly minPixelWidthScale?: number;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** World-space key light direction for Marschner R/TT/TRT lobes. */
  readonly keyLightDir?: readonly [number, number, number];
}

export interface SubstrateStrandHairMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uBaseColor: any;
    readonly uTipColor: any;
    readonly uGrayness: any;
    readonly uRoughness: any;
    readonly uSpecularIntensity: any;
    readonly uRootOcclusion: any;
    readonly uMinWidthScale: any;
    readonly uStylized: any;
    readonly uKeyLightDir: any;
  };
  setParams(patch: Partial<SubstrateStrandHairParams>): void;
  setKeyLightDirection(dir: THREE.Vector3): void;
  dispose(): void;
}

/**
 * UE5 Groom-inspired WebGPU Camera-Facing Strand Hair BSDF material (`three/webgpu` + `three/tsl`).
 *
 * Vertex stage:
 * - Expands every individual hair strand dynamically perpendicular to the camera ray and
 *   strand tangent (`cross(viewLocal, aStrandTangent)`) so strands never flatten edge-on.
 * - Applies smooth root-to-tip tapering and distance-adaptive minimum coverage width to
 *   prevent sub-pixel aliasing at full-body framing.
 *
 * Fragment stage:
 * - Reconstructs a curved cylindrical hair normal across the strand width (`uCross in [-1, 1]`).
 * - Evaluates Marschner-inspired R (white cuticle specular), TRT (shifted hair-tinted sheen),
 *   and TT (backlit translucent halo transmission) scattering lobes.
 * - Computes natural per-strand melanin variation and organic salt-and-pepper graying.
 */
export function createSubstrateStrandHairMaterial(
  options: SubstrateStrandHairParams = {},
): SubstrateStrandHairMaterialHandle {
  const baseCol = new THREE.Color(options.baseColor ?? '#2a1d15');
  const tipCol =
    options.tipColor !== undefined
      ? new THREE.Color(options.tipColor)
      : baseCol.clone().lerp(new THREE.Color('#c8a47c'), 0.18);
  const keyDir = new THREE.Vector3(
    options.keyLightDir?.[0] ?? 0.55,
    options.keyLightDir?.[1] ?? 0.68,
    options.keyLightDir?.[2] ?? 0.50,
  ).normalize();

  const uBaseColor: any = uniform(baseCol);
  const uTipColor: any = uniform(tipCol);
  const uGrayness = uniform(options.grayness ?? 0.0);
  const uRoughness = uniform(options.roughness ?? 0.34);
  const uSpecularIntensity = uniform(options.specularIntensity ?? 0.78);
  const uRootOcclusion = uniform(options.rootOcclusion ?? 0.55);
  const uMinWidthScale = uniform(options.minPixelWidthScale ?? 0.00048);
  const uStylized = uniform(options.stylized ?? 0.0);
  const uKeyLightDir = uniform(keyDir);

  const aTangent: any = attribute(STRAND_TANGENT_ATTR, 'vec3');
  const aParams: any = attribute(STRAND_PARAMS_ATTR, 'vec4');
  const aAO: any = attribute(STRAND_AO_ATTR, 'vec3');

  const sideSign = aParams.x;
  const strandT = aParams.y;
  const baseRadius = aParams.z;
  const strandSeed = aParams.w;

  // --- VERTEX STAGE: Camera-facing cylindrical billboard expansion in object space ---
  const camLocal: any = modelWorldMatrixInverse.mul(vec4(cameraPosition, 1.0)).xyz;
  const toCam: any = camLocal.sub(positionLocal);
  const camDist: any = max(length(toCam), float(0.05));
  const viewLocal: any = toCam.div(camDist);
  // Safe-normalize tangent so WGSL never sees compile-time normalize(vec3(0)) on empty geometries!
  const tanLen: any = max(length(aTangent), float(1e-5));
  const tanUnit: any = aTangent.div(tanLen);

  const sideRaw: any = cross(viewLocal, tanUnit);
  const sideLen: any = max(length(sideRaw), float(1e-5));
  const sideLocal: any = sideRaw.div(sideLen);

  // Taper smoothly to a fine pointed tip (also slight root pinch for natural follicle taper)
  const tipTaper: any = float(1.0).sub(smoothstep(0.62, 1.0, strandT).mul(0.86));
  const rootPinch: any = smoothstep(0.0, 0.06, strandT).mul(0.28).add(0.72);
  const physicalHalfW: any = baseRadius.mul(tipTaper).mul(rootPinch);
  const minAntiAliasHalfW: any = camDist.mul(uMinWidthScale).mul(tipTaper);
  const halfWidth: any = max(physicalHalfW, minAntiAliasHalfW);

  const expandedPosition: any = positionLocal.add(sideLocal.mul(sideSign).mul(halfWidth));

  // Pass interpolated cylindrical coordinates & tangent to fragment stage (safe-normalized!)
  const rawTanView: any = modelViewMatrix.mul(vec4(tanUnit, 0.0)).xyz;
  const rawSideView: any = modelViewMatrix.mul(vec4(sideLocal, 0.0)).xyz;
  const vCross: any = varying(sideSign, 'vStrandCross');
  const vT: any = varying(strandT, 'vStrandT');
  const vSeed: any = varying(strandSeed, 'vStrandSeed');
  const vAO: any = varying(aAO, 'vStrandAO');
  const vTanView: any = varying(
    rawTanView.div(max(length(rawTanView), float(1e-5))),
    'vStrandTanView',
  );
  const vSideView: any = varying(
    rawSideView.div(max(length(rawSideView), float(1e-5))),
    'vStrandSideView',
  );

  // --- FRAGMENT STAGE: Cylindrical Normal + Marschner R / TRT / TT Scattering ---
  const viewDir = normalize(positionViewDirection);
  const uCross = clamp(vCross, -0.98, 0.98);
  const cylZ = sqrt(max(float(0.04), float(1.0).sub(uCross.mul(uCross))));
  const cylNormal = normalize(viewDir.mul(cylZ).add(normalize(vSideView).mul(uCross)));

  // Per-strand melanin & tip sun-bleaching + natural salt-and-pepper graying
  let hairColor: any = mix(uBaseColor, uTipColor, smoothstep(0.30, 1.0, vT));
  const melaninJitter = float(0.78).add(vSeed.mul(0.44));
  hairColor = hairColor.mul(melaninJitter);

  // Organic salt-and-pepper silver strands
  const graySel = smoothstep(uGrayness.add(0.06), uGrayness.sub(0.06), vSeed);
  const silverCol = vec3(0.76, 0.77, 0.80);
  hairColor = mix(hairColor, silverCol, clamp(graySel.mul(smoothstep(0.0, 0.04, uGrayness)), 0.0, 0.94));

  // Root-to-tip depth occlusion + cylindrical edge micro-shading (gives each strand crisp 3D roundness!)
  const rootAO = mix(float(1.0).sub(uRootOcclusion.mul(0.68)), float(1.0), smoothstep(0.0, 0.34, vT));
  const cylEdgeShade = float(0.74).add(cylZ.mul(0.26));
  const finalAlbedo: any = hairColor
    .mul(rootAO)
    .mul(vAO.x)
    .mul(vAO.y)
    .mul(cylEdgeShade);

  // Marschner-inspired R (cuticle primary), TRT (shifted colored secondary), TT (backlit transmission)
  const keyDirView = normalize(cameraViewMatrix.mul(vec4(uKeyLightDir, 0.0)).xyz);
  const halfVec = normalize(viewDir.add(keyDirView));
  const tFlow = normalize(vTanView);

  // Cuticle scale tilt shifts R lobe slightly toward root and TRT lobe toward tip!
  const jitterShift = vSeed.sub(0.5).mul(0.14);
  const tR = normalize(tFlow.add(cylNormal.mul(jitterShift.add(0.07))));
  const tTRT = normalize(tFlow.add(cylNormal.mul(jitterShift.sub(0.13))));

  const tdothR = dot(tR, halfVec);
  const sinTHR = sqrt(max(float(0.0), float(1.0).sub(tdothR.mul(tdothR))));
  const tdothTRT = dot(tTRT, halfVec);
  const sinTHTRT = sqrt(max(float(0.0), float(1.0).sub(tdothTRT.mul(tdothTRT))));

  const expR = mix(float(96.0), float(28.0), clamp(uRoughness, 0.14, 0.88));
  const expTRT = mix(float(36.0), float(12.0), clamp(uRoughness, 0.14, 0.88));

  // Wrap-diffuse cylindrical light visibility so shadow side stays soft without popping
  const ndlCyl = smoothstep(-0.22, 0.65, dot(cylNormal, keyDirView));

  const lobeR = pow(sinTHR, expR).mul(0.16);
  const lobeTRT = pow(sinTHTRT, expTRT).mul(0.22);

  // Backlit TT translucent halo when light shines from behind the hair silhouette!
  const backAlign = pow(clamp(dot(viewDir, keyDirView.negate()), 0.0, 1.0), float(3.5));
  const rimEdge = pow(clamp(float(1.0).sub(cylZ), 0.0, 1.0), float(1.5));
  const lobeTT = backAlign.mul(float(0.22).add(rimEdge.mul(0.28))).mul(smoothstep(0.15, 0.85, vT));

  const primaryTint = hairColor.mul(0.45).add(vec3(0.42, 0.40, 0.38));
  const secondaryTint = hairColor.mul(1.35).add(vec3(0.04, 0.03, 0.025));

  const realisticScat = primaryTint
    .mul(lobeR)
    .add(secondaryTint.mul(lobeTRT))
    .mul(ndlCyl)
    .add(secondaryTint.mul(lobeTT));

  const stylizedBand = smoothstep(0.88, 0.96, sinTHR).mul(0.22).mul(ndlCyl);
  const stylizedScat = primaryTint.mul(stylizedBand);

  const scattering = mix(realisticScat, stylizedScat, uStylized)
    .mul(uSpecularIntensity)
    .mul(rootAO)
    .mul(vAO.x);

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.46,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });

  material.positionNode = expandedPosition;
  material.normalNode = cylNormal;
  material.colorNode = vec4(finalAlbedo, float(1.0));
  material.roughnessNode = clamp(uRoughness.add(0.18), 0.24, 0.88);
  material.metalnessNode = float(0.0);
  material.emissiveNode = scattering;

  const uniforms = {
    uBaseColor,
    uTipColor,
    uGrayness,
    uRoughness,
    uSpecularIntensity,
    uRootOcclusion,
    uMinWidthScale,
    uStylized,
    uKeyLightDir,
  };

  return {
    material,
    uniforms,
    setParams(patch: Partial<SubstrateStrandHairParams>) {
      if (patch.baseColor !== undefined) {
        uBaseColor.value.set(patch.baseColor);
        if (patch.tipColor === undefined) {
          uTipColor.value.copy(uBaseColor.value).lerp(new THREE.Color('#c8a47c'), 0.18);
        }
      }
      if (patch.tipColor !== undefined) uTipColor.value.set(patch.tipColor);
      if (patch.grayness !== undefined) uGrayness.value = patch.grayness;
      if (patch.roughness !== undefined) uRoughness.value = patch.roughness;
      if (patch.specularIntensity !== undefined) uSpecularIntensity.value = patch.specularIntensity;
      if (patch.rootOcclusion !== undefined) uRootOcclusion.value = patch.rootOcclusion;
      if (patch.minPixelWidthScale !== undefined) uMinWidthScale.value = patch.minPixelWidthScale;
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
