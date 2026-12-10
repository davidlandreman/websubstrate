import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  atan,
  clamp,
  float,
  length,
  max,
  mix,
  normalLocal,
  normalView,
  normalize,
  positionLocal,
  positionViewDirection,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateValueNoise } from '../core/noise';

export interface SubstrateEyeParams {
  /** Primary iris stroma color (e.g. `#3b6e8c`, `#5e3d24`, `#4b7a4f`). */
  readonly irisColor?: THREE.ColorRepresentation;
  /** Secondary inner collarette iris color (e.g. amber/gold central ring `#b68443`). */
  readonly secondaryIrisColor?: THREE.ColorRepresentation;
  /** Warm ivory sclera base color (default `#ede6de`). */
  readonly scleraColor?: THREE.ColorRepresentation;
  /** Limbal outer ring darkness in `[0..1]` (default `0.78`). */
  readonly limbalDarkness?: number;
  /** Iris radius in normalized front-hemisphere UV space (default `0.26`). */
  readonly irisRadius?: number;
  /** Pupil radius fraction of iris radius in `[0.18..0.68]` (default `0.34`). */
  readonly pupilDilation?: number;
  /** Subtle peripheral sclera vascular tint in `[0..1]` (default `0.28`). */
  readonly scleraRedness?: number;
  /** Cornea wetness / specular clearcoat intensity in `[0..1]` (default `1.0`). */
  readonly wetness?: number;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
}

export interface SubstrateEyeMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uIrisColor: any;
    readonly uSecondaryIrisColor: any;
    readonly uScleraColor: any;
    readonly uLimbalDarkness: any;
    readonly uIrisRadius: any;
    readonly uPupilDilation: any;
    readonly uScleraRedness: any;
    readonly uWetness: any;
    readonly uStylized: any;
  };
  setParams(patch: Partial<SubstrateEyeParams>): void;
  dispose(): void;
}

/**
 * UE5 Substrate-inspired Eye BSDF material for Three.js WebGPU.
 *
 * Designed for eyeballs whose front pupil axis aligns with local `+Z` (where `uv = (0.5, 0.5)`
 * sits at the center of the cornea/pupil):
 * - Procedural radial iris fibers, inner collarette ring, crypt variation & dark limbal border
 * - Faux corneal refraction parallax so the iris shifts naturally behind the glossy cornea dome
 * - Warm organic sclera with peripheral vascularity & upper-lid ambient shadow
 * - Ultra-crisp glossy cornea clearcoat for lifelike studio catchlights
 */
export function createSubstrateEyeMaterial(
  options: SubstrateEyeParams = {},
): SubstrateEyeMaterialHandle {
  const uIrisColor = uniform(new THREE.Color(options.irisColor ?? '#3d6b85'));
  const uSecondaryIrisColor = uniform(new THREE.Color(options.secondaryIrisColor ?? '#9a7a42'));
  const uScleraColor = uniform(new THREE.Color(options.scleraColor ?? '#ede6de'));
  const uLimbalDarkness = uniform(options.limbalDarkness ?? 0.82);
  const uIrisRadius = uniform(options.irisRadius ?? 0.34);
  const uPupilDilation = uniform(options.pupilDilation ?? 0.34);
  const uScleraRedness = uniform(options.scleraRedness ?? 0.28);
  const uWetness = uniform(options.wetness ?? 1.0);
  const uStylized = uniform(options.stylized ?? 0.0);

  // Project front hemisphere directly from normalized local position (z > 0 is front of eye)
  // so eyeball UV seams never distort the concentric iris!
  const pUnit = normalize(positionLocal);
  const frontMask = smoothstep(-0.05, 0.25, pUnit.z);

  // Subtle view-parallax refraction offset inside the iris plane
  const viewDir = normalize(positionViewDirection);
  const nV = normalize(normalView);
  const refractOffset = vec2(viewDir.x.sub(nV.x), viewDir.y.sub(nV.y)).mul(0.032);

  // Local planar iris coordinates centered on +Z pole
  const baseXY = vec2(pUnit.x, pUnit.y);
  const irisXY = baseXY.add(refractOffset.mul(frontMask));
  const r = length(irisXY);
  const rNorm = clamp(r.div(max(uIrisRadius, float(0.05))), 0.0, 2.0);
  const angle = atan(irisXY.y, irisXY.x);

  // Procedural iris stroma fibers (radial streaks + subtle cellular crypts)
  const fiberCoordA = vec2(angle.mul(14.0), rNorm.mul(3.5));
  const fiberCoordB = vec2(angle.mul(29.0).add(4.2), rNorm.mul(7.0));
  const fibersA = substrateValueNoise(fiberCoordA);
  const fibersB = substrateValueNoise(fiberCoordB);
  const radialStreaks = fibersA.mul(0.62).add(fibersB.mul(0.38));

  // Inner golden/hazel collarette band around the pupil
  const collarette = smoothstep(0.68, 0.32, rNorm).mul(smoothstep(0.18, 0.42, rNorm));
  const irisBase = mix(uIrisColor, uSecondaryIrisColor, collarette.mul(0.72));
  const irisDetailed = irisBase.mul(float(0.68).add(radialStreaks.mul(0.62)));

  // Stylized graphic iris ring blend
  const stylizedIris = mix(uIrisColor.mul(0.85), uSecondaryIrisColor.mul(1.15), collarette.mul(0.55));
  let irisCol: any = mix(irisDetailed, stylizedIris, uStylized.mul(0.75));

  // Subtle concave iris bowl self-shadowing (top slightly shadowed by upper lid, lower bright caustic bounce!)
  const causticGlow = smoothstep(0.2, -0.85, irisXY.y.div(max(uIrisRadius, float(0.05)))).mul(0.28);
  const upperShadow = smoothstep(0.05, 0.85, pUnit.y).mul(0.32);
  irisCol = irisCol.mul(float(1.0).add(causticGlow).sub(upperShadow));

  // Outer dark limbal ring framing the iris
  const limbalBand = smoothstep(0.74, 0.96, rNorm).mul(float(1.0).sub(smoothstep(0.97, 1.07, rNorm)));
  const limbalCol = uIrisColor.mul(float(0.20));
  irisCol = mix(irisCol, limbalCol, limbalBand.mul(uLimbalDarkness));

  // Crisp pupil aperture in the center
  const pupilEdge = clamp(uPupilDilation, 0.16, 0.72);
  const pupilMask = float(1.0).sub(smoothstep(pupilEdge.sub(0.035), pupilEdge.add(0.035), rNorm));
  irisCol = mix(irisCol, vec3(0.008, 0.008, 0.010), pupilMask);

  // Sclera with subtle peripheral redness/veining and eyelid ambient occlusion
  const scleraVec: any = uScleraColor;
  const scleraVeinNoise = substrateValueNoise(vec2(angle.mul(8.0), r.mul(12.0)));
  const periphery = smoothstep(uIrisRadius.mul(1.15), float(0.88), r);
  const pinkSclera = scleraVec.mul(vec3(1.0, 0.74, 0.72));
  const scleraTinted = mix(
    scleraVec,
    pinkSclera,
    periphery.mul(uScleraRedness).mul(float(0.55).add(scleraVeinNoise.mul(0.45))),
  );
  const scleraFinal = scleraTinted.mul(float(1.0).sub(smoothstep(0.18, 0.82, pUnit.y).mul(0.22)));

  // Soft anatomical transition across the limbus from iris to sclera
  const irisMask = float(1.0).sub(smoothstep(0.95, 1.06, rNorm)).mul(frontMask);
  const finalAlbedo = mix(scleraFinal, irisCol, irisMask);

  // Roughness & cornea clearcoat (mirror-like wet cornea over iris, soft satin wet sclera)
  const finalRoughness = mix(float(0.14), float(0.045), irisMask);
  const finalClearcoat = clamp(uWetness, 0.0, 1.0);
  const finalClearcoatRoughness = mix(float(0.055), float(0.022), irisMask);

  // Tiny subtle iris subsurface caustic emissive lift so dark eyes still read vividly
  const eyeAmbientBounce = irisCol.mul(irisMask).mul(float(1.0).sub(pupilMask)).mul(0.10);

  // Keep reference to uv() / normalLocal so geometry attributes stay cleanly bound
  const _keepUv = uv().x.mul(0.0).add(normalLocal.z.mul(0.0));

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.08,
    metalness: 0.0,
    ior: 1.38,
  });
  material.colorNode = vec4(finalAlbedo.add(vec3(_keepUv)), float(1.0));
  material.roughnessNode = finalRoughness;
  material.metalnessNode = float(0.0);
  material.clearcoatNode = finalClearcoat;
  material.clearcoatRoughnessNode = finalClearcoatRoughness;
  material.emissiveNode = eyeAmbientBounce;

  const uniforms = {
    uIrisColor,
    uSecondaryIrisColor,
    uScleraColor,
    uLimbalDarkness,
    uIrisRadius,
    uPupilDilation,
    uScleraRedness,
    uWetness,
    uStylized,
  };

  return {
    material,
    uniforms,
    setParams(patch: Partial<SubstrateEyeParams>) {
      if (patch.irisColor !== undefined) uIrisColor.value.set(patch.irisColor);
      if (patch.secondaryIrisColor !== undefined) uSecondaryIrisColor.value.set(patch.secondaryIrisColor);
      if (patch.scleraColor !== undefined) uScleraColor.value.set(patch.scleraColor);
      if (patch.limbalDarkness !== undefined) uLimbalDarkness.value = patch.limbalDarkness;
      if (patch.irisRadius !== undefined) uIrisRadius.value = patch.irisRadius;
      if (patch.pupilDilation !== undefined) uPupilDilation.value = patch.pupilDilation;
      if (patch.scleraRedness !== undefined) uScleraRedness.value = patch.scleraRedness;
      if (patch.wetness !== undefined) uWetness.value = patch.wetness;
      if (patch.stylized !== undefined) uStylized.value = patch.stylized;
    },
    dispose() {
      material.dispose();
    },
  };
}
