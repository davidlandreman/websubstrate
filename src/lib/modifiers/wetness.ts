import {
  cameraViewMatrix,
  clamp,
  float,
  mix,
  normalWorldGeometry,
  normalize,
  positionWorld,
  smoothstep,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  gradientToViewNormal,
  substrateFbm3,
  substrateRainRipples,
} from '../core/noise';
import { heightLerp, verticalLayer, type SubstrateSlab } from '../core/operators';
import type { WorldSurfaceField } from '../fields/WorldSurfaceField';

export interface WetnessParams {
  /** Global surface wetness in [0, 1] (0 = bone dry, 1 = soaked). */
  readonly uWetness: any;
  /** Active rainfall intensity in [0, 1] driving live concentric puddle ripples. */
  readonly uRainIntensity: any;
  /** Standing puddle coverage multiplier in [0, 1]. */
  readonly uPuddleAmount: any;
  /** Elapsed simulation/wall clock in seconds for animated ripples. */
  readonly uTime: any;
  /** Master enabled switch uniform (0 = off / Cartoon, 1 = active). */
  readonly uEnabled: any;
  /** Surface porosity in [0, 1]: asphalt/concrete/brick ~0.85, wood ~0.65, painted metal ~0.08. */
  readonly porosity: number;
  /** Whether standing puddles can pool on upward faces of this material (roads, plazas, roofs). */
  readonly allowPuddles: boolean;
  /** World-space surface field (B = puddle basins, A = overhead shelter). */
  readonly field: WorldSurfaceField;
}

export interface WetnessEvaluation {
  readonly slab: SubstrateSlab;
  /** Standing puddle coverage mask in [0, 1]. */
  readonly puddleMask: any;
  /** Effective wet film coverage in [0, 1]. */
  readonly wetMask: any;
}

/**
 * Evaluates UE5 Substrate-style rain wetness & standing puddles:
 *   1. Vertical water-film layering with porosity-dependent Beer-Lambert albedo darkening
 *      (porous asphalt/concrete/brick darkens realistically when wet; metals stay bright!)
 *   2. Smooth micro-film roughness drop (high-clarity WebLumen / sky reflections!)
 *   3. Height-lerped mirror-smooth puddles pooling in surface depressions + WorldSurfaceField.B basins
 *   4. Live animated concentric raindrop ripples perturbing puddle normals when raining
 */
export function evaluateWetnessAndPuddles(
  baseSlab: SubstrateSlab,
  params: WetnessParams,
): WetnessEvaluation {
  const wpXZ = positionWorld.xz;
  const fieldSample = params.field.sampleNode(wpXZ);
  const puddleBasin = fieldSample.z;
  const shelter = fieldSample.w;

  const openSky = float(1.0).sub(clamp(shelter, 0.0, 1.0));
  const upMask = smoothstep(0.62, 0.9, normalWorldGeometry.y);
  // Vertical walls get slight damp sheen from wind-blown rain; upward surfaces soak fully
  const rainExposure = mix(float(0.32), float(1.0), upMask).mul(openSky);
  const wetMask = clamp(params.uWetness.mul(rainExposure).mul(params.uEnabled), 0.0, 1.0);

  // 1. Thin wet film vertical coat: darkens porous substrate + drops roughness for glossy damp sheen
  const porosityNode = float(params.porosity);
  const wetDarken = wetMask.mul(porosityNode).mul(0.46);
  const dampRough = clamp(mix(baseSlab.roughness, float(0.14), wetMask.mul(0.82)), 0.08, 0.98);
  const dampSlab: SubstrateSlab = verticalLayer(
    {
      albedo: baseSlab.albedo.mul(float(1.0).sub(wetDarken)),
      roughness: dampRough,
      metalness: baseSlab.metalness,
      normalView: baseSlab.normalView,
      height: baseSlab.height,
      emissive: baseSlab.emissive,
      displacementY: baseSlab.displacementY,
    },
    baseSlab,
    wetMask,
    { transmittanceDarken: wetDarken, normalBlendScale: float(0.0) },
  );

  if (!params.allowPuddles) {
    return { slab: dampSlab, puddleMask: float(0.0), wetMask };
  }

  // 2. Standing puddles via Substrate Height-Lerp into organic low depressions & WorldSurfaceField.B basins
  const macroBasin = substrateFbm3(wpXZ.mul(0.11).add(vec2(9.4, 23.1)));
  // Shape organic distinct pools (~35-55% coverage at high puddleAmount) instead of uniform flooding!
  const basinPool = smoothstep(float(0.36), float(0.74), macroBasin.add(puddleBasin.mul(0.55)));
  const puddleDrive = clamp(
    params.uPuddleAmount
      .mul(params.uWetness)
      .mul(upMask)
      .mul(openSky)
      .mul(params.uEnabled)
      .mul(basinPool.mul(1.15)),
    0.0,
    1.0,
  );

  // Live concentric raindrop ripples across standing water
  const rippleGrad = substrateRainRipples(wpXZ, params.uTime, params.uRainIntensity);
  const rippleNormalView = gradientToViewNormal(rippleGrad, float(1.0));
  const flatUpView = normalize(cameraViewMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz);
  const waterNormalView = normalize(mix(flatUpView, rippleNormalView, clamp(params.uRainIntensity, 0.0, 1.0)));

  // Standing water is glossy dark-absorbing over asphalt/concrete with subtle sky sheen & crisp ripples
  const rippleEdge = clamp(rippleGrad.length().mul(2.1), 0.0, 1.0);
  const puddleSlab: SubstrateSlab = {
    albedo: dampSlab.albedo.mul(0.42).add(vec3(0.035, 0.055, 0.085).mul(float(0.75).add(rippleEdge.mul(0.65)))),
    roughness: float(0.022),
    metalness: float(0.08),
    normalView: waterNormalView,
    // Water surface sits slightly above low cavities (height ~0.52) so Height-Lerp fills crevices first!
    height: float(0.52).add(puddleBasin.mul(0.24)),
    emissive: (dampSlab.emissive ?? vec3(0.0)).add(vec3(0.014, 0.022, 0.034).mul(rippleEdge)),
    displacementY: dampSlab.displacementY,
  };

  const { slab: finalSlab, mask: puddleMask } = heightLerp(
    dampSlab,
    puddleSlab,
    puddleDrive,
    0.055,
  );

  return {
    slab: finalSlab,
    puddleMask,
    wetMask,
  };
}
