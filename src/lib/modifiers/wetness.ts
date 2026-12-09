import {
  Fn,
  If,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  float,
  length,
  max,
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
import { blendViewNormals, heightLerp, verticalLayer, type SubstrateSlab } from '../core/operators';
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
  /** Whether this material respects overhead shelter (`WorldSurfaceField.A`; false for roofs/awnings). */
  readonly respectShelter?: boolean;
  /** World-space surface field (B = puddle basins, A = overhead shelter). */
  readonly field: WorldSurfaceField;
  /** Optional distance (m) beyond which fine raindrop ripples fade & skip evaluation (default 52). */
  readonly uRippleMaxDist?: any;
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
export function evaluateWetnessNormalView(
  baseNormalView: any,
  baseHeight: any,
  params: WetnessParams,
): any {
  if (!params.allowPuddles) return baseNormalView;
  const wpXZ = positionWorld.xz;
  const fieldSample = params.field.sampleNode(wpXZ);
  const puddleBasin = fieldSample.z;
  const shelter = params.respectShelter !== false ? fieldSample.w : float(0.0);
  const openSky = float(1.0).sub(clamp(shelter, 0.0, 1.0));
  const upMask = smoothstep(0.62, 0.9, normalWorldGeometry.y);

  const macroBasin = substrateFbm3(wpXZ.mul(0.11).add(vec2(9.4, 23.1)));
  const basinPool = smoothstep(float(0.36), float(0.74), macroBasin.add(puddleBasin.mul(0.55)));
  const puddleDrive = clamp(
    params.uPuddleAmount
      .mul(upMask)
      .mul(openSky)
      .mul(params.uEnabled)
      .mul(basinPool.mul(1.15)),
    0.0,
    1.0,
  );

  const waterHeight = float(0.52).add(puddleBasin.mul(0.24));
  const hA = baseHeight.add(float(1.0).sub(puddleDrive));
  const hB = waterHeight.add(puddleDrive);
  const puddleMask = smoothstep(hA.sub(0.055), hA.add(0.055), hB).mul(smoothstep(0.0, 0.04, puddleDrive));

  const rippleMax = params.uRippleMaxDist ?? float(52.0);
  const rippleGrad = Fn(() => {
    const out = vec2(0.0).toVar();
    const camDist = length(cameraPosition.sub(positionWorld));
    const distFade = float(1.0).sub(smoothstep(rippleMax.mul(0.55), max(rippleMax, float(1.0)), camDist));
    const effRain = clamp(params.uRainIntensity, 0.0, 1.0).mul(distFade);
    If(effRain.greaterThan(float(0.004)).and(puddleMask.greaterThan(float(0.004))), () => {
      out.assign(substrateRainRipples(wpXZ, params.uTime, effRain));
    });
    return out;
  })();
  const rippleNormalView = gradientToViewNormal(rippleGrad, float(1.0));
  const flatUpView = normalize(cameraViewMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz);
  const waterNormalView = normalize(mix(flatUpView, rippleNormalView, clamp(params.uRainIntensity, 0.0, 1.0)));

  return blendViewNormals(baseNormalView, waterNormalView, puddleMask);
}

export function evaluateWetnessAndPuddles(
  baseSlab: SubstrateSlab,
  params: WetnessParams,
  options?: { skipNormal?: boolean },
): WetnessEvaluation {
  const wpXZ = positionWorld.xz;
  const fieldSample = params.field.sampleNode(wpXZ);
  const puddleBasin = fieldSample.z;
  const shelter = params.respectShelter !== false ? fieldSample.w : float(0.0);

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
  // Decoupled from uWetness so standing puddles can sit in road basins & potholes even on dry sunny asphalt!
  const macroBasin = substrateFbm3(wpXZ.mul(0.11).add(vec2(9.4, 23.1)));
  // Shape organic distinct pools (~35-55% coverage at high puddleAmount) instead of uniform flooding!
  const basinPool = smoothstep(float(0.36), float(0.74), macroBasin.add(puddleBasin.mul(0.55)));
  const puddleDrive = clamp(
    params.uPuddleAmount
      .mul(upMask)
      .mul(openSky)
      .mul(params.uEnabled)
      .mul(basinPool.mul(1.15)),
    0.0,
    1.0,
  );

  // Subtle dark damp shoreline ring around standing puddles even when surrounding asphalt is dry
  const shoreDamp = smoothstep(float(0.08), float(0.45), puddleDrive).mul(float(1.0).sub(wetMask)).mul(0.55);
  const shoreSlab: SubstrateSlab = {
    ...dampSlab,
    albedo: dampSlab.albedo.mul(float(1.0).sub(shoreDamp.mul(porosityNode).mul(0.42))),
    roughness: clamp(mix(dampSlab.roughness, float(0.22), shoreDamp.mul(0.65)), 0.08, 0.98),
  };

  // Live concentric raindrop ripples across standing water (gated by uRippleMaxDist & puddleDrive!)
  const rippleMax = params.uRippleMaxDist ?? float(52.0);
  const rippleGrad = Fn(() => {
    const out = vec2(0.0).toVar();
    const camDist = length(cameraPosition.sub(positionWorld));
    const distFade = float(1.0).sub(smoothstep(rippleMax.mul(0.55), max(rippleMax, float(1.0)), camDist));
    const effRain = clamp(params.uRainIntensity, 0.0, 1.0).mul(distFade);
    If(effRain.greaterThan(float(0.004)).and(puddleDrive.greaterThan(float(0.004))), () => {
      out.assign(substrateRainRipples(wpXZ, params.uTime, effRain));
    });
    return out;
  })();
  const waterNormalView = options?.skipNormal
    ? shoreSlab.normalView
    : normalize(
        mix(
          normalize(cameraViewMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz),
          gradientToViewNormal(rippleGrad, float(1.0)),
          clamp(params.uRainIntensity, 0.0, 1.0),
        ),
      );

  // Standing water is glossy dark-absorbing over asphalt/concrete with subtle sky sheen & crisp ripples
  const rippleEdge = clamp(rippleGrad.length().mul(2.1), 0.0, 1.0);
  const puddleSlab: SubstrateSlab = {
    albedo: shoreSlab.albedo.mul(0.42).add(vec3(0.035, 0.055, 0.085).mul(float(0.75).add(rippleEdge.mul(0.65)))),
    roughness: float(0.022),
    metalness: float(0.08),
    normalView: waterNormalView,
    // Water surface sits slightly above low cavities (height ~0.52) so Height-Lerp fills crevices first!
    height: float(0.52).add(puddleBasin.mul(0.24)),
    emissive: (shoreSlab.emissive ?? vec3(0.0)).add(vec3(0.014, 0.022, 0.034).mul(rippleEdge)),
    displacementY: shoreSlab.displacementY,
  };

  const { slab: finalSlab, mask: puddleMask } = heightLerp(
    shoreSlab,
    puddleSlab,
    puddleDrive,
    0.055,
  );

  return {
    slab: finalSlab,
    puddleMask,
    wetMask: max(wetMask, puddleMask),
  };
}
