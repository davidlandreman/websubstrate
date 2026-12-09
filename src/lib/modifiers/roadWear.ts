import {
  Fn,
  If,
  cameraPosition,
  clamp,
  float,
  length,
  max,
  mix,
  normalWorldGeometry,
  positionWorld,
  smoothstep,
  vec2,
  vec3,
} from 'three/tsl';
import {
  gradientToViewNormal,
  substrateFbm3,
  substrateValueNoise,
} from '../core/noise';
import { blendViewNormals, type SubstrateSlab } from '../core/operators';
import type { WorldSurfaceField } from '../fields/WorldSurfaceField';

export interface RoadWearParams {
  /** Global road wear strength uniform in [0, 1]. */
  readonly uRoadWear: any;
  /** Master enabled switch uniform (0 = off / Cartoon, 1 = active). */
  readonly uEnabled: any;
  /** Per-material road wear weight (0 disables on non-road surfaces, 1 = full asphalt road). */
  readonly materialWearWeight: number;
  /** Optional world-space field (G channel = driving-lane tire track wear). */
  readonly field: WorldSurfaceField;
  /** Optional distance (m) beyond which subtle tire-rut normal gradients skip cleanly (default 65). */
  readonly uNormalLodMax?: any;
}

export interface RoadWearEvaluation {
  readonly slab: SubstrateSlab;
  /** Diagnostic mask [0, 1] showing tire-track polishing, wheel-path darkening & subtle shoulder aging. */
  readonly wearMask: any;
}

/**
 * Evaluates subtle tire-rut normal relief along driving-lane wheel tracks (Pass 2 / NORMAL sub-build).
 * Avoids low-frequency procedural noise swirls; sharp cracks & potholes are delivered via high-res PBR decals.
 */
export function evaluateRoadWearNormalView(
  baseNormalView: any,
  params: RoadWearParams,
): any {
  const normalMax = params.uNormalLodMax ?? float(65.0);
  return Fn(() => {
    const outNormal = vec3(baseNormalView).toVar();
    const camDist = length(cameraPosition.sub(positionWorld));
    const lodFade = float(1.0).sub(smoothstep(normalMax.mul(0.65), max(normalMax, float(1.0)), camDist));
    const active = clamp(
      params.uRoadWear.mul(params.materialWearWeight).mul(params.uEnabled).mul(lodFade),
      0.0,
      1.0,
    );
    If(active.greaterThan(float(0.01)), () => {
      const upMask = smoothstep(0.72, 0.92, normalWorldGeometry.y);
      const weight = active.mul(upMask);
      const wpXZ = positionWorld.xz;

      const eps = float(0.14);
      const tC = clamp(params.field.sampleNode(wpXZ).y, 0.0, 1.0);
      const tX = clamp(params.field.sampleNode(wpXZ.add(vec2(eps, 0.0))).y, 0.0, 1.0);
      const tZ = clamp(params.field.sampleNode(wpXZ.add(vec2(0.0, eps))).y, 0.0, 1.0);
      const rutGrad = vec2(tX.sub(tC), tZ.sub(tC)).div(eps).mul(-0.028).mul(weight);
      const rutNormalView = gradientToViewNormal(rutGrad, float(1.0));
      outNormal.assign(blendViewNormals(outNormal, rutNormalView, clamp(weight.mul(0.55), 0.0, 1.0)));
    });
    return outNormal;
  })();
}

/**
 * Evaluates UE5 Substrate-style field-driven road surface wear:
 *   1. Authentic driving-lane tire-track rubber darkening, aggregate polishing & concave wheel-rut micro-depth
 *      from `WorldSurfaceField.G`
 *   2. Sun-bleached/dusty rougher aggregate contrast outside wheel paths (shoulders & lane centers)
 *   3. Subtle fine aggregate micro-grain (zero blurry low-frequency noise swirls — sharp cracks, tar seams,
 *      spalled potholes & skid marks are stamped as high-res PBR decals via `WorldDecalSystem`!)
 */
export function evaluateRoadWear(
  baseSlab: SubstrateSlab,
  params: RoadWearParams,
  options?: { skipNormal?: boolean },
): RoadWearEvaluation {
  const active = clamp(
    params.uRoadWear.mul(params.materialWearWeight).mul(params.uEnabled),
    0.0,
    1.0,
  );
  // Apply strictly to upward-facing road deck surfaces
  const upMask = smoothstep(0.72, 0.92, normalWorldGeometry.y);
  const weight = active.mul(upMask);

  const wpXZ = positionWorld.xz;
  const fieldSample = params.field.sampleNode(wpXZ);
  const tireTrack = clamp(fieldSample.y, 0.0, 1.0);
  const plowedLane = clamp(fieldSample.x, 0.0, 1.0);

  // Fine stone-aggregate micro-grain (strictly high-frequency, zero blurry macro swirls!)
  const fineGrain = substrateValueNoise(wpXZ.mul(4.8).add(vec2(3.1, 8.7)));
  const microSpeck = substrateValueNoise(wpXZ.mul(13.5).add(vec2(17.2, 5.4)));
  const grainFactor = fineGrain.mul(0.6).add(microSpeck.mul(0.4));

  // 1. Driving-lane tire tracks: smooth rubber-burnished darkening & tighter polished stone aggregate
  const tireStrength = tireTrack.mul(weight);
  const tireDarken = float(1.0).sub(tireStrength.mul(0.32).mul(float(0.88).add(grainFactor.mul(0.24))));

  // 2. Subtle sun-bleached / dusty aggregate outside wheel tracks (shoulders & center strip look slightly paler)
  const shoulderDust = float(1.0)
    .sub(tireTrack)
    .mul(smoothstep(float(0.15), float(0.85), plowedLane))
    .mul(weight);
  const dustLift = mix(vec3(1.0), vec3(1.07, 1.06, 1.04), shoulderDust.mul(0.45));

  const finalAlbedo = baseSlab.albedo.mul(tireDarken).mul(dustLift);

  // Tire tracks polish aggregate noticeably smoother (catching sun/sky sheen); untouched shoulders stay matte
  const finalRoughness = clamp(
    baseSlab.roughness
      .sub(tireStrength.mul(0.24))
      .add(shoulderDust.mul(0.06))
      .add(grainFactor.sub(0.5).mul(0.05).mul(weight)),
    0.18,
    0.98,
  );

  const finalNormal = options?.skipNormal
    ? baseSlab.normalView
    : evaluateRoadWearNormalView(baseSlab.normalView, params);

  // Lower micro-height gently along tire ruts so rain puddles pool naturally inside worn wheel tracks!
  const finalHeight = clamp(
    baseSlab.height
      .sub(tireStrength.mul(0.22))
      .add(grainFactor.sub(0.5).mul(0.06).mul(weight)),
    0.0,
    1.0,
  );

  const wearMask = clamp(tireStrength.mul(0.92).add(shoulderDust.mul(0.18)), 0.0, 1.0);

  return {
    slab: {
      albedo: finalAlbedo,
      roughness: finalRoughness,
      metalness: baseSlab.metalness,
      normalView: finalNormal,
      height: finalHeight,
      emissive: baseSlab.emissive,
      displacementY: baseSlab.displacementY,
    },
    wearMask,
  };
}

/**
 * Post-Decal Road Grime, Curb/Gutter Silt & Dirty Bitumen Over-Layer (Stage A3).
 *
 * Runs AFTER projected road markings/decals and BEFORE rain wetness/puddles & snow so:
 *   1. Height-blended curb/gutter silt & brake dust hug road edges (`WorldSurfaceField.R` edge band)
 *      and naturally creep over white shoulder lines & curb seams.
 *   2. Dark weathered road grit & tire-dust settle into low micro-height cavities ACROSS both asphalt
 *      and painted lines, unifying markings into the worn street surface (GTA VI / RAGE style).
 *   3. Subtle center-of-lane engine/exhaust grime darkens the oil-drip zone between left & right wheel tracks.
 */
export function evaluatePostDecalRoadGrime(
  baseSlab: SubstrateSlab,
  params: RoadWearParams,
): { slab: SubstrateSlab; grimeMask: any } {
  const active = clamp(
    params.uRoadWear.mul(params.materialWearWeight).mul(params.uEnabled),
    0.0,
    1.0,
  );
  const upMask = smoothstep(0.72, 0.92, normalWorldGeometry.y);
  const weight = active.mul(upMask);

  const wpXZ = positionWorld.xz;
  const fieldSample = params.field.sampleNode(wpXZ);
  const plowedLane = clamp(fieldSample.x, 0.0, 1.0);
  const tireTrack = clamp(fieldSample.y, 0.0, 1.0);

  // 1. Curb / gutter silt & brake-dust accumulation along road-edge transition band of WorldSurfaceField.R
  // Strictly 0 when road field is unstamped; peaks right along the concrete curb & shoulder fog line!
  const gutterBand = smoothstep(float(0.02), float(0.16), plowedLane).mul(
    float(1.0).sub(smoothstep(float(0.42), float(0.88), plowedLane)),
  );
  const siltPatch = substrateFbm3(wpXZ.mul(1.35).add(vec2(11.3, 4.7)));
  const siltGrit = substrateValueNoise(wpXZ.mul(14.5).add(vec2(5.1, 19.3)));
  const lowCavity = smoothstep(float(0.76), float(0.18), baseSlab.height);
  const siltHeight = smoothstep(float(0.24), float(0.78), lowCavity.mul(0.58).add(siltPatch.mul(0.56)));
  const gutterSilt = clamp(gutterBand.mul(siltHeight).mul(weight).mul(0.84), 0.0, 0.78);

  const siltColor = vec3(0.155, 0.146, 0.132).mul(float(0.82).add(siltGrit.mul(0.36)));

  // 2. Unified post-decal dirty road film settling into recessed asphalt pores across BOTH asphalt & lines
  const grimePatch = substrateFbm3(wpXZ.mul(0.65).add(vec2(23.7, 9.4)));
  const poreGrime = clamp(
    lowCavity
      .mul(float(0.20).add(tireTrack.mul(0.38)).add(grimePatch.mul(0.26)))
      .mul(weight)
      .mul(0.46),
    0.0,
    0.45,
  );
  const grimeColor = vec3(0.072, 0.075, 0.080);

  let outAlbedo = mix(baseSlab.albedo, grimeColor, poreGrime);
  outAlbedo = mix(outAlbedo, siltColor, gutterSilt);

  // Gutter silt is dry dusty matte; pore grime stays satin-matte
  let outRough = mix(baseSlab.roughness, float(0.86), poreGrime.mul(0.45));
  outRough = mix(outRough, float(0.95), gutterSilt);

  // Dusty gutter silt attenuates underlying metallic shine slightly (e.g. curbside drain frame edge)
  const outMetal = baseSlab.metalness.mul(float(1.0).sub(gutterSilt.mul(0.75)));

  const grimeMask = clamp(gutterSilt.mul(0.85).add(poreGrime.mul(0.55)), 0.0, 1.0);

  return {
    slab: {
      albedo: outAlbedo,
      roughness: clamp(outRough, 0.04, 0.98),
      metalness: outMetal,
      normalView: baseSlab.normalView,
      height: baseSlab.height,
      emissive: baseSlab.emissive,
      displacementY: baseSlab.displacementY,
    },
    grimeMask,
  };
}
