import {
  clamp,
  float,
  mix,
  normalWorldGeometry,
  positionWorld,
  smoothstep,
  vec2,
  vec3,
} from 'three/tsl';
import {
  gradientToViewNormal,
  substrateCrackMask,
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
}

export interface RoadWearEvaluation {
  readonly slab: SubstrateSlab;
  /** Diagnostic mask [0, 1] showing aggregate patching, tire tracks, and tar cracks. */
  readonly wearMask: any;
}

/**
 * Evaluates UE5 Substrate-style procedural + field-driven road surface variability:
 *   1. Rectangular/organic asphalt repair patches (slight dark fresh-patch vs aged sun-bleached aggregate)
 *   2. Driving-lane tire-track polishing & darkening from `WorldSurfaceField.G`
 *   3. Meandering dark glossy tar-sealed hairline cracks with recessed micro-normal relief
 *   4. Subtle oil-stain & curb shoulder grime pockets
 */
export function evaluateRoadWear(
  baseSlab: SubstrateSlab,
  params: RoadWearParams,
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

  // 1. Macro asphalt repair patches & aggregate weathering (breaks up long road tiling)
  const patchField = substrateFbm3(wpXZ.mul(0.085).add(vec2(5.2, 17.4)));
  const freshPatch = smoothstep(0.66, 0.72, patchField);
  const agedPatch = float(1.0).sub(smoothstep(0.28, 0.36, patchField));
  const fineGrain = substrateValueNoise(wpXZ.mul(2.8).add(vec2(3.1, 8.7)));

  // Fresh repair patches are slightly darker & tighter-grained; sun-aged patches slightly paler & rougher
  const patchTint = mix(
    vec3(1.0),
    vec3(0.76, 0.78, 0.81),
    freshPatch.mul(0.68).mul(weight),
  ).mul(mix(vec3(1.0), vec3(1.14, 1.13, 1.10), agedPatch.mul(0.45).mul(weight)));

  // 2. Tire-track darkening & rubber polishing inside driving lanes
  const tireDarken = float(1.0).sub(tireTrack.mul(0.22).mul(weight));
  const oilSpotting = smoothstep(
    0.68,
    0.86,
    substrateValueNoise(wpXZ.mul(0.62).add(vec2(21.4, 14.8))),
  )
    .mul(tireTrack)
    .mul(weight);

  // 3. Tar-sealed hairline cracks (dark matte-satin rubberized tar filler with subtle crease normal)
  const crackRaw = substrateCrackMask(wpXZ);
  const crackMask = crackRaw.mul(weight).mul(mix(0.45, 1.0, tireTrack));

  // Gentle inward crease normal perturbation (kept subtle so cracks stay dark tar without specular aliasing)
  const eps = float(0.08);
  const cX = substrateCrackMask(wpXZ.add(vec2(eps, 0.0)));
  const cZ = substrateCrackMask(wpXZ.add(vec2(0.0, eps)));
  const crackGrad = vec2(cX.sub(crackRaw), cZ.sub(crackRaw)).div(eps).mul(-0.016);
  const crackNormalView = gradientToViewNormal(crackGrad, float(1.0));

  // Compose final road-wear albedo, roughness, normal & micro-height
  const wornAlbedo = baseSlab.albedo
    .mul(patchTint)
    .mul(tireDarken)
    .mul(float(1.0).sub(oilSpotting.mul(0.32)));
  const tarColor = vec3(0.018, 0.020, 0.024);
  const finalAlbedo = mix(wornAlbedo, tarColor, crackMask.mul(0.9));

  // Tire tracks polish aggregate slightly smoother; aged patches roughen; tar cracks are matte-satin rubber
  const patchRough = baseSlab.roughness
    .add(agedPatch.mul(0.09).mul(weight))
    .sub(freshPatch.mul(0.08).mul(weight))
    .sub(tireTrack.mul(0.16).mul(weight))
    .sub(oilSpotting.mul(0.22));
  const finalRoughness = clamp(mix(patchRough, float(0.56), crackMask.mul(0.85)), 0.16, 0.98);

  const finalNormal = blendViewNormals(baseSlab.normalView, crackNormalView, crackMask.mul(0.32));
  // Lower micro-height slightly along tire ruts & cracks so rain puddles pool naturally in worn tracks!
  const finalHeight = clamp(
    baseSlab.height
      .sub(tireTrack.mul(0.22).mul(weight))
      .sub(crackMask.mul(0.18))
      .add(fineGrain.sub(0.5).mul(0.08)),
    0.0,
    1.0,
  );

  const wearMask = clamp(
    freshPatch.mul(0.55).add(tireTrack.mul(0.65)).add(crackMask.mul(0.95)).mul(weight),
    0.0,
    1.0,
  );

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
