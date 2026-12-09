import {
  cameraPosition,
  clamp,
  dot,
  float,
  floor,
  fract,
  length,
  mix,
  normalWorldGeometry,
  normalize,
  positionWorld,
  pow,
  smoothstep,
  vec2,
  vec3,
} from 'three/tsl';
import {
  gradientToViewNormal,
  substrateHash21,
  substrateSnowDriftHeight,
  substrateValueNoise,
} from '../core/noise';
import { blendViewNormals, verticalLayer, type SubstrateSlab } from '../core/operators';
import type { WorldSurfaceField } from '../fields/WorldSurfaceField';

export interface SnowParams {
  /** Global snow accumulation in [0, 1] (0 = clear, 1 = deep winter blanket). */
  readonly uSnowAmount: any;
  /** Peak vertical 3D snow displacement thickness in meters (e.g. 0.08–0.28 m). */
  readonly uSnowThickness: any;
  /** Street plow level in [0, 1] (0 = unplowed snow-blanketed streets, 1 = cleanly plowed lanes + berms). */
  readonly uPlowLevel: any;
  /** Global surface wetness in [0, 1] (drives wet road-edge slush only when actively thawing/wet). */
  readonly uWetness: any;
  /** World-space normalized wind direction in XZ (`vec2`). */
  readonly uWindDir: any;
  /** World-space sun direction (`vec3`) for micro-flake glints & cool shadow scatter. */
  readonly uSunDir: any;
  /** Direct sunlight strength in [0, 1] (0 at night/evening/heavy overcast, 1 in clear midday sun). */
  readonly uSunIntensity: any;
  /** Master enabled switch uniform (0 = off / Cartoon, 1 = active). */
  readonly uEnabled: any;
  /** Per-material snow multiplier (default 1.0; 0 disables snow on e.g. glowing lenses). */
  readonly snowWeight: number;
  /** Minimum world normal Y where snow sticks (default 0.48 — catches pitched roofs & tops, skips vertical walls). */
  readonly slopeThreshold: number;
  /** Whether vertex-level 3D snow displacement is enabled on this material. */
  readonly allowDisplacement: boolean;
  /** Per-material displacement multiplier (e.g. 1.0 terrain/roofs/medians, 0.55 props/cars, 0.85 roads with plowed berms). */
  readonly displacementScale: number;
  /** Whether this material respects plowed road clearance (`WorldSurfaceField.R`). */
  readonly respectPlowedLanes: boolean;
  /** World-space surface field (R = plowed clearance, G = tire tracks, A = shelter). */
  readonly field: WorldSurfaceField;
}

export interface SnowEvaluation {
  readonly slab: SubstrateSlab;
  /** Final snow coverage mask in [0, 1]. */
  readonly snowMask: any;
  /** Plowed-edge berm mask in [0, 1]. */
  readonly bermMask: any;
  /** Slush / dirty tire-track snow mask in [0, 1]. */
  readonly slushMask: any;
}

/**
 * Evaluates world-space snow coverage, wind-drift height, and plowed-lane berm ridge
 * cleanly in BOTH vertex stage (for 3D snow deformation!) and fragment stage (for shading & drift normals!).
 */
export function evaluateSnowFieldMetrics(
  worldPosXZ: any,
  worldNormY: any,
  params: SnowParams,
): {
  snowCoverage: any;
  driftHeight: any;
  bermMask: any;
  plowed: any;
  tireTrack: any;
  slopeMask: any;
} {
  const fieldSample = params.field.sampleNode(worldPosXZ);
  const plowedRaw = params.respectPlowedLanes ? clamp(fieldSample.x, 0.0, 1.0) : float(0.0);
  const tireTrack = params.respectPlowedLanes ? clamp(fieldSample.y, 0.0, 1.0) : float(0.0);
  const shelter = clamp(fieldSample.w, 0.0, 1.0);

  const openSky = float(1.0).sub(shelter.mul(0.92));
  const slopeMask = smoothstep(
    float(params.slopeThreshold),
    float(Math.min(0.98, params.slopeThreshold + 0.28)),
    worldNormY,
  );

  // Wind-sculpted 3D snow drift heightfield in [0, 1]
  const driftHeight = substrateSnowDriftHeight(worldPosXZ, params.uWindDir);

  // Plowed-lane clearing scaled smoothly & perceptually by uPlowLevel:
  //   0.0 = untouched snow-blanketed streets
  //   0.25–0.75 = progressive wheel-rut clearing, slushy patchwork & growing curb snowbanks
  //   1.0 = cleanly scraped dark flat asphalt (exact 0 snow once plowedRaw >= 0.52) + full berms!
  const plowStrength = clamp(params.uPlowLevel, 0.0, 1.0);
  const bermRise = smoothstep(float(0.02), float(0.18), plowedRaw);
  const bermFall = float(1.0).sub(smoothstep(float(0.24), float(0.46), plowedRaw));
  const bermMask = bermRise.mul(bermFall).mul(smoothstep(float(0.04), float(0.42), plowStrength));
  const laneMask = smoothstep(float(0.18), float(0.52), plowedRaw);
  // Subtle organic patchiness + darker wheel tracks break through first as plowLevel rises!
  const rutCut = tireTrack.mul(0.32).add(driftHeight.mul(0.28)).mul(smoothstep(0.05, 0.35, plowStrength));
  const clearProgress = clamp(plowStrength.mul(1.18).add(rutCut.mul(float(1.0).sub(plowStrength))), 0.0, 1.0);
  const plowRetention = float(1.0).sub(laneMask.mul(clearProgress));

  const snowDrive = params.uSnowAmount
    .mul(params.snowWeight)
    .mul(params.uEnabled)
    .mul(slopeMask)
    .mul(openSky);

  // Height-modulated snow onset: drifts & crevices catch snow first before blanketing everything
  const driftBias = driftHeight
    .sub(0.5)
    .mul(0.28)
    .mul(smoothstep(0.02, 0.25, params.uSnowAmount));
  const baseOnset = smoothstep(float(0.05), float(0.54), snowDrive.add(driftBias));
  // Multiply AFTER onset so 0% -> 50% -> 100% Street Plow Level clears snow smoothly & linearly!
  const onset = baseOnset.mul(plowRetention);
  // Boost coverage strongly on plowed berms so snowbanks look solid & crusty
  const snowCoverage = clamp(
    onset.add(bermMask.mul(params.uSnowAmount).mul(0.88).mul(slopeMask).mul(params.uEnabled)),
    0.0,
    1.0,
  );

  return {
    snowCoverage,
    driftHeight,
    bermMask,
    plowed: plowedRaw,
    tireTrack,
    slopeMask,
  };
}

/**
 * Vertex-stage 3D Snow Accumulation Deformation (returns world-space vertical +Y displacement in meters).
 *
 * Physically puffs snow drifts over terrain, medians, roofs, props, and Webnite meshes,
 * raises sculpted plowed snow berms along road gutters/shoulders, and smoothly tapers to 0
 * on steep edges and inside plowed lanes so meshes never tear or block traffic.
 */
export function evaluateSnowDisplacementY(
  worldPosXZ: any,
  worldNormY: any,
  params: SnowParams,
): any {
  if (!params.allowDisplacement || params.displacementScale <= 0 || params.snowWeight <= 0) {
    return float(0.0);
  }
  const m = evaluateSnowFieldMetrics(worldPosXZ, worldNormY, params);
  // Restrict vertex puffing to genuinely upward-facing faces so vertical walls/edges never separate
  const safeUp = smoothstep(0.68, 0.92, worldNormY);
  // Base blanket + pillowy wind drift mounds + raised plowed-edge snow berms!
  const blanket = m.snowCoverage.mul(mix(float(0.34), float(1.0), m.driftHeight));
  const bermLift = m.bermMask.mul(params.uSnowAmount).mul(1.05).mul(params.uEnabled);
  const rawLift = blanket.add(bermLift).mul(params.uSnowThickness).mul(params.displacementScale).mul(safeUp);
  // Never inflate snow inside cleanly plowed/shoveled lanes (strictly 0.0 at plowLevel = 1.0!)
  const plowStrength = clamp(params.uPlowLevel, 0.0, 1.0);
  const plowClamp = float(1.0).sub(smoothstep(0.22, 0.44, m.plowed).mul(plowStrength));
  return rawLift.mul(plowClamp);
}

/**
 * Fragment-stage UE5 Substrate Snow Layer with:
 *   - Analytical 3D wind-drift & plowed-berm gradient normal perturbation (pillowy relief even on flat quads!)
 *   - Crusty road-edge slush & tire-rut mixing along plowed lanes
 *   - Cool blue-tinted shadow scatter & warm sunlit snow albedo
 *   - High-frequency view-dependent micro-flake crystal sparkle glints!
 */
export function evaluateSnowAccumulation(
  baseSlab: SubstrateSlab,
  params: SnowParams,
): SnowEvaluation {
  const wpXZ = positionWorld.xz;
  const m = evaluateSnowFieldMetrics(wpXZ, normalWorldGeometry.y, params);

  // Crisp height-lerp onto micro-surface cavities so snow nestles into brick mortar/asphalt pores first
  const cavityBoost = float(1.0).sub(baseSlab.height).mul(0.22);
  const snowMask = clamp(
    smoothstep(0.08, 0.72, m.snowCoverage.add(cavityBoost.mul(smoothstep(0.05, 0.4, m.snowCoverage)))),
    0.0,
    1.0,
  );

  // Analytical XZ gradient of the 3D wind-drift heightfield + plowed snow berm profile!
  // Gives thick, pillowy 3D snow mounds & crisp plowed-bank slopes even on coarse road/roof quads.
  const eps = float(0.22);
  const hC = m.driftHeight;
  const hX = substrateSnowDriftHeight(wpXZ.add(vec2(eps, 0.0)), params.uWindDir);
  const hZ = substrateSnowDriftHeight(wpXZ.add(vec2(0.0, eps)), params.uWindDir);

  let gradX: any = hX.sub(hC).div(eps).mul(params.uSnowThickness.mul(2.1).add(0.10));
  let gradZ: any = hZ.sub(hC).div(eps).mul(params.uSnowThickness.mul(2.1).add(0.10));

  if (params.respectPlowedLanes) {
    // Sample plowed field neighbors to sculpt 3D pillowy snowbank slopes along road edges!
    const plowStrength = clamp(params.uPlowLevel, 0.0, 1.0);
    const bermGain = smoothstep(float(0.04), float(0.42), plowStrength);
    const fX: any = params.field.sampleNode(wpXZ.add(vec2(eps, 0.0))).x;
    const fZ: any = params.field.sampleNode(wpXZ.add(vec2(0.0, eps))).x;
    const bC: any = m.bermMask;
    const bX: any = smoothstep(float(0.02), float(0.18), fX).mul(float(1.0).sub(smoothstep(float(0.24), float(0.46), fX))).mul(bermGain);
    const bZ: any = smoothstep(float(0.02), float(0.18), fZ).mul(float(1.0).sub(smoothstep(float(0.24), float(0.46), fZ))).mul(bermGain);
    const bermStrength = params.uSnowAmount.mul(params.uSnowThickness.mul(3.2).add(0.24));
    gradX = gradX.add(bX.sub(bC).div(eps).mul(bermStrength));
    gradZ = gradZ.add(bZ.sub(bC).div(eps).mul(bermStrength));
  }

  const snowNormalView = gradientToViewNormal(vec2(gradX, gradZ), float(1.0));
  // Softly blend underlying surface micro-normals into thin dusting, full pillowy drift normal when thick;
  // strictly zero normal perturbation when snowMask == 0 (cleanly plowed asphalt stays razor flat!)
  const thickBlend = smoothstep(0.15, 0.78, snowMask);
  const finalSnowNormal = blendViewNormals(
    baseSlab.normalView,
    snowNormalView,
    mix(float(0.35), float(0.92), thickBlend).mul(smoothstep(0.02, 0.16, snowMask)),
  );

  // Slushy/salted road-edge snow ONLY when actively wet/thawing AND streets are being plowed/driven!
  // Cold dry snow stays soft matte powder rather than turning into wet gray ice.
  const thawFactor = smoothstep(float(0.18), float(0.72), params.uWetness).mul(
    smoothstep(float(0.08), float(0.45), params.uPlowLevel),
  );
  const slushMask = clamp(
    m.plowed
      .mul(0.55)
      .add(m.tireTrack.mul(0.65))
      .mul(m.bermMask.add(0.28))
      .mul(snowMask)
      .mul(thawFactor),
    0.0,
    1.0,
  );

  // Physical snow albedo: soft powdery white-ivory with subtle fine powder grain & cool hollow tone
  const sunN = normalize(params.uSunDir);
  const directSun = smoothstep(float(0.24), float(0.56), sunN.y)
    .mul(clamp(params.uSunIntensity, 0.0, 1.0))
    .mul(smoothstep(float(0.18), float(0.65), dot(normalWorldGeometry, sunN)));
  const grainVar = substrateValueNoise(wpXZ.mul(14.0));
  const powderMicro = substrateValueNoise(wpXZ.mul(42.0));
  const pureSnow = mix(
    vec3(0.76, 0.83, 0.92),
    vec3(0.97, 0.98, 1.0),
    clamp(m.driftHeight.mul(0.68).add(0.32), 0.0, 1.0),
  ).mul(float(0.965).add(powderMicro.mul(0.055)));
  const slushColor = vec3(0.42, 0.45, 0.49);
  const snowAlbedo = mix(pureSnow, slushColor, slushMask.mul(0.72));

  // Fluffy powder snow is genuinely ultra-matte diffuse (~0.88-0.96 roughness, zero glossy ice SSR!);
  // only wet thawing road slush dips moderately (~0.56 granular damp snow).
  const snowRoughness = mix(
    clamp(float(0.92).add(grainVar.sub(0.5).mul(0.10)), 0.85, 0.98),
    float(0.56),
    slushMask,
  );

  // Delicate sub-centimeter circular sunlit ice-crystal glints (strictly gated by direct daytime sun,
  // zero self-luminous dots in evening/night/shadow, and softly faded with camera distance!)
  const toCam = cameraPosition.sub(positionWorld);
  const camDist = length(toCam);
  const viewDir = toCam.div(camDist.max(float(0.001)));
  const halfVec = normalize(viewDir.add(sunN));
  const crystalGrid = wpXZ.mul(86.0);
  const crystalCell = floor(crystalGrid);
  const crystalLocal = fract(crystalGrid);
  const jx = substrateHash21(crystalCell.add(vec2(13.7, 4.1)));
  const jy = substrateHash21(crystalCell.add(vec2(29.3, 19.7)));
  const crystalCenter = vec2(jx.mul(0.54).add(0.23), jy.mul(0.54).add(0.23));
  const dotShape = float(1.0).sub(smoothstep(float(0.0), float(0.19), length(crystalLocal.sub(crystalCenter))));
  const viewSparkle = substrateHash21(crystalCell.add(floor(halfVec.xz.mul(18.0))));
  const closeFade = float(1.0).sub(smoothstep(float(14.0), float(42.0), camDist));
  const flakeGlint = pow(smoothstep(float(0.96), float(1.0), viewSparkle), 2.0)
    .mul(dotShape)
    .mul(directSun)
    .mul(closeFade)
    .mul(snowMask)
    .mul(float(1.0).sub(slushMask))
    .mul(0.18);

  // Very subtle daytime icy-blue subsurface lift (strictly 0 in evening & night!)
  const sssLift = vec3(0.016, 0.024, 0.038).mul(directSun).mul(snowMask).mul(float(1.0).sub(slushMask.mul(0.8)));
  const snowEmissive = (baseSlab.emissive ?? vec3(0.0))
    .add(sssLift)
    .add(vec3(1.0, 0.98, 0.94).mul(flakeGlint));

  const snowSlab: SubstrateSlab = {
    albedo: snowAlbedo,
    roughness: snowRoughness,
    metalness: float(0.0),
    normalView: finalSnowNormal,
    height: clamp(float(0.65).add(m.driftHeight.mul(0.35)), 0.0, 1.0),
    emissive: snowEmissive,
    displacementY: baseSlab.displacementY,
  };

  const layered = verticalLayer(snowSlab, baseSlab, snowMask, {
    normalBlendScale: float(1.0),
  });

  return {
    slab: layered,
    snowMask,
    bermMask: m.bermMask.mul(params.uSnowAmount).mul(params.uEnabled),
    slushMask,
  };
}
