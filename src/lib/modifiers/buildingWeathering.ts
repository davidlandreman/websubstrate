import * as THREE from 'three';
import {
  abs,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  dot,
  float,
  floor,
  fract,
  length,
  max,
  mix,
  normalWorldGeometry,
  normalize,
  positionWorld,
  select,
  smoothstep,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  substrateCrackMask,
  substrateFbm3,
  substrateHash21,
  substrateValueNoise,
} from '../core/noise';
import { blendViewNormals, type SubstrateSlab } from '../core/operators';

export type BuildingMasonryStyle = 'none' | 'raw_brick' | 'painted_brick' | 'stone_ashlar';

export type BuildingColorInput = readonly [number, number, number] | string | THREE.Color;

export interface BuildingWeatheringOptions {
  /**
   * Masonry & course blending style driven by incoming `slab.height` (bump/height map):
   * - `'none'`: skip masonry mortar/unit blending (default; ideal for stucco, concrete, siding, roofs)
   * - `'raw_brick'`: isolates recessed mortar joints (`height < mortarThreshold`) into chalky matte
   *   lime-sand mortar while adding per-brick kiln color & value variation on proud brick faces
   * - `'painted_brick'`: painted historic brick (e.g. Italianate brick townhouses) — preserves the
   *   painted wall color across both bricks & mortar, differentiates satin painted brick faces from
   *   matte recessed joints, adds subtle per-brick tonal variation, and optionally reveals warm clay
   *   brick undertones where lower/exposed paint has weathered
   * - `'stone_ashlar'`: subtle per-block warm/cool tonal & roughness variation with recessed joint AO
   */
  readonly masonryStyle?: BuildingMasonryStyle;
  /** Color of recessed lime-sand mortar in `'raw_brick'` mode (default `'#9e998e'`). */
  readonly mortarColor?: BuildingColorInput;
  /** Normalized `slab.height` threshold `[0, 1]` below which recessed mortar joints appear (default `0.36`). */
  readonly mortarThreshold?: number;
  /** Mortar joint blending strength in `[0, 1]` (default `0.78` for `raw_brick`, `0.35` for `painted_brick`). */
  readonly mortarStrength?: number;
  /** Per-brick / per-block tonal & kiln warmth variation strength in `[0, 1]` (default `0.48`). */
  readonly unitVariation?: number;
  /** Approximate horizontal/vertical course repeat `[widthM, heightM]` for unit hashing. */
  readonly unitSizeMeters?: readonly [number, number];
  /**
   * In `'painted_brick'` mode: strength `[0, 1]` of subtle weathered paint chipping revealing
   * warm terracotta/clay brick undertones near splash zones and proud brick ridges (default `0.22`).
   */
  readonly paintWearStrength?: number;
  /** Exposed brick undercoat color in `'painted_brick'` mode (default `'#8d4c3b'`). */
  readonly undercoatColor?: BuildingColorInput;

  /**
   * Height-Lerped ground-splash dirt & urban crevice grime rising organically from `baseY`
   * and settling into recessed pores & mortar joints first (in `[0, 1]`, default `0.50`).
   */
  readonly dirtStrength?: number;
  /** World Y ground elevation where splash dirt begins (default `0.0`). */
  readonly baseY?: number;
  /** Vertical reach in meters over which ground-splash dirt fades out (default `2.6`). */
  readonly dirtHeightMeters?: number;
  /** Color of ground-splash & urban crevice dirt (default `'#2f2b25'`). */
  readonly dirtColor?: BuildingColorInput;

  /** Vertical rain-runoff & urban patina streaks along exterior walls in `[0, 1]` (default `0.30`). */
  readonly rainStreakStrength?: number;

  /**
   * Procedural world-space brittle hairline masonry/stucco cracks in `[0, 1]` (default `0.0`).
   * Renders dark fissures, carves into `slab.height`, and perturbs Pass-2 normals along the wall!
   */
  readonly crackStrength?: number;
  /** World-space frequency multiplier for hairline cracks (default `1.0`). */
  readonly crackScale?: number;
  /** Pass-2 normal perturbation strength for cracks (default `0.90`). */
  readonly crackNormalStrength?: number;

  /** Organic roof weathering patina & crevice soot/moss on upward/sloped faces in `[0, 1]` (default `0.0`). */
  readonly roofPatinaStrength?: number;
}

export interface BuildingWeatheringParams {
  readonly uEnabled: any;
  readonly uNormalLodMax?: any;
  readonly options: BuildingWeatheringOptions;
}

export interface BuildingWeatheringEvaluation {
  readonly slab: SubstrateSlab;
  /** Combined weathering/grime/crack mask in `[0, 1]`. */
  readonly weatheringMask: any;
}

interface ResolvedBuildingWeathering {
  readonly masonryStyle: BuildingMasonryStyle;
  readonly mortarRgb: readonly [number, number, number];
  readonly mortarThreshold: number;
  readonly mortarStrength: number;
  readonly unitVariation: number;
  readonly unitW: number;
  readonly unitH: number;
  readonly paintWearStrength: number;
  readonly undercoatRgb: readonly [number, number, number];
  readonly dirtStrength: number;
  readonly baseY: number;
  readonly dirtHeightMeters: number;
  readonly dirtRgb: readonly [number, number, number];
  readonly rainStreakStrength: number;
  readonly crackStrength: number;
  readonly crackScale: number;
  readonly crackNormalStrength: number;
  readonly roofPatinaStrength: number;
}

const tmpColor = new THREE.Color();

function toLinearRgb(input: BuildingColorInput | undefined, fallbackHex: string): readonly [number, number, number] {
  if (Array.isArray(input) && input.length >= 3) {
    return [
      clampNum(Number(input[0]), 0, 1),
      clampNum(Number(input[1]), 0, 1),
      clampNum(Number(input[2]), 0, 1),
    ];
  }
  if (input instanceof THREE.Color) {
    return [input.r, input.g, input.b];
  }
  tmpColor.set(typeof input === 'string' ? input : fallbackHex);
  return [tmpColor.r, tmpColor.g, tmpColor.b];
}

function resolveBuildingWeathering(opts: BuildingWeatheringOptions): ResolvedBuildingWeathering {
  const style: BuildingMasonryStyle = opts.masonryStyle ?? 'none';
  const defaultUnit: readonly [number, number] =
    style === 'stone_ashlar' ? [0.68, 0.34] : [0.24, 0.085];
  const defaultMortarStr = style === 'raw_brick' ? 0.78 : style === 'painted_brick' ? 0.35 : 0.32;
  return {
    masonryStyle: style,
    mortarRgb: toLinearRgb(opts.mortarColor, '#a49f94'),
    mortarThreshold: clampNum(opts.mortarThreshold ?? 0.36, 0.08, 0.75),
    mortarStrength: clampNum(opts.mortarStrength ?? defaultMortarStr, 0, 1),
    unitVariation: clampNum(opts.unitVariation ?? (style === 'none' ? 0 : 0.48), 0, 1),
    unitW: Math.max(0.05, opts.unitSizeMeters?.[0] ?? defaultUnit[0]),
    unitH: Math.max(0.03, opts.unitSizeMeters?.[1] ?? defaultUnit[1]),
    paintWearStrength: clampNum(opts.paintWearStrength ?? (style === 'painted_brick' ? 0.22 : 0), 0, 1),
    undercoatRgb: toLinearRgb(opts.undercoatColor, '#8d4c3b'),
    dirtStrength: clampNum(opts.dirtStrength ?? 0.5, 0, 1),
    baseY: Number.isFinite(opts.baseY) ? (opts.baseY as number) : 0.0,
    dirtHeightMeters: Math.max(0.25, opts.dirtHeightMeters ?? 2.6),
    dirtRgb: toLinearRgb(opts.dirtColor, '#2e2a24'),
    rainStreakStrength: clampNum(opts.rainStreakStrength ?? 0.3, 0, 1),
    crackStrength: clampNum(opts.crackStrength ?? 0.0, 0, 1),
    crackScale: Math.max(0.15, opts.crackScale ?? 1.0),
    crackNormalStrength: clampNum(opts.crackNormalStrength ?? 0.9, 0, 2.5),
    roofPatinaStrength: clampNum(opts.roofPatinaStrength ?? 0.0, 0, 1),
  };
}

/**
 * Computes stretch-free wall-plane `(uM, vM)` meter coordinates & horizontal wall tangent `T`
 * for any arbitrarily rotated vertical/steep building wall directly from `positionWorld` & `normalWorldGeometry`.
 */
function buildWallCoords(wp: any, wNorm: any): { wallUv: any; wallTangent: any; isWall: any } {
  const hLen = max(length(wNorm.xz), float(0.0001));
  const tx = wNorm.z.negate().div(hLen);
  const tz = wNorm.x.div(hLen);
  const wallTangent = vec3(tx, float(0.0), tz);
  const wallU = wp.x.mul(tx).add(wp.z.mul(tz));
  const wallV = wp.y;
  const isWall = float(1.0).sub(smoothstep(float(0.32), float(0.70), abs(wNorm.y)));
  return { wallUv: vec2(wallU, wallV), wallTangent, isWall };
}

function sampleWallCrack(wallUv: any, crackScale: number, crackStrength: number): any {
  const p = wallUv.mul(float(crackScale * 0.78)).add(vec2(17.3, 4.9));
  const raw = substrateCrackMask(p);
  // Sparse macro clustering so hairline cracks occur organically in aged masonry patches
  const macroCluster = smoothstep(
    float(0.44),
    float(0.76),
    substrateValueNoise(wallUv.mul(float(crackScale * 0.16)).add(vec2(8.4, 21.7))),
  );
  return clamp(raw.mul(macroCluster).mul(float(crackStrength)), 0.0, 1.0);
}

/**
 * Evaluates architectural masonry blending (`raw_brick`, `painted_brick`, `stone_ashlar`),
 * Height-Lerped ground splash dirt, vertical rain-runoff streaks, brittle hairline cracks,
 * and roof patina directly on top of a `SubstrateSlab`.
 */
export function evaluateBuildingWeathering(
  baseSlab: SubstrateSlab,
  params: BuildingWeatheringParams,
  options?: { skipNormal?: boolean },
): BuildingWeatheringEvaluation {
  const cfg = resolveBuildingWeathering(params.options);
  const wp = positionWorld;
  const wNorm = normalize(normalWorldGeometry);
  const eff = params.uEnabled;

  const { wallUv, isWall } = buildWallCoords(wp, wNorm);
  const isRoof = smoothstep(float(0.28), float(0.68), wNorm.y);

  let albedo: any = vec3(baseSlab.albedo);
  let roughness: any = float(baseSlab.roughness);
  let metalness: any = float(baseSlab.metalness);
  let height: any = clamp(float(baseSlab.height), 0.0, 1.0);
  let weatherMask: any = float(0.0);

  // 1. Masonry & brick-course blending driven by real surface bump height (`slab.height`)
  if (cfg.masonryStyle !== 'none') {
    // Use an integer scale (4.0) + 0.5 offset so cardinal walls (±1, 0) / (0, ±1) land at
    // +4.5 / -3.5 (mid-bin, 0.5 away from floor() integer boundaries) instead of sitting on
    // exact integer boundaries where `normalWorldGeometry` float32 camera-matrix rounding flips `faceId`!
    const faceId = floor(wNorm.xz.mul(4.0).add(vec2(0.5, 0.5)));
    const rowId = floor(wallUv.y.div(float(cfg.unitH)));
    const rowStagger = fract(rowId.mul(0.5)).mul(2.0).mul(0.5);
    const colId = floor(wallUv.x.div(float(cfg.unitW)).add(rowStagger));
    const unitSeed = vec2(colId, rowId).add(faceId.mul(19.3));
    const uRndA = substrateHash21(unitSeed);
    const uRndB = substrateHash21(unitSeed.add(vec2(37.1, 11.7)));

    const mortarLo = Math.max(0.02, cfg.mortarThreshold - 0.12);
    const mortarHi = Math.min(0.95, cfg.mortarThreshold + 0.09);
    const mortarMask = float(1.0)
      .sub(smoothstep(float(mortarLo), float(mortarHi), height))
      .mul(float(cfg.mortarStrength))
      .mul(isWall)
      .mul(eff);
    const faceMask = float(1.0).sub(mortarMask).mul(isWall).mul(eff);

    if (cfg.masonryStyle === 'raw_brick') {
      // Subtle kiln value + warm/cool hue variation per individual brick
      const valShift = uRndA.sub(0.5).mul(float(0.18 * cfg.unitVariation));
      const warmShift = uRndB.sub(0.5).mul(float(0.08 * cfg.unitVariation));
      const brickTinted = clamp(
        albedo.mul(float(1.0).add(valShift)).add(vec3(warmShift, warmShift.mul(0.2), warmShift.negate().mul(0.65))),
        vec3(0.0),
        vec3(1.0),
      );
      albedo = mix(albedo, brickTinted, faceMask);

      // Isolate recessed mortar grooves to pale chalky lime-sand mortar
      const mortarCol = vec3(cfg.mortarRgb[0], cfg.mortarRgb[1], cfg.mortarRgb[2]);
      const mortarDustVar = substrateValueNoise(wallUv.mul(2.4).add(vec2(3.1, 9.7))).sub(0.5).mul(0.08);
      albedo = mix(albedo, clamp(mortarCol.add(vec3(mortarDustVar)), vec3(0.0), vec3(1.0)), mortarMask);
      roughness = mix(roughness, float(0.95), mortarMask);
      metalness = mix(metalness, float(0.0), mortarMask);
    } else if (cfg.masonryStyle === 'painted_brick') {
      // Italianate / historic painted brick: unified painted pigment across brick + mortar,
      // subtle per-brick light absorption, satin painted brick faces vs matte shadowed joints!
      const valShift = uRndA.sub(0.5).mul(float(0.11 * cfg.unitVariation));
      const paintedBrick = clamp(albedo.mul(float(1.0).add(valShift)), vec3(0.0), vec3(1.0));
      albedo = mix(albedo, paintedBrick, faceMask);
      // Recessed mortar stays painted in the same hue family, slightly shaded & matte
      albedo = mix(albedo, albedo.mul(0.76), mortarMask);
      roughness = mix(roughness, clamp(roughness.mul(0.88), float(0.32), float(0.86)), faceMask.mul(0.65));
      roughness = mix(roughness, float(0.93), mortarMask);

      if (cfg.paintWearStrength > 0.005) {
        const hAbove = max(wp.y.sub(float(cfg.baseY)), float(0.0));
        const lowerBias = float(1.0).sub(smoothstep(float(0.0), float(cfg.dirtHeightMeters * 1.15), hAbove));
        const wearFbm = substrateFbm3(wallUv.mul(0.85).add(vec2(14.2, 6.7)));
        const ridgeBias = smoothstep(float(0.54), float(0.86), height);
        const chipSignal = wearFbm.mul(0.62).add(lowerBias.mul(0.38)).add(ridgeBias.mul(0.22));
        const paintWear = smoothstep(float(0.64), float(0.92), chipSignal)
          .mul(float(cfg.paintWearStrength))
          .mul(isWall)
          .mul(eff);
        const underCol = vec3(cfg.undercoatRgb[0], cfg.undercoatRgb[1], cfg.undercoatRgb[2]);
        albedo = mix(albedo, underCol, paintWear);
        roughness = mix(roughness, float(0.91), paintWear);
        weatherMask = max(weatherMask, paintWear);
      }
    } else if (cfg.masonryStyle === 'stone_ashlar') {
      const valShift = uRndA.sub(0.5).mul(float(0.13 * cfg.unitVariation));
      const warmShift = uRndB.sub(0.5).mul(float(0.045 * cfg.unitVariation));
      const blockTinted = clamp(
        albedo.mul(float(1.0).add(valShift)).add(vec3(warmShift, warmShift.mul(0.4), warmShift.negate().mul(0.5))),
        vec3(0.0),
        vec3(1.0),
      );
      albedo = mix(albedo, blockTinted, faceMask);
      albedo = mix(albedo, albedo.mul(0.72), mortarMask);
      roughness = mix(roughness, clamp(roughness.add(uRndB.sub(0.5).mul(0.08)), float(0.35), float(0.96)), faceMask);
      roughness = mix(roughness, float(0.94), mortarMask);
    }
  }

  // 2. Height-Lerped Ground-Splash Dirt & Urban Crevice Grime (settles into pores/mortar first!)
  if (cfg.dirtStrength > 0.005) {
    const hAbove = max(wp.y.sub(float(cfg.baseY)), float(0.0));
    const splashNoise = substrateFbm3(vec2(wallUv.x.mul(0.34), hAbove.mul(0.52)).add(vec2(5.1, 13.7)));
    const effectiveH = hAbove.add(splashNoise.sub(0.5).mul(float(cfg.dirtHeightMeters * 0.72)));
    const baseFade = float(1.0).sub(smoothstep(float(0.0), float(cfg.dirtHeightMeters), effectiveH));
    const poreBias = float(1.0).sub(smoothstep(float(0.12), float(0.84), height));
    const upperMacro = smoothstep(float(0.42), float(0.82), substrateFbm3(wallUv.mul(0.24).add(vec2(23.4, 7.1))));
    const splashMask = clamp(
      baseFade
        .mul(float(0.42).add(poreBias.mul(0.78)))
        .add(poreBias.mul(upperMacro).mul(0.24))
        .mul(float(cfg.dirtStrength))
        .mul(isWall)
        .mul(eff),
      0.0,
      0.80,
    );
    const dirtCol = vec3(cfg.dirtRgb[0], cfg.dirtRgb[1], cfg.dirtRgb[2]);
    albedo = mix(albedo, dirtCol, splashMask);
    roughness = mix(roughness, float(0.94), splashMask);
    metalness = mix(metalness, float(0.0), splashMask);
    weatherMask = max(weatherMask, splashMask);
  }

  // 3. Vertical Rain-Runoff & Urban Patina Streaks
  if (cfg.rainStreakStrength > 0.005) {
    const streakBroad = substrateFbm3(vec2(wallUv.x.mul(1.15), wallUv.y.mul(0.14)).add(vec2(9.2, 3.8)));
    const streakFine = substrateValueNoise(vec2(wallUv.x.mul(3.4), wallUv.y.mul(0.28)).add(vec2(27.1, 15.6)));
    const streakPatch = smoothstep(float(0.42), float(0.78), substrateValueNoise(wallUv.mul(0.18).add(vec2(4.7, 19.3))));
    const streakMask = smoothstep(float(0.48), float(0.84), streakBroad.mul(0.65).add(streakFine.mul(0.35)))
      .mul(streakPatch)
      .mul(float(cfg.rainStreakStrength))
      .mul(isWall)
      .mul(eff);
    albedo = albedo.mul(mix(float(1.0), float(0.74), streakMask));
    roughness = clamp(roughness.add(streakMask.mul(0.07)), float(0.08), float(0.98));
    weatherMask = max(weatherMask, streakMask.mul(0.75));
  }

  // 4. World-Space Brittle Hairline Masonry / Stucco Cracks
  if (cfg.crackStrength > 0.005) {
    const crackMask = sampleWallCrack(wallUv, cfg.crackScale, cfg.crackStrength).mul(isWall).mul(eff);
    const crackCol = vec3(0.06, 0.056, 0.052);
    albedo = mix(albedo, crackCol, crackMask.mul(0.82));
    roughness = mix(roughness, float(0.96), crackMask);
    metalness = mix(metalness, float(0.0), crackMask);
    // Carve fissure into micro-height so wetness & snow react realistically to the crack
    height = clamp(height.sub(crackMask.mul(0.48)), 0.0, 1.0);
    weatherMask = max(weatherMask, crackMask);
  }

  // 5. Roof Weathering Patina & Shingle/Slate Crevice Soot/Moss
  if (cfg.roofPatinaStrength > 0.005) {
    const roofMacro = substrateFbm3(wp.xz.mul(0.24).add(vec2(11.3, 17.9)));
    const roofFine = substrateValueNoise(wp.xz.mul(1.15).add(vec2(5.7, 29.4)));
    const lapCrevice = float(1.0).sub(smoothstep(float(0.18), float(0.78), height));
    const patinaMask = clamp(
      smoothstep(float(0.36), float(0.82), roofMacro.mul(0.7).add(roofFine.mul(0.3)))
        .mul(float(0.45).add(lapCrevice.mul(0.65)))
        .mul(float(cfg.roofPatinaStrength))
        .mul(isRoof)
        .mul(eff),
      0.0,
      0.65,
    );
    const patinaCol = mix(vec3(0.12, 0.125, 0.115), vec3(0.14, 0.17, 0.11), smoothstep(float(0.55), float(0.88), roofMacro));
    albedo = mix(albedo, patinaCol, patinaMask.mul(0.55));
    roughness = mix(roughness, float(0.93), patinaMask.mul(0.6));
    weatherMask = max(weatherMask, patinaMask);
  }

  const outNormalView = options?.skipNormal
    ? baseSlab.normalView
    : evaluateBuildingWeatheringNormalView(baseSlab.normalView, params);

  return {
    slab: {
      albedo,
      roughness,
      metalness,
      normalView: outNormalView,
      height,
      emissive: baseSlab.emissive,
      displacementY: baseSlab.displacementY,
    },
    weatheringMask: clamp(weatherMask, 0.0, 1.0),
  };
}

/**
 * Pass-2 normal perturbation for building hairline cracks along the wall's tangent frame,
 * distance-LOD faded by `uNormalLodMax` (zero extra cost when `crackStrength === 0`).
 */
export function evaluateBuildingWeatheringNormalView(
  baseNormalView: any,
  params: BuildingWeatheringParams,
): any {
  const cfg = resolveBuildingWeathering(params.options);
  if (cfg.crackStrength <= 0.005 || cfg.crackNormalStrength <= 0.005) {
    return baseNormalView;
  }

  const wp = positionWorld;
  const wNorm = normalize(normalWorldGeometry);
  const { wallUv, wallTangent, isWall } = buildWallCoords(wp, wNorm);

  const camDist = length(cameraPosition.sub(wp));
  const lodMax = params.uNormalLodMax ?? float(65.0);
  const lodFade = select(
    lodMax.greaterThan(float(0.5)),
    float(1.0).sub(smoothstep(lodMax.mul(0.55), lodMax, camDist)),
    float(1.0),
  );

  const eps = float(0.025);
  const c0 = sampleWallCrack(wallUv, cfg.crackScale, cfg.crackStrength);
  const cU = sampleWallCrack(wallUv.add(vec2(eps, float(0.0))), cfg.crackScale, cfg.crackStrength);
  const cV = sampleWallCrack(wallUv.add(vec2(float(0.0), eps)), cfg.crackScale, cfg.crackStrength);

  const dU = cU.sub(c0).mul(float(cfg.crackNormalStrength * 3.8));
  const dV = cV.sub(c0).mul(float(cfg.crackNormalStrength * 3.8));

  const worldCrackN = normalize(
    wNorm.add(wallTangent.mul(dU)).add(vec3(float(0.0), dV, float(0.0))),
  );
  const crackViewN = normalize(cameraViewMatrix.mul(vec4(worldCrackN, 0.0)).xyz);
  const blendW = clamp(
    max(c0, max(cU, cV)).mul(isWall).mul(lodFade).mul(params.uEnabled),
    0.0,
    0.85,
  );
  return blendViewNormals(baseNormalView, crackViewN, blendW);
}

function clampNum(v: number, lo: number, hi: number): number {
  if (!Number.isFinite(v)) return lo;
  return v < lo ? lo : v > hi ? hi : v;
}
