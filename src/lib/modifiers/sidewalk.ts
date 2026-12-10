import {
  abs,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  dFdx,
  dFdy,
  dot,
  float,
  floor,
  fract,
  fwidth,
  length,
  max,
  min,
  mix,
  normalWorldGeometry,
  normalize,
  positionWorld,
  select,
  smoothstep,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  substrateFbm3,
  substrateHash21,
  substrateValueNoise,
} from '../core/noise';
import { blendViewNormals, type SubstrateSlab } from '../core/operators';

export interface SidewalkJointOptions {
  /** Longitudinal spacing between transverse control joints in meters (default 1.55). */
  readonly slabLengthMeters?: number;
  /** Width of the street-side curb beam in meters before the longitudinal expansion strip (default 0.22; set 0 to disable). */
  readonly curbWidthMeters?: number;
  /** Total sidewalk walkway width in meters along UV.x from curb nose (u=0) to outer grass edge (default 3.4). */
  readonly sidewalkWidthMeters?: number;
  /** Width of transverse control-joint grooves in meters (default 0.018). */
  readonly jointWidthMeters?: number;
  /** Width of the longitudinal curb-to-slab expansion joint strip in meters (default 0.026). */
  readonly curbSeamWidthMeters?: number;
  /** Physical carved depth of control joints in meters for 3D POM, bevel normals & self-shadowing (default 0.020). */
  readonly grooveDepthMeters?: number;
  /**
   * Meters-per-UV-unit scale if the mesh's UV coordinates are normalized or tiled rather than
   * 1 UV unit = 1 meter (default 1.0). Accepts a uniform scalar or `[uScale, vScale]`.
   */
  readonly uvMetersScale?: number | readonly [number, number];
  /**
   * Optional custom TSL `vec2` node supplying `(lateralMetersFromCurb, arcLengthMeters)`.
   * Defaults to `uv()` scaled by `uvMetersScale`.
   */
  readonly uvNode?: any;
  /** Subtle per-slab poured concrete tonal & roughness variation in [0, 1] (default 0.55). */
  readonly slabVariation?: number;
  /** Directional lateral concrete broom-finish micro-grooves in [0, 1] (default 0.45). */
  readonly broomFinishStrength?: number;
  /** Outer grass-lip grit & lower curb-face road-splash weathering in [0, 1] (default 0.65). */
  readonly edgeWear?: number;
  /** Beveled joint-lip & inner-wall normal strength multiplier (default 1.0). */
  readonly bevelNormalStrength?: number;
}

export interface SidewalkJointParams {
  readonly uEnabled: any;
  readonly uRoadWear: any;
  readonly uSunDir?: any;
  readonly uSunIntensity?: any;
  readonly uNormalLodMax?: any;
  readonly options: SidewalkJointOptions;
}

export interface SidewalkJointEvaluation {
  readonly slab: SubstrateSlab;
  /** Diagnostic mask [0, 1] highlighting control joints, curb expansion strip & edge wear. */
  readonly jointMask: any;
}

interface GrooveSample {
  /** Normalized surface height in [0, 1]: 1 = flat concrete slab, 0 = bottom of carved groove. */
  readonly height: any;
  /** Transverse joint groove core mask in [0, 1]. */
  readonly transGroove: any;
  /** Longitudinal curb expansion seam dark-lip mask in [0, 1]. */
  readonly curbGroove: any;
  /** Recessed weathered expansion filler strip mask in [0, 1]. */
  readonly curbFiller: any;
  /** Troweled concrete picture-frame edging border mask in [0, 1]. */
  readonly troweledBorder: any;
  /** Curb beam mask (1 on curb beam, 0 on main walkway). */
  readonly isCurb: any;
  /** Transverse slab index `floor(v / slabLen)`. */
  readonly slabId: any;
}

interface ResolvedJointConfig {
  readonly slabLen: number;
  readonly curbW: number;
  readonly swW: number;
  readonly jointW: number;
  readonly seamW: number;
  readonly depthM: number;
  readonly broomAmt: number;
  readonly edgeAmt: number;
}

function resolveConfig(opts: SidewalkJointOptions): ResolvedJointConfig {
  const curbW = Math.max(0, opts.curbWidthMeters ?? 0.22);
  return {
    slabLen: Math.max(0.4, opts.slabLengthMeters ?? 1.55),
    curbW,
    swW: Math.max(curbW + 0.3, opts.sidewalkWidthMeters ?? 3.4),
    jointW: Math.max(0.004, opts.jointWidthMeters ?? 0.018),
    seamW: Math.max(0.006, opts.curbSeamWidthMeters ?? 0.026),
    depthM: Math.max(0.002, opts.grooveDepthMeters ?? 0.02),
    broomAmt: Math.max(0, Math.min(1, opts.broomFinishStrength ?? 0.45)),
    edgeAmt: Math.max(0, Math.min(1, opts.edgeWear ?? 0.65)),
  };
}

function resolveUvMeters(opts: SidewalkJointOptions): any {
  const baseUv = opts.uvNode ?? uv();
  const s = opts.uvMetersScale;
  if (s === undefined) return baseUv;
  if (typeof s === 'number') {
    return s === 1.0 ? baseUv : baseUv.mul(float(s));
  }
  return baseUv.mul(vec2(s[0], s[1]));
}

/**
 * Reconstructs exact orthonormal world-space surface tangents `(dirU, dirV)` for the curved
 * sidewalk `(uM, vM)` meter parameterization using screen-space derivatives (zero tangent
 * attribute required, works cleanly across curves and rolled/battered curbs!).
 */
function buildCurveCotangentFrame(uvM: any): { dirU: any; dirV: any; normalW: any } {
  const normalW: any = normalize(normalWorldGeometry);
  const dp1: any = dFdx(positionWorld);
  const dp2: any = dFdy(positionWorld);
  const uvVec: any = vec2(uvM);
  const duv1: any = dFdx(uvVec);
  const duv2: any = dFdy(uvVec);
  const det: any = duv1.x.mul(duv2.y).sub(duv1.y.mul(duv2.x));
  const safeDet: any = select(abs(det).greaterThan(float(1e-8)), det, float(1.0));
  const invDet: any = float(1.0).div(safeDet);

  const rawU: any = dp1.mul(duv2.y).sub(dp2.mul(duv1.y)).mul(invDet);
  const rawV: any = dp2.mul(duv1.x).sub(dp1.mul(duv2.x)).mul(invDet);
  // Project strictly into the mesh tangent plane so curved rolled curbs stay orthogonal to N
  const projU: any = rawU.sub(normalW.mul(dot(rawU, normalW)));
  const projV: any = rawV.sub(normalW.mul(dot(rawV, normalW)));
  const dirU: any = projU.div(max(length(projU), float(1e-5)));
  const dirV: any = projV.div(max(length(projV), float(1e-5)));
  return { dirU, dirV, normalW };
}

/**
 * Pure analytical carved concrete groove heightfield `H(u, v) in [0, 1]` (zero texture reads!):
 *   - 0.00 = bottom floor of V-carved control joint
 *   - 0.34 = recessed weathered expansion filler strip inside longitudinal curb seam
 *   - 0.82 = top of steep carved groove wall (micro-chipped concrete edge)
 *   - 1.00 = flat troweled concrete slab top
 */
function sampleGrooveProfile(
  uvPos: any,
  cfg: ResolvedJointConfig,
  aaU: any,
  aaV: any,
): GrooveSample {
  const uM = uvPos.x;
  const vM = uvPos.y;

  // Hand-tooled wobble + fine concrete micro-chipping along the carved groove lips
  const wobbleV = substrateValueNoise(vec2(uM.mul(5.2), vM.mul(1.8)).add(vec2(4.3, 9.1)))
    .sub(0.5)
    .mul(0.0034);
  const wobbleU = substrateValueNoise(vec2(uM.mul(2.1), vM.mul(3.4)).add(vec2(13.7, 2.6)))
    .sub(0.5)
    .mul(0.003);
  const chip = substrateValueNoise(vec2(uM.mul(56.0), vM.mul(56.0)).add(vec2(11.3, 19.7)))
    .sub(0.5)
    .mul(0.0032);

  // 1. Transverse control joint every `slabLen` meters
  const vWarped = vM.add(wobbleV);
  const slabCoord = vWarped.div(float(cfg.slabLen));
  const slabId = floor(slabCoord);
  const slabFrac = fract(slabCoord);
  const distV = max(
    min(slabFrac, float(1.0).sub(slabFrac)).mul(float(cfg.slabLen)).add(chip),
    float(0.0),
  );

  const halfJW = float(cfg.jointW * 0.5);
  // Box-filter antialiasing attenuation when pixel footprint exceeds groove width (zero distant dotted aliasing!)
  const aaAttenV = clamp(halfJW.div(max(aaV, halfJW)), float(0.0), float(1.0));
  const transGroove = float(1.0)
    .sub(smoothstep(max(halfJW.sub(aaV), float(0.0)), halfJW.add(aaV), distV))
    .mul(aaAttenV);
  // Steep V-groove walls (0 -> 0.80) + smooth rounded troweled concrete shoulder (0.80 -> 1.00)
  const transWall = smoothstep(float(cfg.jointW * 0.14), max(halfJW, aaV), distV);
  const transShoulder = smoothstep(
    float(cfg.jointW * 0.42),
    max(float(cfg.jointW * 0.5 + 0.022), aaV.mul(1.5)),
    distV,
  );
  const hTrans = mix(float(1.0), transWall.mul(0.8).add(transShoulder.mul(0.2)), aaAttenV);
  const transBorder = float(1.0).sub(smoothstep(float(0.03), float(0.072), distV));

  // 2. Longitudinal curb-to-slab expansion joint strip at uM = curbW
  let isCurb: any = float(0.0);
  let curbGroove: any = float(0.0);
  let curbFiller: any = float(0.0);
  let hCurb: any = float(1.0);
  let curbBorder: any = float(0.0);

  if (cfg.curbW > 0.001) {
    const uWarped = uM.add(wobbleU);
    isCurb = float(1.0).sub(smoothstep(float(cfg.curbW - 0.012), float(cfg.curbW + 0.012), uWarped));
    const distU = max(abs(uWarped.sub(float(cfg.curbW))).add(chip), float(0.0));
    const halfSW = float(cfg.seamW * 0.5);
    const fillerHalf = float(cfg.seamW * 0.28);
    const aaAttenU = clamp(halfSW.div(max(aaU, halfSW)), float(0.0), float(1.0));

    const seamSpan = float(1.0)
      .sub(smoothstep(max(halfSW.sub(aaU), float(0.0)), halfSW.add(aaU), distU))
      .mul(aaAttenU);
    curbFiller = float(1.0)
      .sub(smoothstep(max(fillerHalf.sub(aaU), float(0.0)), fillerHalf.add(aaU), distU))
      .mul(aaAttenU);
    // Crisp dark vertical-wall crevice between concrete slab & recessed expansion filler
    curbGroove = clamp(seamSpan.sub(curbFiller.mul(0.72)), 0.0, 1.0);

    // Concrete wall drops sharply down to 0.06 beside the filler, filler strip sits recessed at ~0.36
    const curbWall = smoothstep(float(cfg.seamW * 0.28), max(halfSW, aaU), distU);
    const curbShoulder = smoothstep(
      float(cfg.seamW * 0.44),
      max(float(cfg.seamW * 0.5 + 0.024), aaU.mul(1.5)),
      distU,
    );
    const concreteProfile = curbWall.mul(0.82).add(curbShoulder.mul(0.18));
    // Slight dark pinch right where filler meets concrete wall, raising to recessed filler top (0.38)
    const fillerProfile = float(0.08).add(curbFiller.mul(0.32));
    hCurb = mix(float(1.0), max(concreteProfile, fillerProfile.mul(seamSpan)), aaAttenU);
    curbBorder = float(1.0).sub(smoothstep(float(0.036), float(0.082), distU));
  }

  const curbNoseBorder = float(1.0).sub(smoothstep(float(0.0), float(0.055), abs(uM)));
  const troweledBorder = clamp(max(max(transBorder, curbBorder), curbNoseBorder), 0.0, 1.0);

  return {
    height: min(hTrans, hCurb),
    transGroove,
    curbGroove,
    curbFiller,
    troweledBorder,
    isCurb,
    slabId,
  };
}

/**
 * 6-step analytical Parallax Occlusion Mapping (POM) with linear hit refinement into the carved
 * concrete grooves! Uses pure ALU math (zero texture fetches) in 100% uniform control flow,
 * revealing true 3D recessed inner walls, sunken expansion filler, and perspective depth up close.
 */
function marchSidewalkGroovePOM(
  uvM: any,
  dirU: any,
  dirV: any,
  normalW: any,
  cfg: ResolvedJointConfig,
  aaU: any,
  aaV: any,
  uEnabled: any,
): { pomUv: any; sample: GrooveSample; pomDepthFactor: any } {
  const toCam = cameraPosition.sub(positionWorld);
  const camDist = length(toCam);
  const viewW = toCam.div(max(camDist, float(0.001)));

  // Smooth distance-LOD fade: full 3D POM depth within 6m, gently fades to 0 by 15m
  const pomFade = float(1.0)
    .sub(smoothstep(float(6.0), float(15.0), camDist))
    .mul(clamp(uEnabled, 0.0, 1.0));
  const vU = dot(viewW, dirU);
  const vV = dot(viewW, dirV);
  const vN = max(dot(viewW, normalW), float(0.28));
  // Clamp max grazing parallax stretch so shallow camera angles stay rock-solid
  const maxOffset = float(cfg.depthM).mul(pomFade);
  const parallaxUV = clamp(
    vec2(vU, vV).div(vN).mul(maxOffset),
    vec2(-cfg.depthM * 2.2),
    vec2(cfg.depthM * 2.2),
  );

  // Unrolled 6-layer analytical raymarch from slab top (z=1) to groove floor (z=0)
  const steps = 6;
  const dt = 1.0 / steps;
  let prevZ: any = float(1.0);
  let prevH: any = sampleGrooveProfile(uvM, cfg, aaU, aaV).height;
  let prevT: any = float(0.0);
  let hitT: any = float(0.0);
  let found: any = float(0.0);

  for (let k = 1; k <= steps; k++) {
    const t = float(k * dt);
    const layerZ = float(1.0 - k * dt);
    const testUv = uvM.sub(parallaxUV.mul(t));
    const h = sampleGrooveProfile(testUv, cfg, aaU, aaV).height;
    const isHit = h.greaterThanEqual(layerZ);
    const firstHit = isHit.and(found.lessThan(float(0.5)));

    // Linear interpolation between previous miss and current hit for silky-smooth recessed walls!
    const afterDiff = h.sub(layerZ);
    const beforeDiff = prevZ.sub(prevH);
    const weight = clamp(beforeDiff.div(max(beforeDiff.add(afterDiff), float(1e-4))), 0.0, 1.0);
    const refinedT = mix(prevT, t, weight);

    hitT = select(firstHit, refinedT, hitT);
    found = select(firstHit, float(1.0), found);
    prevZ = layerZ;
    prevH = h;
    prevT = t;
  }

  // If ray reached the bottom without hitting a wall, clamp at floor depth (t = 1)
  const finalT = select(found.greaterThan(float(0.5)), hitT, float(1.0)).mul(pomFade);
  const pomUv = uvM.sub(parallaxUV.mul(finalT));
  const sample = sampleGrooveProfile(pomUv, cfg, aaU, aaV);
  return { pomUv, sample, pomDepthFactor: pomFade };
}

/**
 * Evaluates true analytical 3D bevel & carved V-groove normals in world space (Pass 2 / NORMAL).
 * Uses the exact cotangent frame `(dirU, dirV)` + POM-shifted groove UV and central analytical
 * finite differences — razor-sharp inner walls & rounded concrete lips with ZERO `2×2` quad blockiness!
 */
export function evaluateSidewalkJointsNormalView(
  baseNormalView: any,
  params: SidewalkJointParams,
): any {
  const cfg = resolveConfig(params.options);
  const strength = Math.max(0, params.options.bevelNormalStrength ?? 1.0);
  const uvM = resolveUvMeters(params.options);
  const fwU = max(fwidth(uvM.x), float(0.0018));
  const fwV = max(fwidth(uvM.y), float(0.0018));
  const { dirU, dirV, normalW } = buildCurveCotangentFrame(uvM);

  const { pomUv, sample } = marchSidewalkGroovePOM(
    uvM,
    dirU,
    dirV,
    normalW,
    cfg,
    fwU.mul(0.8),
    fwV.mul(0.8),
    params.uEnabled,
  );

  const normalMax = params.uNormalLodMax ?? float(55.0);
  const camDist = length(cameraPosition.sub(positionWorld));
  const lodFade = float(1.0).sub(smoothstep(normalMax.mul(0.6), max(normalMax, float(1.0)), camDist));
  const faceMask = smoothstep(float(-0.1), float(0.25), normalW.y);

  // Analytical central finite differences of H(u, v) at the POM-displaced point inside the groove!
  const eps = max(float(0.0022), min(fwU, fwV).mul(0.5));
  const hUPlus = sampleGrooveProfile(pomUv.add(vec2(eps, 0.0)), cfg, fwU.mul(0.8), fwV.mul(0.8)).height;
  const hUMinus = sampleGrooveProfile(pomUv.sub(vec2(eps, 0.0)), cfg, fwU.mul(0.8), fwV.mul(0.8)).height;
  const hVPlus = sampleGrooveProfile(pomUv.add(vec2(0.0, eps)), cfg, fwU.mul(0.8), fwV.mul(0.8)).height;
  const hVMinus = sampleGrooveProfile(pomUv.sub(vec2(0.0, eps)), cfg, fwU.mul(0.8), fwV.mul(0.8)).height;

  // Physical slope dZ/du and dZ/dv (meters of carved groove depth per meter of surface)
  const scaleDepth = float(cfg.depthM * strength * 1.45);
  let slopeU: any = hUPlus.sub(hUMinus).div(eps.mul(2.0)).mul(scaleDepth);
  let slopeV: any = hVPlus.sub(hVMinus).div(eps.mul(2.0)).mul(scaleDepth);

  // Add subtle lateral concrete broom-finish micro-grooves along vM on walkway interiors
  const broomLod = float(1.0).sub(smoothstep(float(6.0), float(18.0), camDist));
  const broomZone = float(1.0)
    .sub(sample.troweledBorder.mul(0.85))
    .mul(float(1.0).sub(sample.isCurb.mul(0.65)))
    .mul(smoothstep(float(0.75), float(0.95), sample.height));
  const bP = substrateValueNoise(vec2(pomUv.x.mul(5.5), pomUv.y.add(0.003).mul(145.0)).add(vec2(2.1, 7.4)));
  const bM = substrateValueNoise(vec2(pomUv.x.mul(5.5), pomUv.y.sub(0.003).mul(145.0)).add(vec2(2.1, 7.4)));
  slopeV = slopeV.add(bP.sub(bM).mul(cfg.broomAmt * 0.28).mul(broomZone).mul(broomLod));

  // Clamp extreme slopes to stay physically smooth on steep V-groove walls (~68° max tilt)
  slopeU = clamp(slopeU, float(-2.6), float(2.6));
  slopeV = clamp(slopeV, float(-2.6), float(2.6));

  // Tilt base surface normal in world space along exact curve tangents `(dirU, dirV)`
  const jointWorldN: any = normalize(
    vec3(normalW).sub(dirU.mul(slopeU)).sub(dirV.mul(slopeV)),
  );
  const jointViewN = normalize(cameraViewMatrix.mul(vec4(jointWorldN, 0.0)).xyz);

  // Blend strongly inside grooves & beveled shoulders so carved walls dominate over flat concrete normal
  const grooveRegion = float(1.0).sub(smoothstep(float(0.82), float(0.995), sample.height));
  const blendAmt = clamp(
    max(grooveRegion.mul(0.94), broomZone.mul(broomLod).mul(0.32))
      .mul(params.uEnabled)
      .mul(lodFade)
      .mul(faceMask),
    0.0,
    0.96,
  );
  return blendViewNormals(baseNormalView, jointViewN, blendAmt);
}

/**
 * Opt-in UE5 Substrate-style Concrete Sidewalk Slabs, Curb Expansion Joint & 3D Carved Groove Modifier.
 *
 * Composes directly onto any concrete PBR material carrying curve-aligned `(u, v)` meter UVs:
 *   1. Analytical 6-step Parallax Occlusion Mapping (POM) giving true 3D recessed depth inside cracks
 *   2. Directional sun self-shadowing + deep crevice Ambient Occlusion inside carved joints
 *   3. Exact cotangent-frame beveled concrete lip & inner-wall normals (zero `2×2` bump blockiness)
 *   4. Longitudinal street-side curb beam + recessed weathered expansion filler strip
 *   5. Subtle per-slab poured concrete tonal & roughness variation + lateral broom finish
 *   6. Lowers `slab.height` inside joints so Substrate rain puddles & snow collect in seams first!
 */
export function evaluateSidewalkJoints(
  baseSlab: SubstrateSlab,
  params: SidewalkJointParams,
  options?: { skipNormal?: boolean },
): SidewalkJointEvaluation {
  const cfg = resolveConfig(params.options);
  const enabled = clamp(params.uEnabled, 0.0, 1.0);
  const wear = clamp(params.uRoadWear, 0.0, 1.0);
  const slabVarAmt = Math.max(0, Math.min(1, params.options.slabVariation ?? 0.55));

  const uvM = resolveUvMeters(params.options);
  const fwU = max(fwidth(uvM.x), float(0.0018));
  const fwV = max(fwidth(uvM.y), float(0.0018));
  const { dirU, dirV, normalW } = buildCurveCotangentFrame(uvM);

  const { pomUv, sample } = marchSidewalkGroovePOM(
    uvM,
    dirU,
    dirV,
    normalW,
    cfg,
    fwU.mul(0.8),
    fwV.mul(0.8),
    params.uEnabled,
  );

  // Only affect top walkway & battered street-side curb faces (skip buried underside faces)
  const faceMask = smoothstep(float(-0.1), float(0.25), normalW.y).mul(enabled);

  // 1. Directional sun micro-self-shadowing inside carved grooves!
  // Steps ~1.1 cm toward the sun along `(dirU, dirV)` to check if the sunlit concrete lip blocks light.
  let selfShadow: any = float(1.0);
  if (params.uSunDir) {
    const sunN = normalize(params.uSunDir);
    const sunIntensity = params.uSunIntensity ? clamp(params.uSunIntensity, 0.0, 1.0) : float(1.0);
    const sU = dot(sunN, dirU);
    const sV = dot(sunN, dirV);
    const sN = max(dot(sunN, normalW), float(0.22));
    const sunStep = clamp(
      vec2(sU, sV).div(sN).mul(float(cfg.depthM * 0.72)),
      vec2(-cfg.depthM * 1.6),
      vec2(cfg.depthM * 1.6),
    );
    const hSun1 = sampleGrooveProfile(pomUv.add(sunStep.mul(0.5)), cfg, fwU.mul(0.8), fwV.mul(0.8)).height;
    const hSun2 = sampleGrooveProfile(pomUv.add(sunStep), cfg, fwU.mul(0.8), fwV.mul(0.8)).height;
    const blocker = max(hSun1.sub(sample.height.add(0.14)), hSun2.sub(sample.height.add(0.26)));
    const occ = clamp(blocker.mul(2.1), 0.0, 0.72).mul(sunIntensity).mul(smoothstep(float(0.1), float(0.35), sunN.y));
    selfShadow = float(1.0).sub(occ);
  }

  // Deep crevice ambient occlusion (darkens bottom floor of the V-groove while sunlit upper lip stays bright!)
  const creviceAO = mix(float(0.34), float(1.0), smoothstep(float(0.0), float(0.88), sample.height));

  // 2. Subtle per-slab poured concrete value, warmth & roughness variation
  const hVal = substrateHash21(vec2(sample.slabId, sample.isCurb.mul(9.7).add(1.3)));
  const hTint = substrateHash21(vec2(sample.slabId.add(23.1), sample.isCurb.mul(4.3).add(7.9)));
  const hRough = substrateHash21(vec2(sample.slabId.add(47.3), sample.isCurb.mul(2.1).add(15.7)));

  const camDist = length(cameraPosition.sub(positionWorld));
  const broomLod = float(1.0).sub(smoothstep(float(8.0), float(24.0), camDist));
  const broomA = substrateValueNoise(vec2(pomUv.x.mul(5.5), pomUv.y.mul(135.0)).add(vec2(2.1, 7.4)));
  const broomB = substrateValueNoise(vec2(pomUv.x.mul(14.0), pomUv.y.mul(260.0)).add(vec2(17.8, 3.2)));
  const broomZone = float(1.0)
    .sub(sample.troweledBorder.mul(0.85))
    .mul(float(1.0).sub(sample.isCurb.mul(0.65)));
  const broomPattern = broomA.mul(0.62).add(broomB.mul(0.38)).sub(0.5).mul(cfg.broomAmt).mul(broomZone).mul(broomLod);

  const slabLuma = float(1.0).add(hVal.sub(0.5).mul(0.11 * slabVarAmt));
  const slabTint = mix(
    vec3(0.982, 0.99, 1.012),
    vec3(1.02, 1.006, 0.98),
    hTint,
  );
  const curbTint = mix(vec3(1.0), vec3(1.035, 1.032, 1.022), sample.isCurb.mul(0.65));
  const trowelLift = float(1.0)
    .add(sample.troweledBorder.mul(0.028))
    .add(broomPattern.mul(0.075));

  let albedo: any = baseSlab.albedo
    .mul(mix(vec3(1.0), slabTint.mul(slabLuma), float(slabVarAmt)))
    .mul(curbTint)
    .mul(trowelLift);

  // 3. Carved concrete groove interior grit + recessed pale weathered expansion filler
  const jointDirt = mix(
    vec3(0.16, 0.16, 0.15),
    vec3(0.28, 0.275, 0.26),
    substrateValueNoise(vec2(pomUv.x.mul(28.0), pomUv.y.mul(28.0))),
  );
  // Darkest grit settles on the groove floor (height < 0.35), while upper carved concrete walls keep stone tone!
  const floorGrit = float(1.0).sub(smoothstep(float(0.05), float(0.55), sample.height));
  const grooveAmt = clamp(max(sample.transGroove, sample.curbGroove).mul(floorGrit.mul(0.72).add(0.22)), 0.0, 0.85);
  albedo = mix(albedo, jointDirt, grooveAmt);

  // Pale weathered felt/caulk expansion strip recessed inside the longitudinal curb seam
  const fillerGrain = substrateValueNoise(vec2(pomUv.x.mul(48.0), pomUv.y.mul(26.0)));
  const fillerColor = vec3(0.56, 0.54, 0.49).mul(float(0.84).add(fillerGrain.mul(0.32)));
  albedo = mix(albedo, fillerColor, sample.curbFiller.mul(0.82));

  // Apply physical crevice AO & directional sun self-shadowing inside the carved 3D groove!
  albedo = albedo.mul(creviceAO).mul(selfShadow);

  // 4. Outer grass-edge soil staining & lower street-side curb gutter grime
  const distOuter = float(cfg.swW).sub(uvM.x);
  const edgeNoise = substrateFbm3(vec2(uvM.x.mul(2.4), uvM.y.mul(0.95)).add(vec2(6.4, 15.2)));
  const outerEdgeDirt = clamp(
    float(1.0)
      .sub(smoothstep(float(0.0), float(0.34), distOuter.sub(edgeNoise.sub(0.5).mul(0.18))))
      .mul(smoothstep(float(0.15), float(0.85), edgeNoise.add(0.18)))
      .mul(cfg.edgeAmt),
    0.0,
    0.85,
  );
  const isCurbFace = float(1.0).sub(smoothstep(float(-0.025), float(0.01), uvM.x));
  const gutterNoise = substrateFbm3(vec2(uvM.x.mul(4.5), uvM.y.mul(1.25)).add(vec2(21.1, 3.9)));
  const curbFaceGrime = clamp(
    isCurbFace
      .mul(smoothstep(float(-0.01), float(-0.18), uvM.x))
      .mul(float(0.55).add(gutterNoise.mul(0.45)))
      .mul(cfg.edgeAmt),
    0.0,
    0.85,
  );

  const gritFactor = float(0.45).add(wear.mul(0.55));
  albedo = mix(albedo, vec3(0.16, 0.15, 0.125), outerEdgeDirt.mul(0.52).mul(gritFactor));
  albedo = mix(albedo, vec3(0.10, 0.102, 0.108), curbFaceGrime.mul(0.62).mul(gritFactor));

  const finalAlbedo = mix(baseSlab.albedo, albedo, faceMask);

  // 5. Roughness: smoother troweled lips & curb beam, subtly varied per slab, matte inside grooves
  let rough: any = baseSlab.roughness
    .add(hRough.sub(0.5).mul(0.09 * slabVarAmt))
    .sub(sample.troweledBorder.mul(0.075))
    .sub(sample.isCurb.mul(0.045))
    .add(broomPattern.mul(0.06));
  rough = mix(rough, float(0.95), grooveAmt);
  rough = mix(rough, float(0.88), sample.curbFiller.mul(0.75));
  rough = mix(rough, float(0.96), clamp(outerEdgeDirt.add(curbFaceGrime), 0.0, 1.0).mul(0.65));
  const finalRoughness = mix(baseSlab.roughness, clamp(rough, 0.25, 0.98), faceMask);

  // 6. Lower micro-height inside joints so rain puddles, damp darkening & light snow collect in seams first!
  const jointRecess = clamp(float(1.0).sub(sample.height), 0.0, 1.0);
  const recessedHeight = mix(baseSlab.height, float(0.04), jointRecess.mul(0.95));
  const finalHeight = clamp(mix(baseSlab.height, recessedHeight, faceMask), 0.0, 1.0);

  const finalNormal = options?.skipNormal
    ? baseSlab.normalView
    : evaluateSidewalkJointsNormalView(baseSlab.normalView, params);

  const jointMask = clamp(
    max(jointRecess, outerEdgeDirt.mul(0.5)).mul(faceMask),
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
    jointMask,
  };
}
