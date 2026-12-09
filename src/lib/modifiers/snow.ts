import {
  Fn,
  If,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  dot,
  float,
  floor,
  fract,
  length,
  max,
  min,
  mix,
  normalWorldGeometry,
  normalize,
  positionWorld,
  pow,
  smoothstep,
  struct,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import {
  substrateFbm3,
  substrateHash21,
  substrateSnowDriftHeight,
  substrateValueNoise,
} from '../core/noise';
import {
  buildStochasticTiling,
  sampleStochastic,
  sampleStochasticNormalTS,
} from '../core/stochastic';
import { blendViewNormals, verticalLayer, type SubstrateSlab } from '../core/operators';
import type { WorldSnowEnvelope } from '../fields/WorldSnowEnvelope';
import type { WorldSurfaceField } from '../fields/WorldSurfaceField';

/** Persistent GPU texture bindings & uniforms for optional high-res (e.g. 4K) snow PBR maps. */
export interface SnowTextureBindings {
  readonly albedoTex: any;
  readonly normalTex: any;
  /** Packed RH (`R = height`, `G = roughness`) OR standalone roughness map. */
  readonly roughTex: any;
  readonly heightTex: any;
  /** When false (default in packed RH mode), skips binding `heightTex` completely to stay well under WebGPU's 16-texture limit! */
  readonly bindSeparateHeight?: boolean;
  readonly uHasAlbedo: any;
  readonly uHasNormal: any;
  readonly uHasRough: any;
  readonly uHasHeight: any;
  /** 1.0 when `roughTex` carries packed `R = height, G = roughness` (skips separate `heightTex` lookup!). */
  readonly uPackedRH: any;
  readonly uTileScale: any;
  readonly uNormalScale: any;
}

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
  /** Whether this material respects overhead shelter (`WorldSurfaceField.A`; false for roofs/awnings). */
  readonly respectShelter?: boolean;
  /** World-space surface field (R = plowed clearance, G = tire tracks, A = shelter). */
  readonly field: WorldSurfaceField;
  /** Optional multi-scale diffused world-space snow height envelope (smooths rigid curbs/steps/seams). */
  readonly envelope?: WorldSnowEnvelope;
  /** Whether this material participates in world-space diffused ground snow envelope smoothing. */
  readonly useSnowEnvelope?: boolean;
  /** Optional persistent high-resolution snow PBR texture bindings (albedo, normal, roughness, height). */
  readonly snowTextures?: SnowTextureBindings;
  /**
   * Strength [0..1] of underlying surface micro-height (`baseSlab.height`) in Height-Lerp snow breakthrough.
   * High (~0.85-0.95) for architectural roofs/pavers/grass; moderate (~0.55) for long roads so macro
   * world-space melt/drift breakup dominates over short-range asphalt tiling.
   */
  readonly snowHeightInfluence?: number;
  /** Optional distance (m) where 3-tap stochastic snow tiling collapses to 1-tap (default 55). */
  readonly uStochasticLodDist?: any;
  /** Optional distance (m) where 4K snow micro-normal sampling fades & skips (default 65). */
  readonly uSnowMicroNormalMax?: any;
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
  openSky: any;
  shelterDisp: any;
} {
  const fieldSample = params.field.sampleNode(worldPosXZ);
  const plowedRaw = params.respectPlowedLanes ? clamp(fieldSample.x, 0.0, 1.0) : float(0.0);
  const tireTrack = params.respectPlowedLanes ? clamp(fieldSample.y, 0.0, 1.0) : float(0.0);
  const shelterRaw = params.respectShelter !== false ? clamp(fieldSample.w, 0.0, 1.0) : float(0.0);

  const slopeMask = smoothstep(
    float(params.slopeThreshold),
    float(Math.min(0.99, params.slopeThreshold + 0.36)),
    worldNormY,
  );

  // Wind-sculpted 3D snow drift heightfield in [0, 1] + smooth domain-rotated organic breakup (zero grid squares!)
  const driftHeight = substrateSnowDriftHeight(worldPosXZ, params.uWindDir);
  const slopeBreakup = substrateFbm3(
    vec2(
      worldPosXZ.x.mul(0.8).sub(worldPosXZ.y.mul(0.6)),
      worldPosXZ.x.mul(0.6).add(worldPosXZ.y.mul(0.8)),
    )
      .mul(0.75)
      .add(vec2(7.1, 13.3)),
  );

  const shelterBand = smoothstep(float(0.01), float(0.22), shelterRaw).mul(
    float(1.0).sub(smoothstep(float(0.74), float(0.96), shelterRaw)),
  );
  const shelterEff = clamp(
    shelterRaw.add(driftHeight.sub(0.5).mul(0.20).mul(shelterBand)),
    0.0,
    1.0,
  );
  const openSky = float(1.0).sub(smoothstep(float(0.42), float(0.84), shelterEff).mul(0.98));
  const shelterClamp = float(1.0).sub(smoothstep(float(0.06), float(0.48), shelterEff));
  const shelterDisp = shelterClamp.mul(shelterClamp);

  const edgeBand = smoothstep(float(0.01), float(0.22), plowedRaw).mul(
    float(1.0).sub(smoothstep(float(0.74), float(0.96), plowedRaw)),
  );
  const plowedEff = clamp(
    plowedRaw.add(driftHeight.sub(0.5).mul(0.18).mul(edgeBand)),
    0.0,
    1.0,
  );

  const plowStrength = clamp(params.uPlowLevel, 0.0, 1.0);
  const bermRise = smoothstep(float(0.01), float(0.16), plowedEff);
  const bermFall = float(1.0).sub(smoothstep(float(0.16), float(0.42), plowedEff));
  const bermMask = bermRise.mul(bermFall).mul(smoothstep(float(0.04), float(0.42), plowStrength));
  const laneMask = smoothstep(float(0.42), float(0.72), plowedEff);
  const rutCut = tireTrack.mul(0.32).add(driftHeight.mul(0.28)).mul(smoothstep(0.05, 0.35, plowStrength));
  const clearProgress = clamp(plowStrength.mul(1.18).add(rutCut.mul(float(1.0).sub(plowStrength))), 0.0, 1.0);
  const plowRetention = float(1.0).sub(laneMask.mul(clearProgress));

  const snowDrive = params.uSnowAmount
    .mul(params.snowWeight)
    .mul(params.uEnabled)
    .mul(slopeMask)
    .mul(openSky);

  const driftBias = driftHeight
    .sub(0.5)
    .mul(0.24)
    .add(slopeBreakup.sub(0.5).mul(0.14))
    .mul(smoothstep(0.02, 0.25, params.uSnowAmount));
  const baseOnset = smoothstep(float(0.03), float(0.62), snowDrive.add(driftBias));
  const onset = baseOnset.mul(plowRetention);
  const snowCoverage = clamp(
    onset.add(bermMask.mul(params.uSnowAmount).mul(0.88).mul(slopeMask).mul(params.uEnabled)),
    0.0,
    1.0,
  );

  return {
    snowCoverage,
    driftHeight,
    bermMask,
    plowed: plowedEff,
    tireTrack,
    slopeMask,
    openSky,
    shelterDisp,
  };
}

function evaluateEnvelopeSnowFill(plowedEff: any, shelterDisp: any, params: SnowParams): any {
  const plowStrength = clamp(params.uPlowLevel, 0.0, 1.0);
  const plowClamp = float(1.0).sub(smoothstep(float(0.12), float(0.46), plowedEff).mul(plowStrength));
  const shapedClamp = plowClamp.mul(plowClamp);
  const depthDrive = clamp(params.uSnowThickness.div(0.22), 0.0, 1.0);
  return clamp(
    params.uSnowAmount.mul(params.uEnabled).mul(depthDrive).mul(shelterDisp).mul(shapedClamp),
    0.0,
    1.0,
  );
}

/**
 * Vertex-stage 3D Snow Accumulation Deformation (returns world-space vertical +Y displacement in meters).
 */
export function evaluateSnowDisplacementY(
  worldPosXZ: any,
  worldNormY: any,
  params: SnowParams,
  worldPosY?: any,
): any {
  if (!params.allowDisplacement || params.displacementScale <= 0 || params.snowWeight <= 0) {
    return float(0.0);
  }
  const m = evaluateSnowFieldMetrics(worldPosXZ, worldNormY, params);
  const upLo = Math.max(0.38, params.slopeThreshold - 0.04);
  const upLinear = smoothstep(float(upLo), float(0.96), worldNormY);
  const safeUp = upLinear.mul(upLinear);
  const blanket = m.snowCoverage.mul(mix(float(0.38), float(0.95), m.driftHeight));
  const bermLift = m.bermMask.mul(params.uSnowAmount).mul(0.42).mul(params.uEnabled);
  const combinedFactor = min(blanket.add(bermLift), float(1.28));
  const rawLift = combinedFactor.mul(params.uSnowThickness).mul(params.displacementScale).mul(safeUp);
  const plowStrength = clamp(params.uPlowLevel, 0.0, 1.0);
  const plowClamp = float(1.0).sub(smoothstep(float(0.12), float(0.46), m.plowed).mul(plowStrength));
  const shapedClamp = plowClamp.mul(plowClamp).mul(m.shelterDisp);
  const normalLiftY = rawLift.mul(shapedClamp);

  if (params.useSnowEnvelope && params.envelope && worldPosY !== undefined) {
    const env = params.envelope.sampleNode(worldPosXZ);
    const hBase = env.x;
    const hMed = env.y;
    const hWide = env.z;
    const valid = clamp(env.w, 0.0, 1.0).mul(params.envelope.resources.uHasEnvelope);

    // Automatic buried-layer occlusion: if the local 1-texel minimum captured height `hMin`
    // sits strictly above this vertex, the vertex is buried underneath an overlying road,
    // sidewalk, or plaza and receives ZERO snow displacement (no manual terrain trenching!).
    const hMin = params.envelope.sampleMinBaseNode(worldPosXZ);
    const occluded = smoothstep(float(0.015), float(0.05), hMin.sub(worldPosY)).mul(valid);
    const exposed = float(1.0).sub(occluded);

    const snowFill = evaluateEnvelopeSnowFill(m.plowed, m.shelterDisp, params);
    const snowPresence = smoothstep(float(0.0), float(0.08), snowFill);
    const smooth1 = smoothstep(float(0.0), float(0.55), snowFill);
    const smooth2 = smoothstep(float(0.28), float(1.0), snowFill);
    const hSmooth = mix(mix(hBase, hMed, smooth1), hWide, smooth2);

    const mUp = evaluateSnowFieldMetrics(worldPosXZ, float(1.0), params);
    const upBlanket = mUp.snowCoverage.mul(mix(float(0.38), float(0.95), mUp.driftHeight));
    const upBerm = mUp.bermMask.mul(params.uSnowAmount).mul(0.42).mul(params.uEnabled);
    const envLiftY = min(upBlanket.add(upBerm), float(1.28))
      .mul(params.uSnowThickness)
      .mul(params.displacementScale)
      .mul(shapedClamp);

    // If a vertex sits just inside the rim of a slightly higher overlying mesh (e.g. flat terrain
    // tucked 5 cm under a sidewalk edge), tuck 8 mm below the envelope to prevent coplanar z-fighting.
    const underRim = smoothstep(float(0.03), float(0.08), hBase.sub(worldPosY)).mul(valid);
    const targetSnowY = mix(worldPosY, hSmooth.add(envLiftY).sub(underRim.mul(0.008)), snowPresence);
    const envelopeDelta = max(float(0.0), targetSnowY.sub(worldPosY));

    const isUpward = smoothstep(float(0.35), float(0.75), worldNormY);
    const nearTopRim = smoothstep(hBase.sub(0.12), hBase.sub(0.02), worldPosY);
    const topEnvelopeMask = max(isUpward, nearTopRim).mul(valid);

    return mix(normalLiftY, envelopeDelta, topEnvelopeMask).mul(exposed);
  }

  return normalLiftY;
}

const SnowSampledRHStruct = struct(
  {
    heightRough: 'vec2',
  },
  'SubstrateSnowRH',
);

/**
 * Evaluates Height-Lerp snow coverage mask & optional gated snow RH texture lookup.
 * Shared cleanly between fragment surface shading (`evaluateSnowSurface`) and normal shading (`evaluateSnowNormal`)!
 */
function evaluateSnowMaskAndRH(
  wpXZ: any,
  baseHeight: any,
  params: SnowParams,
  vertexLiftY?: any,
): {
  m: ReturnType<typeof evaluateSnowFieldMetrics>;
  snowMask: any;
  snowTile: ReturnType<typeof buildStochasticTiling> | null;
  snowTexRough: any;
} {
  const m = evaluateSnowFieldMetrics(wpXZ, normalWorldGeometry.y, params);
  const st = params.snowTextures;
  const camDist = length(cameraPosition.sub(positionWorld));
  const snowTile = st
    ? buildStochasticTiling(
        wpXZ.mul(st.uTileScale),
        0.72,
        params.uStochasticLodDist ? { camDist, uSingleTapDist: params.uStochasticLodDist } : undefined,
      )
    : null;

  const macroPatch = substrateFbm3(wpXZ.mul(0.26).add(vec2(14.3, 6.7)));
  const mesoPatch = substrateFbm3(
    vec2(
      wpXZ.x.mul(0.8).sub(wpXZ.y.mul(0.6)),
      wpXZ.x.mul(0.6).add(wpXZ.y.mul(0.8)),
    )
      .mul(0.78)
      .add(vec2(5.4, 9.2)),
  );

  const procSnowH = clamp(
    float(0.38).add(m.driftHeight.mul(0.32)).add(mesoPatch.mul(0.30)),
    0.0,
    1.0,
  );

  let snowMicroH: any = procSnowH;
  let snowTexRough: any = float(0.92);

  if (st && snowTile) {
    // Gate 4K stochastic snow RH fetches behind `uSnowAmount > 0.001 && covDrive > 0.001`:
    // Dry/Rain presets and cleanly plowed road centers perform ZERO snow RH texture reads!
    const rhRes: any = (Fn(() => {
      const outH = float(procSnowH).toVar();
      const outR = float(0.92).toVar();
      If(
        params.uSnowAmount
          .greaterThan(float(0.001))
          .and(params.uEnabled.greaterThan(float(0.5)))
          .and(m.snowCoverage.greaterThan(float(0.001))),
        () => {
          const packed = sampleStochastic(st.roughTex, snowTile);
          outR.assign(packed.g);
          const sampledH = float(packed.x).toVar();
          if (st.bindSeparateHeight) {
            If(st.uPackedRH.lessThan(float(0.5)), () => {
              sampledH.assign(sampleStochastic(st.heightTex, snowTile).x);
            });
          }
          outH.assign(mix(procSnowH, sampledH, st.uHasHeight));
        },
      );
      return SnowSampledRHStruct(vec2(outH, outR));
    })() as any).toVar();

    const hr = rhRes.get('heightRough');
    snowMicroH = hr.x;
    snowTexRough = hr.y;
  }

  const hInfluence = clamp(float(params.snowHeightInfluence ?? 0.8), 0.0, 1.0);
  const covDrive = clamp(m.snowCoverage, 0.0, 1.0);
  const cavitySignal = float(1.0).sub(baseHeight);
  const macroOrganic = macroPatch.mul(0.58).add(mesoPatch.mul(0.42));
  const combinedRelief = mix(macroOrganic, cavitySignal, hInfluence);
  const hDiff = clamp(
    snowMicroH.mul(0.34).add(combinedRelief.mul(0.82)).add(macroPatch.sub(0.5).mul(0.28)).sub(0.08),
    0.0,
    1.0,
  );
  const threshold = float(1.0).sub(covDrive);
  const contrast = mix(float(0.16), float(0.11), hInfluence);
  const heightMask = smoothstep(threshold.sub(contrast), threshold.add(contrast), hDiff);
  let snowMask: any = clamp(
    heightMask.mul(smoothstep(float(0.0), float(0.05), covDrive)).add(smoothstep(float(0.86), float(0.99), covDrive)),
    0.0,
    1.0,
  );
  if (vertexLiftY) {
    const liftedMask = smoothstep(float(0.055), float(0.16), vertexLiftY);
    snowMask = max(snowMask, liftedMask);
  }

  return { m, snowMask, snowTile, snowTexRough };
}

/**
 * Evaluates ONLY the snow normal perturbation (for Three.js's `NORMAL` sub-build without pulling
 * fragment albedo/roughness/decal-albedo nodes into `NORMAL`!).
 */
export function evaluateSnowNormalView(
  baseNormalView: any,
  baseHeight: any,
  params: SnowParams,
  vertexLiftY?: any,
  moundGradXZ?: any,
): any {
  return Fn(() => {
    const wpXZ = positionWorld.xz;
    const outNormal = vec3(baseNormalView).toVar();

    // Precompute stochastic tiling derivatives outside non-uniform control flow (100% legal WGSL!)
    const st = params.snowTextures;
    const camDist = length(cameraPosition.sub(positionWorld)).toVar();
    const snowTile = st
      ? buildStochasticTiling(
          wpXZ.mul(st.uTileScale),
          0.72,
          params.uStochasticLodDist ? { camDist, uSingleTapDist: params.uStochasticLodDist } : undefined,
        )
      : null;

    If(params.uSnowAmount.greaterThan(float(0.001)).and(params.uEnabled.greaterThan(float(0.5))), () => {
      const m = evaluateSnowFieldMetrics(wpXZ, normalWorldGeometry.y, params);
      const macroPatch = substrateFbm3(wpXZ.mul(0.26).add(vec2(14.3, 6.7)));
      const mesoPatch = substrateFbm3(
        vec2(
          wpXZ.x.mul(0.8).sub(wpXZ.y.mul(0.6)),
          wpXZ.x.mul(0.6).add(wpXZ.y.mul(0.8)),
        )
          .mul(0.78)
          .add(vec2(5.4, 9.2)),
      );
      const procSnowH = clamp(
        float(0.38).add(m.driftHeight.mul(0.32)).add(mesoPatch.mul(0.30)),
        0.0,
        1.0,
      );
      const hInfluence = clamp(float(params.snowHeightInfluence ?? 0.8), 0.0, 1.0);
      const covDrive = clamp(m.snowCoverage, 0.0, 1.0);
      const cavitySignal = float(1.0).sub(baseHeight);
      const macroOrganic = macroPatch.mul(0.58).add(mesoPatch.mul(0.42));
      const combinedRelief = mix(macroOrganic, cavitySignal, hInfluence);
      const hDiff = clamp(
        procSnowH.mul(0.34).add(combinedRelief.mul(0.82)).add(macroPatch.sub(0.5).mul(0.28)).sub(0.08),
        0.0,
        1.0,
      );
      const threshold = float(1.0).sub(covDrive);
      const contrast = mix(float(0.16), float(0.11), hInfluence);
      const heightMask = smoothstep(threshold.sub(contrast), threshold.add(contrast), hDiff);
      const snowMask = clamp(
        heightMask.mul(smoothstep(float(0.0), float(0.05), covDrive)).add(smoothstep(float(0.86), float(0.99), covDrive)),
        0.0,
        1.0,
      ).toVar();
      if (vertexLiftY) {
        snowMask.assign(max(snowMask, smoothstep(float(0.055), float(0.16), vertexLiftY)));
      }

      If(snowMask.greaterThan(float(0.01)), () => {
        const eps = float(0.26);
        const hC: any = m.driftHeight;
        const hX: any = substrateSnowDriftHeight(wpXZ.add(vec2(eps, 0.0)), params.uWindDir);
        const hZ: any = substrateSnowDriftHeight(wpXZ.add(vec2(0.0, eps)), params.uWindDir);

        const gradX: any = float(hX.sub(hC).div(eps).mul(params.uSnowThickness.mul(2.1).add(0.10))).toVar();
        const gradZ: any = float(hZ.sub(hC).div(eps).mul(params.uSnowThickness.mul(2.1).add(0.10))).toVar();

        if (params.respectPlowedLanes) {
          const plowStrength = clamp(params.uPlowLevel, 0.0, 1.0);
          const bermGain = smoothstep(float(0.04), float(0.42), plowStrength);
          const fXRaw: any = clamp(params.field.sampleNode(wpXZ.add(vec2(eps, 0.0))).x, 0.0, 1.0);
          const fZRaw: any = clamp(params.field.sampleNode(wpXZ.add(vec2(0.0, eps))).x, 0.0, 1.0);
          const bandX: any = smoothstep(float(0.01), float(0.22), fXRaw).mul(
            float(1.0).sub(smoothstep(float(0.74), float(0.96), fXRaw)),
          );
          const bandZ: any = smoothstep(float(0.01), float(0.22), fZRaw).mul(
            float(1.0).sub(smoothstep(float(0.74), float(0.96), fZRaw)),
          );
          const fX: any = clamp(fXRaw.add(hX.sub(0.5).mul(0.18).mul(bandX)), 0.0, 1.0);
          const fZ: any = clamp(fZRaw.add(hZ.sub(0.5).mul(0.18).mul(bandZ)), 0.0, 1.0);
          const bC: any = m.bermMask;
          const bX: any = smoothstep(float(0.01), float(0.16), fX)
            .mul(float(1.0).sub(smoothstep(float(0.16), float(0.42), fX)))
            .mul(bermGain);
          const bZ: any = smoothstep(float(0.01), float(0.16), fZ)
            .mul(float(1.0).sub(smoothstep(float(0.16), float(0.42), fZ)))
            .mul(bermGain);
          const bermStrength = params.uSnowAmount.mul(params.uSnowThickness.mul(1.35).add(0.14));
          gradX.addAssign(bX.sub(bC).div(eps).mul(bermStrength));
          gradZ.addAssign(bZ.sub(bC).div(eps).mul(bermStrength));
        }

        const envNormalBoost = float(0.0).toVar();
        if (params.useSnowEnvelope && params.envelope) {
          const snowFill = evaluateEnvelopeSnowFill(m.plowed, m.shelterDisp, params);
          const snowPresence = smoothstep(float(0.0), float(0.08), snowFill);
          const smooth1 = smoothstep(float(0.0), float(0.55), snowFill);
          const smooth2 = smoothstep(float(0.28), float(1.0), snowFill);

          const envC = params.envelope.sampleNode(wpXZ);
          const envX = params.envelope.sampleNode(wpXZ.add(vec2(eps, 0.0)));
          const envZ = params.envelope.sampleNode(wpXZ.add(vec2(0.0, eps)));
          const envValid = clamp(envC.w, 0.0, 1.0).mul(params.envelope.resources.uHasEnvelope).mul(snowPresence);

          const hCEnv = mix(mix(envC.x, envC.y, smooth1), envC.z, smooth2);
          const hXEnv = mix(mix(envX.x, envX.y, smooth1), envX.z, smooth2);
          const hZEnv = mix(mix(envZ.x, envZ.y, smooth1), envZ.z, smooth2);
          gradX.addAssign(hXEnv.sub(hCEnv).div(eps).mul(envValid));
          gradZ.addAssign(hZEnv.sub(hCEnv).div(eps).mul(envValid));
          envNormalBoost.assign(envValid);
        }

        if (moundGradXZ) {
          gradX.addAssign(moundGradXZ.x);
          gradZ.addAssign(moundGradXZ.y);
        }

        if (st && snowTile) {
          const microMax = params.uSnowMicroNormalMax ?? float(65.0);
          const microFade = float(1.0).sub(smoothstep(microMax.mul(0.6), max(microMax, float(1.0)), camDist));
          If(microFade.greaterThan(float(0.01)).and(st.uHasNormal.greaterThan(float(0.5))), () => {
            const snowN = sampleStochasticNormalTS(st.normalTex, snowTile);
            const snowTexNx = snowN.x.mul(st.uNormalScale).mul(st.uHasNormal).mul(microFade);
            const snowTexNz = snowN.y.mul(st.uNormalScale).mul(st.uHasNormal).mul(microFade);
            gradX.subAssign(snowTexNx.mul(0.55));
            gradZ.addAssign(snowTexNz.mul(0.55));
          });
        }

        const baseWorldN = normalize(mix(normalWorldGeometry, vec3(0.0, 1.0, 0.0), envNormalBoost));
        const perturbedWorldN = normalize(
          baseWorldN.add(vec3(gradX.negate(), float(0.0), gradZ.negate())),
        );
        const snowNormalView = normalize(cameraViewMatrix.mul(vec4(perturbedWorldN, 0.0)).xyz);
        const thickBlend = smoothstep(0.15, 0.78, snowMask);
        const normalStrength = mix(
          mix(float(0.35), float(0.94), thickBlend),
          float(1.0),
          envNormalBoost.mul(thickBlend),
        ).mul(smoothstep(0.02, 0.16, snowMask));
        outNormal.assign(blendViewNormals(outNormal, snowNormalView, normalStrength));
      });
    });

    return outNormal;
  })();
}

/**
 * Fragment-stage UE5 Substrate Snow Layer (albedo, roughness, metalness, emissive glints + optional normal).
 * All 4K stochastic snow texture reads are gated behind `snowMask > 0.002` using precomputed derivatives,
 * so bare plowed asphalt and dry/rain scenes execute ZERO snow texture fetches!
 */
export function evaluateSnowAccumulation(
  baseSlab: SubstrateSlab,
  params: SnowParams,
  vertexLiftY?: any,
  moundGradXZ?: any,
  options?: { skipNormal?: boolean },
): SnowEvaluation {
  const wpXZ = positionWorld.xz;
  const { m, snowMask, snowTile, snowTexRough } = evaluateSnowMaskAndRH(
    wpXZ,
    baseSlab.height,
    params,
    vertexLiftY,
  );
  const st = params.snowTextures;

  const finalSnowNormal = options?.skipNormal
    ? baseSlab.normalView
    : evaluateSnowNormalView(baseSlab.normalView, baseSlab.height, params, vertexLiftY, moundGradXZ);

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

  // Physical snow albedo with gated 4K stochastic snow albedo lookup (0 fetches on bare road/dry scenes!)
  const sunN = normalize(params.uSunDir);
  const directSun = smoothstep(float(0.24), float(0.56), sunN.y)
    .mul(clamp(params.uSunIntensity, 0.0, 1.0))
    .mul(smoothstep(float(0.18), float(0.65), dot(normalWorldGeometry, sunN)));
  const grainVar = substrateValueNoise(wpXZ.mul(14.0));
  const powderMicro = substrateValueNoise(wpXZ.mul(42.0));
  const procPureSnow = mix(
    vec3(0.76, 0.83, 0.92),
    vec3(0.97, 0.98, 1.0),
    clamp(m.driftHeight.mul(0.68).add(0.32), 0.0, 1.0),
  ).mul(float(0.965).add(powderMicro.mul(0.055)));

  const pureSnow = st && snowTile
    ? Fn(() => {
        const outRgb = vec3(procPureSnow).toVar();
        If(snowMask.greaterThan(float(0.002)).and(st.uHasAlbedo.greaterThan(float(0.5))), () => {
          const texSnowRgb = sampleStochastic(st.albedoTex, snowTile).rgb;
          const texturedPureSnow = texSnowRgb.mul(
            mix(
              vec3(0.86, 0.91, 0.99),
              vec3(1.05, 1.05, 1.06),
              clamp(m.driftHeight.mul(0.65).add(0.35), 0.0, 1.0),
            ),
          );
          outRgb.assign(mix(procPureSnow, texturedPureSnow, st.uHasAlbedo));
        });
        return outRgb;
      })()
    : procPureSnow;

  const slushColor = vec3(0.42, 0.45, 0.49);
  const snowAlbedo = mix(pureSnow, slushColor, slushMask.mul(0.72));

  const procRough = clamp(float(0.92).add(grainVar.sub(0.5).mul(0.10)), 0.85, 0.98);
  const texRough = clamp(mix(float(0.84), float(0.98), snowTexRough), 0.84, 0.98);
  const powderRough = st ? mix(procRough, texRough, st.uHasRough) : procRough;
  const snowRoughness = mix(powderRough, float(0.56), slushMask);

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
