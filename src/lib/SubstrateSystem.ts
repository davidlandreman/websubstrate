import * as THREE from 'three';
import { MeshPhysicalNodeMaterial, MeshStandardNodeMaterial } from 'three/webgpu';
import {
  Fn,
  If,
  attribute,
  clamp,
  float,
  materialColor,
  materialEmissive,
  materialMetalness,
  materialNormal,
  materialRoughness,
  mix,
  modelWorldMatrix,
  modelWorldMatrixInverse,
  normalLocal,
  normalWorldGeometry,
  normalize,
  positionLocal,
  positionWorld,
  struct,
  texture,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import type { SubstrateSlab } from './core/operators';
import {
  WorldDecalSystem,
  type WorldDecalSystemOptions,
} from './fields/WorldDecalSystem';
import {
  WorldSnowEnvelope,
  type SnowEnvelopeCaptureOptions,
} from './fields/WorldSnowEnvelope';
import {
  WorldSurfaceField,
  type WorldSurfaceFieldOptions,
} from './fields/WorldSurfaceField';
import { evaluateDecalNormalView, evaluateProjectedDecals } from './modifiers/decals';
import {
  evaluatePostDecalRoadGrime,
  evaluateRoadWear,
  evaluateRoadWearNormalView,
} from './modifiers/roadWear';
import {
  evaluateSidewalkJoints,
  evaluateSidewalkJointsNormalView,
  type SidewalkJointOptions,
} from './modifiers/sidewalk';
import {
  evaluateBuildingWeathering,
  evaluateBuildingWeatheringNormalView,
  type BuildingWeatheringOptions,
} from './modifiers/buildingWeathering';
import { SNOW_EDGE_WEIGHT_ATTR, SNOW_MOUND_GRAD_ATTR } from './geometry/snowMound';
import {
  evaluateSnowAccumulation,
  evaluateSnowDisplacementY,
  evaluateSnowNormalView,
  type SnowParams,
  type SnowTextureBindings,
} from './modifiers/snow';
import { evaluateWetnessAndPuddles, evaluateWetnessNormalView } from './modifiers/wetness';

const SubstrateFragOutStruct = struct(
  {
    color: 'vec3',
    rm: 'vec2',
    emissive: 'vec3',
  },
  'SubstrateFragOut',
);

export type SubstrateVizMode =
  | 'final'
  | 'snow_mask'
  | 'snow_displacement'
  | 'wetness_puddles'
  | 'road_wear'
  | 'decals';

const VIZ_MODE_INDEX: Readonly<Record<SubstrateVizMode, number>> = {
  final: 0,
  snow_mask: 1,
  snow_displacement: 2,
  wetness_puddles: 3,
  road_wear: 4,
  decals: 5,
};

export type SubstrateSurfacePreset =
  | 'asphalt_road'
  | 'concrete_sidewalk'
  | 'roof'
  | 'building_wall'
  | 'terrain_turf'
  | 'metal_prop'
  | 'vehicle_body'
  | 'custom';

export interface SubstrateMaterialProfile {
  /** Named preset supplying sensible physical porosity, snow slope, displacement & road wear defaults. */
  readonly preset?: SubstrateSurfacePreset;
  /** Porosity in [0, 1] controlling wet Beer-Lambert albedo darkening. */
  readonly porosity?: number;
  /** Allow standing puddles on upward-facing surfaces. */
  readonly allowPuddles?: boolean;
  /** Road variability/wear strength multiplier (0 for non-road surfaces, 1 for asphalt roads). */
  readonly roadWearWeight?: number;
  /** Snow accumulation multiplier (0 disables snow, 1 = full snow). */
  readonly snowWeight?: number;
  /** Minimum upward normal Y where snow accumulates (default 0.48). */
  readonly snowSlopeThreshold?: number;
  /** Enable 3D vertex snow displacement puffing on upward faces. */
  readonly allowSnowDisplacement?: boolean;
  /** Multiplier on global `snowThicknessMeters` for this surface (0..1.5). */
  readonly snowDisplacementScale?: number;
  /** Respect `WorldSurfaceField.R` plowed road lane clearance & generate plowed snow berms. */
  readonly respectPlowedLanes?: boolean;
  /** Respect `WorldSurfaceField.A` overhead shelter mask (defaults to `false` for `roof` so roofs & awnings aren't shadowed by the shelter zone beneath them). */
  readonly respectShelter?: boolean;
  /**
   * Multiply 3D vertex snow displacement by the per-vertex `aSnowEdgeWeight` attribute generated
   * by `applySnowEdgeTaper(geometry)` so snow tapers smoothly to 0 at every roof/curb/box edge
   * and forms watertight 3D mounds with zero floating seams!
   */
  readonly useEdgeTaper?: boolean;
  /**
   * Participate in world-space diffused ground snow envelope smoothing (populated via
   * `substrate.captureSurfaceHeights(...)`) so rigid curbs, sidewalks, gutters & steps
   * progressively average out into continuous rolling snowdrifts as snow deepens.
   * Defaults to `true` for ground/road/sidewalk presets and `false` for roofs/walls/props/vehicles.
   */
  readonly useSnowEnvelope?: boolean;
  /** Optional TSL node providing normalized surface micro-height [0, 1] (defaults to 0.5). */
  readonly heightNode?: any;
  /**
   * Strength [0..1] of `heightNode` micro-relief in Height-Lerp snow breakthrough.
   * High (~0.85-0.95) for roofs/pavers/grass; moderate (~0.55) for roads so macro breakup dominates.
   */
  readonly snowHeightInfluence?: number;
  /** Whether this material receives world-space projected PBR decals (defaults to `true` on ground/walls, `false` on cars/props). */
  readonly receiveDecals?: boolean;
  /**
   * Opt-in curve-parameterized concrete sidewalk control joints, longitudinal curb expansion
   * strip, troweled borders, lateral broom finish & per-slab variation (uses mesh UVs in meters).
   * Off by default so it never clashes with baked tile textures; pass `{}` for realistic defaults.
   */
  readonly sidewalkJoints?: SidewalkJointOptions;
  /**
   * Opt-in architectural masonry blending (`raw_brick`, `painted_brick`, `stone_ashlar`),
   * Height-Lerped ground-splash dirt, vertical rain-runoff streaks, brittle hairline cracks,
   * and roof patina. Driven by `heightNode` when provided.
   */
  readonly buildingWeathering?: BuildingWeatheringOptions;
}

export interface SubstrateWeatherState {
  /** Snow accumulation coverage in [0, 1]. */
  readonly snowAmount: number;
  /** Peak 3D snow drift & berm vertical displacement in meters (e.g. 0.08..0.28). */
  readonly snowThicknessMeters: number;
  /** Street plowing level in [0, 1] (0 = unplowed snow-covered streets, 1 = cleanly plowed lanes). */
  readonly plowLevel: number;
  /** Global surface wetness in [0, 1]. */
  readonly wetness: number;
  /** Active rainfall intensity in [0, 1] driving concentric animated puddle ripples. */
  readonly rainIntensity: number;
  /** Standing puddle coverage multiplier in [0, 1]. */
  readonly puddleAmount: number;
  /** Road variability, tire tracks, aggregate patches & tar cracks intensity in [0, 1]. */
  readonly roadWear: number;
}

/** Optional high-resolution (e.g. 4K) seamless PBR texture set for the snow substrate layer. */
export interface SubstrateSnowTextures {
  /** sRGB powdery snow diffuse/albedo map. */
  readonly albedo?: THREE.Texture | null;
  /** Linear tangent-space OpenGL normal map for snow crust & micro-drifts. */
  readonly normal?: THREE.Texture | null;
  /** Linear grayscale roughness map (G channel). Ignored if `roughnessHeight` is provided. */
  readonly roughness?: THREE.Texture | null;
  /** Linear grayscale height/displacement map [0, 1] (R channel). Ignored if `roughnessHeight` is provided. */
  readonly height?: THREE.Texture | null;
  /**
   * Optional channel-packed linear texture (`R = height`, `G = roughness`) that halves VRAM and
   * saves 3 stochastic texture fetches per fragment compared to separate roughness + height maps!
   */
  readonly roughnessHeight?: THREE.Texture | null;
  /** World-space tile size in meters (default 3.6 m). */
  readonly tileMeters?: number;
  /** Strength multiplier for the snow micro-normal map (default 1.25). */
  readonly normalScale?: number;
}

/**
 * Distance-based GPU LOD configuration for `SubstrateSystem`.
 * All thresholds are backed by persistent GPU uniforms so quality presets or camera zoom tuning
 * update live with ZERO WebGPU shader recompiles!
 */
export interface SubstrateLodConfig {
  /** Distance (m) where 3-tap hexagonal stochastic tiling collapses smoothly to 1-tap (`0` = always 3-tap; default `55`). */
  readonly stochasticSingleTapMeters: number;
  /** Distance (m) where decal POM & directional micro-self-shadowing fade & skip (default `38`). */
  readonly decalReliefMaxMeters: number;
  /** Distance (m) where Pass-2 decal & road-rut normal perturbation fades & skips (default `65`). */
  readonly decalNormalMaxMeters: number;
  /** Global maximum draw distance (m) for projected decals (`0` = infinite; default `160`). */
  readonly decalCullMaxMeters: number;
  /** Distance (m) where animated raindrop ripples fade & skip evaluation (default `52`). */
  readonly rippleMaxMeters: number;
  /** Distance (m) where 4K snow micro-normal texture sampling fades & skips (default `65`). */
  readonly snowMicroNormalMaxMeters: number;
}

export const DEFAULT_SUBSTRATE_LOD: Readonly<SubstrateLodConfig> = {
  stochasticSingleTapMeters: 55,
  decalReliefMaxMeters: 38,
  decalNormalMaxMeters: 65,
  decalCullMaxMeters: 160,
  rippleMaxMeters: 52,
  snowMicroNormalMaxMeters: 65,
};

export interface SubstrateSystemOptions {
  /** Optional bounds/resolution for the built-in WorldSurfaceField (plowed lanes, tire tracks, puddle basins, shelter). */
  readonly field?: WorldSurfaceFieldOptions;
  /** Optional texture resolution for the built-in WorldSnowEnvelope height diffuser (default 256). */
  readonly envelopeResolution?: number;
  /** Optional configuration & initial atlas for the built-in projected PBR decal layer. */
  readonly decals?: WorldDecalSystemOptions;
  /** Optional high-resolution snow PBR texture set (albedo, normal, roughness, height). */
  readonly snowTextures?: SubstrateSnowTextures;
  /** Optional distance-LOD thresholds for stochastic tiling, decals, ripples, and snow micro-normals. */
  readonly lod?: Partial<SubstrateLodConfig>;
  /** Initial weather & road wear state. */
  readonly initialState?: Partial<SubstrateWeatherState>;
  /** Initial enabled state (default true; set false for stylized/Cartoon modes). */
  readonly enabled?: boolean;
}

interface ResolvedMaterialProfile {
  readonly porosity: number;
  readonly allowPuddles: boolean;
  readonly roadWearWeight: number;
  readonly snowWeight: number;
  readonly snowSlopeThreshold: number;
  readonly allowSnowDisplacement: boolean;
  readonly snowDisplacementScale: number;
  readonly respectPlowedLanes: boolean;
  readonly respectShelter: boolean;
  readonly useEdgeTaper: boolean;
  readonly useSnowEnvelope: boolean;
  readonly snowHeightInfluence: number;
  readonly receiveDecals: boolean;
  readonly heightNode?: any;
  readonly sidewalkJoints?: SidewalkJointOptions;
  readonly buildingWeathering?: BuildingWeatheringOptions;
}

const PRESET_DEFAULTS: Readonly<Record<SubstrateSurfacePreset, ResolvedMaterialProfile>> = {
  asphalt_road: {
    porosity: 0.88,
    allowPuddles: true,
    roadWearWeight: 1.0,
    snowWeight: 1.0,
    snowSlopeThreshold: 0.55,
    allowSnowDisplacement: true,
    snowDisplacementScale: 0.9,
    respectPlowedLanes: true,
    respectShelter: true,
    useEdgeTaper: false,
    useSnowEnvelope: true,
    snowHeightInfluence: 0.56,
    receiveDecals: true,
  },
  concrete_sidewalk: {
    porosity: 0.78,
    allowPuddles: true,
    roadWearWeight: 0.0,
    snowWeight: 0.95,
    snowSlopeThreshold: 0.52,
    allowSnowDisplacement: true,
    snowDisplacementScale: 0.9,
    respectPlowedLanes: true,
    respectShelter: true,
    useEdgeTaper: false,
    useSnowEnvelope: true,
    snowHeightInfluence: 0.86,
    receiveDecals: true,
  },
  roof: {
    porosity: 0.65,
    allowPuddles: false,
    roadWearWeight: 0.0,
    snowWeight: 1.0,
    snowSlopeThreshold: 0.36,
    allowSnowDisplacement: true,
    snowDisplacementScale: 1.15,
    respectPlowedLanes: false,
    respectShelter: false,
    useEdgeTaper: false,
    useSnowEnvelope: false,
    snowHeightInfluence: 0.94,
    receiveDecals: false,
  },
  building_wall: {
    porosity: 0.72,
    allowPuddles: false,
    roadWearWeight: 0.0,
    snowWeight: 0.85,
    snowSlopeThreshold: 0.52,
    allowSnowDisplacement: false,
    snowDisplacementScale: 0.0,
    respectPlowedLanes: false,
    respectShelter: true,
    useEdgeTaper: false,
    useSnowEnvelope: false,
    snowHeightInfluence: 0.85,
    receiveDecals: true,
  },
  terrain_turf: {
    porosity: 0.6,
    allowPuddles: false,
    roadWearWeight: 0.0,
    snowWeight: 1.0,
    snowSlopeThreshold: 0.42,
    allowSnowDisplacement: true,
    snowDisplacementScale: 0.9,
    respectPlowedLanes: true,
    respectShelter: true,
    useEdgeTaper: false,
    useSnowEnvelope: true,
    snowHeightInfluence: 0.82,
    receiveDecals: true,
  },
  metal_prop: {
    porosity: 0.12,
    allowPuddles: false,
    roadWearWeight: 0.0,
    snowWeight: 0.92,
    snowSlopeThreshold: 0.52,
    allowSnowDisplacement: true,
    snowDisplacementScale: 0.52,
    respectPlowedLanes: false,
    respectShelter: true,
    useEdgeTaper: false,
    useSnowEnvelope: false,
    snowHeightInfluence: 0.78,
    receiveDecals: false,
  },
  vehicle_body: {
    porosity: 0.05,
    allowPuddles: false,
    roadWearWeight: 0.0,
    snowWeight: 0.45,
    snowSlopeThreshold: 0.65,
    allowSnowDisplacement: false,
    snowDisplacementScale: 0.0,
    respectPlowedLanes: false,
    respectShelter: true,
    useEdgeTaper: false,
    useSnowEnvelope: false,
    snowHeightInfluence: 0.35,
    receiveDecals: false,
  },
  custom: {
    porosity: 0.5,
    allowPuddles: false,
    roadWearWeight: 0.0,
    snowWeight: 1.0,
    snowSlopeThreshold: 0.48,
    allowSnowDisplacement: true,
    snowDisplacementScale: 0.85,
    respectPlowedLanes: false,
    respectShelter: true,
    useEdgeTaper: false,
    useSnowEnvelope: false,
    snowHeightInfluence: 0.75,
    receiveDecals: true,
  },
};

export function resolveSubstrateProfile(profile: SubstrateMaterialProfile = {}): ResolvedMaterialProfile {
  const base = PRESET_DEFAULTS[profile.preset ?? 'custom'];
  const useEdgeTaper = profile.useEdgeTaper ?? base.useEdgeTaper;
  // Opting into edge-tapered snow mounding (`useEdgeTaper: true` after `applySnowEdgeTaper(geo)`)
  // automatically activates 3D snow displacement unless explicitly disabled.
  const allowSnowDisplacement =
    profile.allowSnowDisplacement ?? (useEdgeTaper ? true : base.allowSnowDisplacement);
  const snowDisplacementScale =
    profile.snowDisplacementScale ??
    (base.snowDisplacementScale > 0
      ? base.snowDisplacementScale
      : allowSnowDisplacement
        ? 0.65
        : 0.0);
  return {
    porosity: profile.porosity ?? base.porosity,
    allowPuddles: profile.allowPuddles ?? base.allowPuddles,
    roadWearWeight: profile.roadWearWeight ?? base.roadWearWeight,
    snowWeight: profile.snowWeight ?? base.snowWeight,
    snowSlopeThreshold: profile.snowSlopeThreshold ?? base.snowSlopeThreshold,
    allowSnowDisplacement,
    snowDisplacementScale,
    respectPlowedLanes: profile.respectPlowedLanes ?? base.respectPlowedLanes,
    respectShelter: profile.respectShelter ?? base.respectShelter,
    useEdgeTaper,
    useSnowEnvelope: profile.useSnowEnvelope ?? base.useSnowEnvelope,
    snowHeightInfluence: profile.snowHeightInfluence ?? base.snowHeightInfluence,
    receiveDecals: profile.receiveDecals ?? base.receiveDecals,
    heightNode: profile.heightNode,
    sidewalkJoints: profile.sidewalkJoints,
    buildingWeathering: profile.buildingWeathering,
  };
}

/**
 * WebSubstrate — UE5 Substrate-inspired layered material & world-surface controller
 * for Three.js WebGPU, designed as a first-class partner to `webnite` and `weblumen`.
 *
 * Features:
 *   - Persistent TSL uniforms (zero WebGPU shader recompiles when changing snow, rain, road wear, or Cartoon/Realism!)
 *   - Composes directly on top of ANY `MeshStandardNodeMaterial` / `MeshPhysicalNodeMaterial`
 *   - First-class `createWebniteCustomizer(profile)` hook for `WebniteMaterialOptions`
 *   - Built-in 4-channel `WorldSurfaceField` (plowed lanes + snow berms, tire tracks, puddle basins, shelter)
 *   - True 3D snow accumulation deformation (vertex displacement + analytical drift/berm relief normals)
 */
export class SubstrateSystem {
  readonly surfaceField: WorldSurfaceField;
  readonly snowEnvelope: WorldSnowEnvelope;
  readonly decals: WorldDecalSystem;

  // Persistent GPU uniforms (mutated in-place every frame with ZERO pipeline recompilation!)
  readonly uEnabled = uniform(1.0);
  readonly uSnowAmount = uniform(0.0);
  readonly uSnowThickness = uniform(0.16);
  readonly uPlowLevel = uniform(1.0);
  readonly uWetness = uniform(0.0);
  readonly uRainIntensity = uniform(0.0);
  readonly uPuddleAmount = uniform(0.0);
  readonly uRoadWear = uniform(0.55);
  readonly uTime = uniform(0.0);
  readonly uWindDir = uniform(new THREE.Vector2(0.84, 0.54).normalize());
  readonly uSunDir = uniform(new THREE.Vector3(0.45, 0.78, 0.42).normalize());
  readonly uSunIntensity = uniform(1.0);
  readonly uVizMode = uniform(0.0);

  // Persistent GPU distance-LOD uniforms (mutate live via `setLodConfig` with ZERO shader recompiles!)
  readonly uStochasticLodMeters = uniform(DEFAULT_SUBSTRATE_LOD.stochasticSingleTapMeters);
  readonly uDecalReliefMax = uniform(DEFAULT_SUBSTRATE_LOD.decalReliefMaxMeters);
  readonly uDecalNormalMax = uniform(DEFAULT_SUBSTRATE_LOD.decalNormalMaxMeters);
  readonly uDecalCullMax = uniform(DEFAULT_SUBSTRATE_LOD.decalCullMaxMeters);
  readonly uRippleMax = uniform(DEFAULT_SUBSTRATE_LOD.rippleMaxMeters);
  readonly uSnowMicroNormalMax = uniform(DEFAULT_SUBSTRATE_LOD.snowMicroNormalMaxMeters);

  private enabled: boolean;
  private vizMode: SubstrateVizMode = 'final';
  private state: SubstrateWeatherState;
  private lodConfig: SubstrateLodConfig;
  private enhancedMaterialCount = 0;
  private readonly snowFallbackWhite = makeSnowFallbackTex([248, 250, 255, 255], true);
  private readonly snowFallbackNormal = makeSnowFallbackTex([128, 128, 255, 255], false);
  private readonly snowFallbackRough = makeSnowFallbackTex([235, 235, 235, 255], false);
  private readonly snowFallbackHeight = makeSnowFallbackTex([140, 140, 140, 255], false);
  private readonly snowTexBindings: SnowTextureBindings;

  constructor(opts: SubstrateSystemOptions = {}) {
    this.surfaceField = new WorldSurfaceField(opts.field);
    this.snowEnvelope = new WorldSnowEnvelope({
      resolution: opts.envelopeResolution ?? 256,
      minX: this.surfaceField.minX,
      minZ: this.surfaceField.minZ,
      spanMeters: this.surfaceField.spanMeters,
    });
    this.decals = new WorldDecalSystem(opts.decals);
    const makeSlot = (tex: THREE.Texture) => {
      const node = texture(tex);
      node.mergeable = false;
      return node;
    };
    const bindSeparateHeight = Boolean(
      opts.snowTextures?.height && !opts.snowTextures?.roughnessHeight,
    );
    this.snowTexBindings = {
      albedoTex: makeSlot(this.snowFallbackWhite),
      normalTex: makeSlot(this.snowFallbackNormal),
      roughTex: makeSlot(this.snowFallbackRough),
      heightTex: makeSlot(this.snowFallbackHeight),
      bindSeparateHeight,
      uHasAlbedo: uniform(0.0),
      uHasNormal: uniform(0.0),
      uHasRough: uniform(0.0),
      uHasHeight: uniform(0.0),
      uPackedRH: uniform(0.0),
      uTileScale: uniform(1.0 / 3.6),
      uNormalScale: uniform(1.25),
    };
    this.enabled = opts.enabled ?? true;
    this.state = {
      snowAmount: opts.initialState?.snowAmount ?? 0.0,
      snowThicknessMeters: opts.initialState?.snowThicknessMeters ?? 0.16,
      plowLevel: opts.initialState?.plowLevel ?? 1.0,
      wetness: opts.initialState?.wetness ?? 0.0,
      rainIntensity: opts.initialState?.rainIntensity ?? 0.0,
      puddleAmount: opts.initialState?.puddleAmount ?? 0.0,
      roadWear: opts.initialState?.roadWear ?? 0.55,
    };
    this.lodConfig = {
      stochasticSingleTapMeters: Math.max(
        0,
        opts.lod?.stochasticSingleTapMeters ?? DEFAULT_SUBSTRATE_LOD.stochasticSingleTapMeters,
      ),
      decalReliefMaxMeters: Math.max(
        1,
        opts.lod?.decalReliefMaxMeters ?? DEFAULT_SUBSTRATE_LOD.decalReliefMaxMeters,
      ),
      decalNormalMaxMeters: Math.max(
        0,
        opts.lod?.decalNormalMaxMeters ?? DEFAULT_SUBSTRATE_LOD.decalNormalMaxMeters,
      ),
      decalCullMaxMeters: Math.max(
        0,
        opts.lod?.decalCullMaxMeters ?? DEFAULT_SUBSTRATE_LOD.decalCullMaxMeters,
      ),
      rippleMaxMeters: Math.max(
        1,
        opts.lod?.rippleMaxMeters ?? DEFAULT_SUBSTRATE_LOD.rippleMaxMeters,
      ),
      snowMicroNormalMaxMeters: Math.max(
        1,
        opts.lod?.snowMicroNormalMaxMeters ?? DEFAULT_SUBSTRATE_LOD.snowMicroNormalMaxMeters,
      ),
    };
    if (opts.snowTextures) {
      this.setSnowTextures(opts.snowTextures);
    }
    this.syncUniforms();
    this.syncLodUniforms();
  }

  /**
   * Bind or clear optional high-resolution (e.g. 4K) snow PBR textures (albedo, normal,
   * roughness, height) dynamically with ZERO WebGPU shader recompilation.
   */
  setSnowTextures(textures: SubstrateSnowTextures | null): void {
    const b = this.snowTexBindings;
    const packedRH =
      textures?.roughnessHeight ??
      (textures?.roughness && textures.roughness === textures.height ? textures.roughness : null);
    b.albedoTex.value = textures?.albedo ?? this.snowFallbackWhite;
    b.normalTex.value = textures?.normal ?? this.snowFallbackNormal;
    b.roughTex.value = packedRH ?? textures?.roughness ?? this.snowFallbackRough;
    b.heightTex.value = packedRH ? this.snowFallbackHeight : (textures?.height ?? this.snowFallbackHeight);
    b.uHasAlbedo.value = textures?.albedo ? 1.0 : 0.0;
    b.uHasNormal.value = textures?.normal ? 1.0 : 0.0;
    b.uHasRough.value = packedRH || textures?.roughness ? 1.0 : 0.0;
    b.uHasHeight.value = packedRH || textures?.height ? 1.0 : 0.0;
    b.uPackedRH.value = packedRH ? 1.0 : 0.0;
    const tileM = textures?.tileMeters ?? 3.6;
    b.uTileScale.value = 1.0 / Math.max(0.2, Number.isFinite(tileM) ? tileM : 3.6);
    const nScale = textures?.normalScale ?? 1.25;
    b.uNormalScale.value = Math.max(0, Number.isFinite(nScale) ? nScale : 1.25);
  }

  setEnabled(enabled: boolean): void {
    this.enabled = enabled;
    this.uEnabled.value = enabled ? 1.0 : 0.0;
  }

  isEnabled(): boolean {
    return this.enabled;
  }

  setState(patch: Partial<SubstrateWeatherState>): void {
    this.state = {
      snowAmount: clampNum(patch.snowAmount ?? this.state.snowAmount, 0, 1),
      snowThicknessMeters: clampNum(
        patch.snowThicknessMeters ?? this.state.snowThicknessMeters,
        0,
        0.65,
      ),
      plowLevel: clampNum(patch.plowLevel ?? this.state.plowLevel, 0, 1),
      wetness: clampNum(patch.wetness ?? this.state.wetness, 0, 1),
      rainIntensity: clampNum(patch.rainIntensity ?? this.state.rainIntensity, 0, 1),
      puddleAmount: clampNum(patch.puddleAmount ?? this.state.puddleAmount, 0, 1),
      roadWear: clampNum(patch.roadWear ?? this.state.roadWear, 0, 1),
    };
    this.syncUniforms();
  }

  getState(): Readonly<SubstrateWeatherState> {
    return this.state;
  }

  /** Update distance-LOD thresholds dynamically at runtime with ZERO WebGPU shader recompiles. */
  setLodConfig(patch: Partial<SubstrateLodConfig>): void {
    this.lodConfig = {
      stochasticSingleTapMeters: Math.max(
        0,
        patch.stochasticSingleTapMeters ?? this.lodConfig.stochasticSingleTapMeters,
      ),
      decalReliefMaxMeters: Math.max(
        1,
        patch.decalReliefMaxMeters ?? this.lodConfig.decalReliefMaxMeters,
      ),
      decalNormalMaxMeters: Math.max(
        0,
        patch.decalNormalMaxMeters ?? this.lodConfig.decalNormalMaxMeters,
      ),
      decalCullMaxMeters: Math.max(
        0,
        patch.decalCullMaxMeters ?? this.lodConfig.decalCullMaxMeters,
      ),
      rippleMaxMeters: Math.max(
        1,
        patch.rippleMaxMeters ?? this.lodConfig.rippleMaxMeters,
      ),
      snowMicroNormalMaxMeters: Math.max(
        1,
        patch.snowMicroNormalMaxMeters ?? this.lodConfig.snowMicroNormalMaxMeters,
      ),
    };
    this.syncLodUniforms();
  }

  getLodConfig(): Readonly<SubstrateLodConfig> {
    return this.lodConfig;
  }

  private syncLodUniforms(): void {
    this.uStochasticLodMeters.value = this.lodConfig.stochasticSingleTapMeters;
    this.uDecalReliefMax.value = this.lodConfig.decalReliefMaxMeters;
    this.uDecalNormalMax.value = this.lodConfig.decalNormalMaxMeters;
    this.uDecalCullMax.value = this.lodConfig.decalCullMaxMeters;
    this.uRippleMax.value = this.lodConfig.rippleMaxMeters;
    this.uSnowMicroNormalMax.value = this.lodConfig.snowMicroNormalMaxMeters;
  }

  setSunDirection(dir: THREE.Vector3, directSunIntensity?: number): void {
    if (dir.lengthSq() > 1e-6) {
      this.uSunDir.value.copy(dir).normalize();
    }
    if (directSunIntensity !== undefined && Number.isFinite(directSunIntensity)) {
      this.uSunIntensity.value = clampNum(directSunIntensity, 0, 1);
    }
  }

  /** Set direct daytime sunlight intensity in [0, 1] (0 at night/evening -> suppresses sunlit snow sparkle). */
  setSunIntensity(directSunIntensity: number): void {
    this.uSunIntensity.value = clampNum(directSunIntensity, 0, 1);
  }

  setWindDirection(x: number, z: number): void {
    const len = Math.hypot(x, z);
    if (len > 1e-5) {
      this.uWindDir.value.set(x / len, z / len);
    }
  }

  setVisualizationMode(mode: SubstrateVizMode): void {
    this.vizMode = mode;
    this.uVizMode.value = VIZ_MODE_INDEX[mode];
  }

  getVisualizationMode(): SubstrateVizMode {
    return this.vizMode;
  }

  getEnhancedMaterialCount(): number {
    return this.enhancedMaterialCount;
  }

  /**
   * Capture underlying ground/road/sidewalk/curb heights so snowfall progressively averages out
   * rigid underlying geometry transitions (curbs, steps, gutters, and mesh seams) into smooth
   * rolling snowdrifts as snow deepens!
   */
  captureSurfaceHeights(
    objects: THREE.Object3D | readonly THREE.Object3D[],
    options?: SnowEnvelopeCaptureOptions,
  ): void {
    this.snowEnvelope.captureFromObjects(objects, options);
  }

  /** Advance animated raindrop ripples & surface clock. */
  update(realDt: number): void {
    if (realDt > 0 && Number.isFinite(realDt)) {
      this.uTime.value += Math.min(realDt, 0.1);
    }
  }

  private syncUniforms(): void {
    this.uEnabled.value = this.enabled ? 1.0 : 0.0;
    this.uSnowAmount.value = this.state.snowAmount;
    this.uSnowThickness.value = this.state.snowThicknessMeters;
    this.uPlowLevel.value = this.state.plowLevel;
    this.uWetness.value = this.state.wetness;
    this.uRainIntensity.value = this.state.rainIntensity;
    this.uPuddleAmount.value = this.state.puddleAmount;
    this.uRoadWear.value = this.state.roadWear;
  }

  /**
   * Compose WebSubstrate road wear, rain wetness/puddles, and 3D snow accumulation & deformation
   * directly on top of ANY Three.js WebGPU `MeshStandardNodeMaterial` or `MeshPhysicalNodeMaterial`.
   *
   * Preserves all existing `colorNode`, `roughnessNode`, `metalnessNode`, `normalNode`,
   * `emissiveNode`, and `positionNode` graphs so it composes seamlessly over existing PBR shaders!
   */
  enhanceMaterial(
    mat: MeshStandardNodeMaterial | MeshPhysicalNodeMaterial,
    profile: SubstrateMaterialProfile = {},
  ): void {
    const p = resolveSubstrateProfile(profile);
    this.enhancedMaterialCount++;

    const prevColorNode: any = mat.colorNode;
    const prevRoughNode: any = mat.roughnessNode;
    const prevMetalNode: any = mat.metalnessNode;
    const prevNormalNode: any = mat.normalNode;
    const prevEmissiveNode: any = mat.emissiveNode;
    const prevPosNode: any = mat.positionNode;

    const snowParams: SnowParams = {
      uSnowAmount: this.uSnowAmount,
      uSnowThickness: this.uSnowThickness,
      uPlowLevel: this.uPlowLevel,
      uWetness: this.uWetness,
      uWindDir: this.uWindDir,
      uSunDir: this.uSunDir,
      uSunIntensity: this.uSunIntensity,
      uEnabled: this.uEnabled,
      snowWeight: p.snowWeight,
      slopeThreshold: p.snowSlopeThreshold,
      allowDisplacement: p.allowSnowDisplacement,
      displacementScale: p.snowDisplacementScale,
      respectPlowedLanes: p.respectPlowedLanes,
      respectShelter: p.respectShelter,
      field: this.surfaceField,
      envelope: this.snowEnvelope,
      useSnowEnvelope: p.useSnowEnvelope,
      snowTextures: this.snowTexBindings,
      snowHeightInfluence: p.snowHeightInfluence,
      uStochasticLodDist: this.uStochasticLodMeters,
      uSnowMicroNormalMax: this.uSnowMicroNormalMax,
    };

    // 1. Vertex-stage 3D Snow Accumulation Deformation (puffs snow drifts & plowed snow berms
    // along true world +Y regardless of mesh rotation or non-uniform scale, tapering smoothly
    // to 0 at every boundary/roof/curb edge when `useEdgeTaper: true`!)
    let vertexLiftVarying: any;
    let moundGradVarying: any;
    if (p.allowSnowDisplacement && p.snowDisplacementScale > 0 && p.snowWeight > 0) {
      const rawVertexLiftNode = Fn(() => {
        const basePos: any = prevPosNode ? vec3(prevPosNode) : positionLocal;
        const worldP = modelWorldMatrix.mul(vec4(basePos, 1.0)).xyz;
        const worldN = normalize(modelWorldMatrix.mul(vec4(normalLocal, 0.0)).xyz);
        return evaluateSnowDisplacementY(worldP.xz, worldN.y, snowParams, worldP.y);
      })();

      const vertexLiftNode = p.useEdgeTaper
        ? rawVertexLiftNode.mul(clamp(attribute(SNOW_EDGE_WEIGHT_ATTR, 'float'), 0.0, 1.0))
        : rawVertexLiftNode;

      vertexLiftVarying = varying(vertexLiftNode, 'vSubstrateSnowLift');

      if (p.useEdgeTaper) {
        const moundGradNode = Fn(() => {
          const gradLocal = attribute(SNOW_MOUND_GRAD_ATTR, 'vec3');
          const gradWorld = modelWorldMatrix.mul(vec4(gradLocal, 0.0)).xyz;
          return gradWorld.xz.mul(rawVertexLiftNode);
        })();
        moundGradVarying = varying(moundGradNode, 'vSubstrateMoundGrad');
      }

      mat.positionNode = Fn(() => {
        const basePos: any = prevPosNode ? vec3(prevPosNode) : positionLocal;
        const localUp = modelWorldMatrixInverse.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz;
        return basePos.add(localUp.mul(vertexLiftNode));
      })();
    }

    // Pass 1 (FRAGMENT): Evaluate the entire Substrate PBR slab pipeline ONCE inside a single
    // struct-returning Fn (eliminates 8x select()-branch duplication across color/roughness/metalness/emissive!).
    const baseHeightNode: any = p.heightNode ? clamp(float(p.heightNode), 0.0, 1.0) : float(0.5);
    const uVizMode = this.uVizMode;

    const fragOut: any = (Fn(() => {
      const baseSlab: SubstrateSlab = {
        albedo: prevColorNode ? vec3(prevColorNode) : vec3(materialColor),
        roughness: prevRoughNode ? float(prevRoughNode) : materialRoughness,
        metalness: prevMetalNode ? float(prevMetalNode) : materialMetalness,
        normalView: vec3(0.0, 0.0, 1.0),
        height: baseHeightNode,
        // Keep base materialEmissive out of the colorNode-reachable struct so Three.js ShadowMaterial
        // (which has no .emissive Color) never tries to bind material.emissive during shadow passes!
        emissive: vec3(0.0),
      };

      // Stage A0: Opt-in curve-parameterized concrete sidewalk slabs, control joints & curb expansion strip
      const sidewalkEval = p.sidewalkJoints
        ? evaluateSidewalkJoints(
            baseSlab,
            {
              uEnabled: this.uEnabled,
              uRoadWear: this.uRoadWear,
              uSunDir: this.uSunDir,
              uSunIntensity: this.uSunIntensity,
              uNormalLodMax: this.uDecalNormalMax,
              options: p.sidewalkJoints,
            },
            { skipNormal: true },
          )
        : { slab: baseSlab, jointMask: float(0.0) };

      // Stage A0b: Opt-in architectural masonry blending, Height-Lerped dirt, rain streaks, hairline cracks & roof patina
      const buildingEval = p.buildingWeathering
        ? evaluateBuildingWeathering(
            sidewalkEval.slab,
            {
              uEnabled: this.uEnabled,
              uNormalLodMax: this.uDecalNormalMax,
              options: p.buildingWeathering,
            },
            { skipNormal: true },
          )
        : { slab: sidewalkEval.slab, weatheringMask: float(0.0) };

      // Stage A: Road Variability & Wear (aggregate patching, tire tracks, tar cracks)
      const wearEval =
        p.roadWearWeight > 0
          ? evaluateRoadWear(
              buildingEval.slab,
              {
                uRoadWear: this.uRoadWear,
                uEnabled: this.uEnabled,
                materialWearWeight: p.roadWearWeight,
                field: this.surfaceField,
              },
              { skipNormal: true },
            )
          : { slab: buildingEval.slab, wearMask: float(0.0) };

      // Stage A2: Projected PBR Decals (O(1) 64×64 spatial grid + POM relief + distance LODs!)
      const decalEval = evaluateProjectedDecals(
        wearEval.slab,
        {
          decals: this.decals,
          field: this.surfaceField,
          uRoadWear: this.uRoadWear,
          uEnabled: this.uEnabled,
          uSunDir: this.uSunDir,
          uSunIntensity: this.uSunIntensity,
          uDecalReliefMax: this.uDecalReliefMax,
          uDecalNormalMax: this.uDecalNormalMax,
          uDecalCullMax: this.uDecalCullMax,
          receiveDecals: p.receiveDecals,
        },
        { skipNormal: true },
      );

      // Stage A3: Post-Decal Road Grime, Gutter Silt & Dirty Asphalt Over-Layer (unifies lines into worn street!)
      const postGrimeEval =
        p.roadWearWeight > 0
          ? evaluatePostDecalRoadGrime(decalEval.slab, {
              uRoadWear: this.uRoadWear,
              uEnabled: this.uEnabled,
              materialWearWeight: p.roadWearWeight,
              field: this.surfaceField,
            })
          : { slab: decalEval.slab, grimeMask: float(0.0) };

      // Stage B: Rain Wetness & Height-Lerped Standing Puddles (with distance-gated ripples!)
      const wetEval = evaluateWetnessAndPuddles(
        postGrimeEval.slab,
        {
          uWetness: this.uWetness,
          uRainIntensity: this.uRainIntensity,
          uPuddleAmount: this.uPuddleAmount,
          uTime: this.uTime,
          uEnabled: this.uEnabled,
          porosity: p.porosity,
          allowPuddles: p.allowPuddles,
          respectShelter: p.respectShelter,
          field: this.surfaceField,
          uRippleMaxDist: this.uRippleMax,
        },
        { skipNormal: true },
      );

      // Stage C: Snow Accumulation, Plowed Berms & Crystal Sparkle
      const snowEval = evaluateSnowAccumulation(
        wetEval.slab,
        snowParams,
        vertexLiftVarying,
        moundGradVarying,
        { skipNormal: true },
      );

      const outColor = vec3(snowEval.slab.albedo).toVar();
      const outRough = float(snowEval.slab.roughness).toVar();
      const outMetal = float(snowEval.slab.metalness).toVar();
      const outEmissive = vec3(snowEval.slab.emissive ?? vec3(0.0)).toVar();

      // Debug visualization overrides only execute when a diagnostic viz mode is active!
      If(uVizMode.greaterThan(float(0.5)), () => {
        If(uVizMode.lessThan(float(1.5)), () => {
          outColor.assign(
            mix(vec3(0.08, 0.1, 0.14), vec3(0.85, 0.96, 1.0), snowEval.snowMask).add(
              vec3(0.28, 0.12, 0.0).mul(snowEval.bermMask),
            ),
          );
        })
          .ElseIf(uVizMode.lessThan(float(2.5)), () => {
            const dispSample =
              vertexLiftVarying ?? evaluateSnowDisplacementY(positionWorld.xz, normalWorldGeometry.y, snowParams);
            const dispNorm = clamp(dispSample.mul(3.5), 0.0, 1.0);
            outColor.assign(mix(vec3(0.06, 0.08, 0.16), vec3(0.18, 0.96, 0.72), dispNorm));
          })
          .ElseIf(uVizMode.lessThan(float(3.5)), () => {
            outColor.assign(
              mix(
                vec3(0.08, 0.09, 0.11),
                mix(vec3(0.12, 0.38, 0.75), vec3(0.25, 0.92, 1.0), wetEval.puddleMask),
                wetEval.wetMask,
              ),
            );
          })
          .ElseIf(uVizMode.lessThan(float(4.5)), () => {
            outColor.assign(
              mix(
                vec3(0.1, 0.1, 0.12),
                vec3(0.96, 0.56, 0.18),
                clamp(wearEval.wearMask.add(postGrimeEval.grimeMask.mul(0.55)), 0.0, 1.0),
              ),
            );
          })
          .Else(() => {
            outColor.assign(mix(vec3(0.08, 0.09, 0.12), vec3(0.95, 0.32, 0.82), decalEval.decalMask));
          });
        outRough.assign(float(0.85));
        outMetal.assign(float(0.0));
        outEmissive.assign(vec3(0.0));
      });

      return SubstrateFragOutStruct(outColor, vec2(outRough, outMetal), outEmissive);
    })() as any).toVar('substrateFragOut');

    // Pass 2 (NORMAL): Clean normal-only chain with distance LODs & zero Pass-1 albedo/decal-surface leakage!
    const normalChain = Fn(() => {
      let nView: any = prevNormalNode ? normalize(vec3(prevNormalNode)) : materialNormal;
      if (p.sidewalkJoints) {
        nView = evaluateSidewalkJointsNormalView(nView, {
          uEnabled: this.uEnabled,
          uRoadWear: this.uRoadWear,
          uNormalLodMax: this.uDecalNormalMax,
          options: p.sidewalkJoints,
        });
      }
      if (p.buildingWeathering) {
        nView = evaluateBuildingWeatheringNormalView(nView, {
          uEnabled: this.uEnabled,
          uNormalLodMax: this.uDecalNormalMax,
          options: p.buildingWeathering,
        });
      }
      if (p.roadWearWeight > 0) {
        nView = evaluateRoadWearNormalView(nView, {
          uRoadWear: this.uRoadWear,
          uEnabled: this.uEnabled,
          materialWearWeight: p.roadWearWeight,
          field: this.surfaceField,
          uNormalLodMax: this.uDecalNormalMax,
        });
      }
      if (p.receiveDecals) {
        nView = evaluateDecalNormalView(nView, {
          decals: this.decals,
          field: this.surfaceField,
          uRoadWear: this.uRoadWear,
          uEnabled: this.uEnabled,
          uSunDir: this.uSunDir,
          uSunIntensity: this.uSunIntensity,
          uDecalReliefMax: this.uDecalReliefMax,
          uDecalNormalMax: this.uDecalNormalMax,
          uDecalCullMax: this.uDecalCullMax,
          receiveDecals: p.receiveDecals,
        });
      }
      if (p.allowPuddles) {
        nView = evaluateWetnessNormalView(nView, baseHeightNode, {
          uWetness: this.uWetness,
          uRainIntensity: this.uRainIntensity,
          uPuddleAmount: this.uPuddleAmount,
          uTime: this.uTime,
          uEnabled: this.uEnabled,
          porosity: p.porosity,
          allowPuddles: p.allowPuddles,
          respectShelter: p.respectShelter,
          field: this.surfaceField,
          uRippleMaxDist: this.uRippleMax,
        });
      }
      nView = evaluateSnowNormalView(nView, baseHeightNode, snowParams, vertexLiftVarying, moundGradVarying);
      return nView;
    })();

    const fragColor: any = fragOut.get('color');
    const fragRm: any = fragOut.get('rm');
    const baseEmissive: any = prevEmissiveNode ? vec3(prevEmissiveNode) : materialEmissive;
    const preserveMapAlpha = !prevColorNode && Boolean(mat.map) && (mat.alphaTest > 0 || mat.transparent);
    mat.colorNode = preserveMapAlpha ? vec4(fragColor, (materialColor as any).a) : vec4(fragColor, float(1.0));
    mat.roughnessNode = fragRm.x;
    mat.metalnessNode = fragRm.y;
    mat.normalNode = normalChain;
    mat.emissiveNode = fragOut.get('emissive').add(baseEmissive);
  }

  /**
   * Returns a `customizeMaterial(mat, ctx)` callback that plugs directly into
   * `WebniteMaterialOptions` so Webnite props, trees, fences, and vehicles automatically
   * receive WebSubstrate rain wetness and 3D snow accumulation!
   */
  createWebniteCustomizer(
    profile: SubstrateMaterialProfile = { preset: 'metal_prop' },
    chain?: (mat: MeshStandardNodeMaterial | MeshPhysicalNodeMaterial, ctx: any) => void,
  ): (mat: MeshStandardNodeMaterial | MeshPhysicalNodeMaterial, ctx: any) => void {
    return (mat, ctx) => {
      if (chain) {
        chain(mat, ctx);
      }
      // Note: Webnite's vertex stage owns instanced cluster matrix transforms in `positionNode`,
      // so Webnite meshes apply fragment-stage wetness + analytical snow drift relief & frost cleanly!
      this.enhanceMaterial(mat, {
        ...profile,
        allowSnowDisplacement: false,
      });
    };
  }

  dispose(): void {
    this.surfaceField.dispose();
    this.snowEnvelope.dispose();
    this.decals.dispose();
    this.snowFallbackWhite.dispose();
    this.snowFallbackNormal.dispose();
    this.snowFallbackRough.dispose();
    this.snowFallbackHeight.dispose();
  }
}

function makeSnowFallbackTex(rgba: [number, number, number, number], srgb: boolean): THREE.DataTexture {
  const tex = new THREE.DataTexture(new Uint8Array(rgba), 1, 1, THREE.RGBAFormat);
  tex.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  // Match mipmapped 4K/KTX2 filter mode so swapping fallback -> 512px -> 4K/KTX2 never invalidates pipeline cache!
  tex.minFilter = THREE.LinearMipmapLinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = true;
  tex.needsUpdate = true;
  return tex;
}

function clampNum(x: number, lo: number, hi: number): number {
  if (!Number.isFinite(x)) return lo;
  return x < lo ? lo : x > hi ? hi : x;
}
