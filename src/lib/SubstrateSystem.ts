import * as THREE from 'three';
import { MeshPhysicalNodeMaterial, MeshStandardNodeMaterial } from 'three/webgpu';
import {
  Fn,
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
  select,
  uniform,
  vec3,
  vec4,
} from 'three/tsl';
import type { SubstrateSlab } from './core/operators';
import {
  WorldSurfaceField,
  type WorldSurfaceFieldOptions,
} from './fields/WorldSurfaceField';
import { evaluateRoadWear } from './modifiers/roadWear';
import { SNOW_EDGE_WEIGHT_ATTR } from './geometry/snowMound';
import {
  evaluateSnowAccumulation,
  evaluateSnowDisplacementY,
  type SnowParams,
} from './modifiers/snow';
import { evaluateWetnessAndPuddles } from './modifiers/wetness';

export type SubstrateVizMode =
  | 'final'
  | 'snow_mask'
  | 'snow_displacement'
  | 'wetness_puddles'
  | 'road_wear';

const VIZ_MODE_INDEX: Readonly<Record<SubstrateVizMode, number>> = {
  final: 0,
  snow_mask: 1,
  snow_displacement: 2,
  wetness_puddles: 3,
  road_wear: 4,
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
  /**
   * Multiply 3D vertex snow displacement by the per-vertex `aSnowEdgeWeight` attribute generated
   * by `applySnowEdgeTaper(geometry)` so snow tapers smoothly to 0 at every roof/curb/box edge
   * and forms watertight 3D mounds with zero floating seams!
   */
  readonly useEdgeTaper?: boolean;
  /** Optional TSL node providing normalized surface micro-height [0, 1] (defaults to 0.5). */
  readonly heightNode?: any;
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

export interface SubstrateSystemOptions {
  /** Optional bounds/resolution for the built-in WorldSurfaceField (plowed lanes, tire tracks, puddle basins, shelter). */
  readonly field?: WorldSurfaceFieldOptions;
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
  readonly useEdgeTaper: boolean;
  readonly heightNode?: any;
}

const PRESET_DEFAULTS: Readonly<Record<SubstrateSurfacePreset, ResolvedMaterialProfile>> = {
  asphalt_road: {
    porosity: 0.88,
    allowPuddles: true,
    roadWearWeight: 1.0,
    snowWeight: 1.0,
    snowSlopeThreshold: 0.55,
    allowSnowDisplacement: true,
    snowDisplacementScale: 0.85,
    respectPlowedLanes: true,
    useEdgeTaper: false,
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
    useEdgeTaper: false,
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
    useEdgeTaper: false,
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
    useEdgeTaper: false,
  },
  terrain_turf: {
    porosity: 0.6,
    allowPuddles: false,
    roadWearWeight: 0.0,
    snowWeight: 1.0,
    snowSlopeThreshold: 0.42,
    allowSnowDisplacement: true,
    snowDisplacementScale: 1.25,
    respectPlowedLanes: true,
    useEdgeTaper: false,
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
    useEdgeTaper: false,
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
    useEdgeTaper: false,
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
    useEdgeTaper: false,
  },
};

export function resolveSubstrateProfile(profile: SubstrateMaterialProfile = {}): ResolvedMaterialProfile {
  const base = PRESET_DEFAULTS[profile.preset ?? 'custom'];
  return {
    porosity: profile.porosity ?? base.porosity,
    allowPuddles: profile.allowPuddles ?? base.allowPuddles,
    roadWearWeight: profile.roadWearWeight ?? base.roadWearWeight,
    snowWeight: profile.snowWeight ?? base.snowWeight,
    snowSlopeThreshold: profile.snowSlopeThreshold ?? base.snowSlopeThreshold,
    allowSnowDisplacement: profile.allowSnowDisplacement ?? base.allowSnowDisplacement,
    snowDisplacementScale: profile.snowDisplacementScale ?? base.snowDisplacementScale,
    respectPlowedLanes: profile.respectPlowedLanes ?? base.respectPlowedLanes,
    useEdgeTaper: profile.useEdgeTaper ?? base.useEdgeTaper,
    heightNode: profile.heightNode,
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

  private enabled: boolean;
  private vizMode: SubstrateVizMode = 'final';
  private state: SubstrateWeatherState;
  private enhancedMaterialCount = 0;

  constructor(opts: SubstrateSystemOptions = {}) {
    this.surfaceField = new WorldSurfaceField(opts.field);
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
    this.syncUniforms();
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
      field: this.surfaceField,
    };

    // 1. Vertex-stage 3D Snow Accumulation Deformation (puffs snow drifts & plowed snow berms
    // along true world +Y regardless of mesh rotation or non-uniform scale, tapering smoothly
    // to 0 at every boundary/roof/curb edge when `useEdgeTaper: true`!)
    if (p.allowSnowDisplacement && p.snowDisplacementScale > 0 && p.snowWeight > 0) {
      mat.positionNode = Fn(() => {
        const basePos: any = prevPosNode ? vec3(prevPosNode) : positionLocal;
        const worldP = modelWorldMatrix.mul(vec4(basePos, 1.0)).xyz;
        const worldN = normalize(modelWorldMatrix.mul(vec4(normalLocal, 0.0)).xyz);
        let liftY = evaluateSnowDisplacementY(worldP.xz, worldN.y, snowParams);
        if (p.useEdgeTaper) {
          const edgeW = clamp(attribute(SNOW_EDGE_WEIGHT_ATTR, 'float'), 0.0, 1.0);
          liftY = liftY.mul(edgeW);
        }
        const localUp = modelWorldMatrixInverse.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz;
        return basePos.add(localUp.mul(liftY));
      })();
    }

    // Evaluate shared Substrate slab graph once so Three.js TSL CSE-deduplicates all noise &
    // surface-field lookups across albedo, roughness, metalness, normal & emissive outputs!
    // Using materialColor/materialRoughness/materialMetalness/materialNormal/materialEmissive
    // automatically preserves existing PBR texture maps (map, normalMap, roughnessMap, etc.)
    // and live runtime property updates!
    const baseSlab: SubstrateSlab = {
      albedo: prevColorNode ? vec3(prevColorNode) : vec3(materialColor),
      roughness: prevRoughNode ? float(prevRoughNode) : materialRoughness,
      metalness: prevMetalNode ? float(prevMetalNode) : materialMetalness,
      normalView: prevNormalNode ? normalize(vec3(prevNormalNode)) : materialNormal,
      height: p.heightNode ? clamp(float(p.heightNode), 0.0, 1.0) : float(0.5),
      emissive: prevEmissiveNode ? vec3(prevEmissiveNode) : materialEmissive,
    };

    // Stage A: Road Variability & Wear (aggregate patching, tire tracks, tar cracks)
    const wearEval =
      p.roadWearWeight > 0
        ? evaluateRoadWear(baseSlab, {
            uRoadWear: this.uRoadWear,
            uEnabled: this.uEnabled,
            materialWearWeight: p.roadWearWeight,
            field: this.surfaceField,
          })
        : { slab: baseSlab, wearMask: float(0.0) };

    // Stage B: Rain Wetness (porosity darkening) & Height-Lerped Standing Puddles with Ripples
    const wetEval = evaluateWetnessAndPuddles(wearEval.slab, {
      uWetness: this.uWetness,
      uRainIntensity: this.uRainIntensity,
      uPuddleAmount: this.uPuddleAmount,
      uTime: this.uTime,
      uEnabled: this.uEnabled,
      porosity: p.porosity,
      allowPuddles: p.allowPuddles,
      field: this.surfaceField,
    });

    // Stage C: Snow Accumulation, Plowed Road Berms, Drift Relief Normals & Crystal Sparkle
    const snowEval = evaluateSnowAccumulation(wetEval.slab, snowParams);
    const uVizMode = this.uVizMode;

    const vizSnow = mix(vec3(0.08, 0.1, 0.14), vec3(0.85, 0.96, 1.0), snowEval.snowMask).add(
      vec3(0.28, 0.12, 0.0).mul(snowEval.bermMask),
    );
    const dispNorm = clamp(
      evaluateSnowDisplacementY(positionWorld.xz, normalWorldGeometry.y, snowParams).mul(3.5),
      0.0,
      1.0,
    );
    const vizDisp = mix(vec3(0.06, 0.08, 0.16), vec3(0.18, 0.96, 0.72), dispNorm);
    const vizWet = mix(
      vec3(0.08, 0.09, 0.11),
      mix(vec3(0.12, 0.38, 0.75), vec3(0.25, 0.92, 1.0), wetEval.puddleMask),
      wetEval.wetMask,
    );
    const vizWear = mix(vec3(0.1, 0.1, 0.12), vec3(0.96, 0.56, 0.18), wearEval.wearMask);

    let finalColor: any = snowEval.slab.albedo;
    finalColor = select(uVizMode.greaterThan(0.5).and(uVizMode.lessThan(1.5)), vizSnow, finalColor);
    finalColor = select(uVizMode.greaterThan(1.5).and(uVizMode.lessThan(2.5)), vizDisp, finalColor);
    finalColor = select(uVizMode.greaterThan(2.5).and(uVizMode.lessThan(3.5)), vizWet, finalColor);
    finalColor = select(uVizMode.greaterThan(3.5), vizWear, finalColor);

    const preserveMapAlpha = !prevColorNode && Boolean(mat.map) && (mat.alphaTest > 0 || mat.transparent);
    mat.colorNode = preserveMapAlpha ? vec4(finalColor, (materialColor as any).a) : finalColor;
    mat.roughnessNode = select(uVizMode.greaterThan(0.5), float(0.85), snowEval.slab.roughness);
    mat.metalnessNode = select(uVizMode.greaterThan(0.5), float(0.0), snowEval.slab.metalness);
    mat.normalNode = snowEval.slab.normalView;
    mat.emissiveNode = select(uVizMode.greaterThan(0.5), vec3(0.0), snowEval.slab.emissive ?? vec3(0.0));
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
  }
}

function clampNum(x: number, lo: number, hi: number): number {
  if (!Number.isFinite(x)) return lo;
  return x < lo ? lo : x > hi ? hi : x;
}
