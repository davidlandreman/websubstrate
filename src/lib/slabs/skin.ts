import * as THREE from 'three';
import { MeshPhysicalNodeMaterial, PhysicalLightingModel } from 'three/webgpu';
import {
  F_Schlick,
  attribute,
  clamp,
  clearcoat,
  clearcoatNormalView,
  cross,
  dFdx,
  dFdy,
  diffuseColor,
  dot,
  float,
  instanceColor,
  max,
  mix,
  normalView,
  normalize,
  positionView,
  positionViewDirection,
  property,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateFbm3, substrateValueNoise } from '../core/noise';

/**
 * Optional vertex attribute name (`vec4`) providing anatomical skin masks:
 *  - `x`: lip vermilion mask `[0..1]`
 *  - `y`: blush / hemoglobin vascularity mask `[0..1]`
 *  - `z`: subsurface thin-region thickness `[0..1]` (ears, nostrils, eyelids, lips)
 *  - `w`: sebum / T-zone oiliness mask `[0..1]` (forehead, nose bridge, chin)
 */
export const SKIN_MASK_ATTR = 'aSkinMask';

export interface FaceUvBounds {
  readonly uMin: number;
  readonly uMax: number;
  readonly vMin: number;
  readonly vMax: number;
}

export const HM08_FACE_UV_BOUNDS: FaceUvBounds = {
  uMin: 0.64,
  uMax: 1.0,
  vMin: 0.18,
  vMax: 0.84,
};

export interface SubstrateSkinParams {
  /** Linear or sRGB hex/THREE.Color base skin albedo. */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Warm hemoglobin subsurface transmission tint (default `#c83622`). */
  readonly subsurfaceColor?: THREE.ColorRepresentation;
  /** Lip vermilion color override (default derived from baseColor + warm rose). */
  readonly lipColor?: THREE.ColorRepresentation;
  /** Subsurface diffusion & backlit transmission strength in `[0..1]` (default `0.65`). */
  readonly subsurfaceStrength?: number;
  /** Base microfacet skin roughness in `[0.25..0.85]` (default `0.46`). */
  readonly roughness?: number;
  /** Second-lobe sebum/oil specular intensity in `[0..1]` (default `0.45`). */
  readonly oiliness?: number;
  /** Micro-pore normal relief strength in `[0..1]` (default `0.55`). */
  readonly poreStrength?: number;
  /** Procedural fallback pore scale when no pore tile maps are supplied (default `120`). */
  readonly poreScale?: number;
  /** Anatomical vascular redness strength (nose, cheeks, ears, chin) in `[0..1]` (default `0.38`). */
  readonly redness?: number;
  /** Sparse cheek/nose freckle density in `[0..1]` (default `0.0`). */
  readonly freckles?: number;
  /** Sculpted age wrinkle relief & roughness depth in `[0..1]` (default `0.0`). */
  readonly ageWrinkles?: number;
  /** Photorealistic (0) to Stylized/Cartoon (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** Whether the mesh provides `aSkinMask` (`vec4`) attribute (default `false`). */
  readonly useSkinMaskAttribute?: boolean;
  /** Whether the mesh provides vertex `color` attribute for fallback AO (default `false`). */
  readonly useVertexColor?: boolean;
  /** Optional fallback UV-space lip vermilion mask texture (full-body UV). */
  readonly lipMaskMap?: THREE.Texture;
  /** Optional fallback UV-space subsurface thickness map (full-body UV). */
  readonly sssMap?: THREE.Texture;
  /** Dedicated Face UV bounds remapping head UVs into `[0..1]^2` (default `HM08_FACE_UV_BOUNDS`). */
  readonly faceUvBounds?: FaceUvBounds;
  /** Strict <6mm high-pass photographic dermal mottling map on dedicated Face UV (`0.5` neutral). */
  readonly faceAlbedoMottleMap?: THREE.Texture;
  /**
   * Dedicated Face UV packed ORM+SSS map:
   * - `R`: anatomical base roughness target (tighter on nose bridge/lower lip, broader on cheeks)
   * - `G`: geometric + anatomical cavity AO (applied STRICTLY to ambient `aoNode` and specular!)
   * - `B`: anatomical thickness map (ears, nostrils, lips, eyelids -> light-driven transmission)
   * - `A`: feathered lip vermilion mask
   */
  readonly faceOrmSssMap?: THREE.Texture;
  /**
   * Dedicated Face UV regional pore & hue-zone control map:
   * - `R`: butterfly circular pore region (nose, inner cheeks, chin)
   * - `G`: fine linear/anisotropic grain region (forehead, eyelids, lips)
   * - `B`: warm-forehead (>0.5) vs cool eye-sockets/jaw (<0.5) hue shift
   * - `A`: vascular redness zone (nose, cheeks, ears, chin)
   */
  readonly faceRegionsMap?: THREE.Texture;
  /**
   * Dedicated 4K Face UV true height-derived sculpted wrinkle map (ZERO Sobel-of-photo):
   * - `R, G`: exact tangent-space crease normal
   * - `B`: crease cavity AO (attenuates specular & ambient ONLY, never darkens diffuse albedo!)
   * - `A`: crease roughness increase
   */
  readonly faceWrinkleMap?: THREE.Texture;
  /** Seamlessly tileable true-height micro-dermis tile (`RG`=normal, `B`=cavity, `A`=roughness) for cheeks/jaw/neck. */
  readonly poreTileDermisMap?: THREE.Texture;
  /** Seamlessly tileable true-height irregular circular pore tile for nose & inner cheeks. */
  readonly poreTileButterflyMap?: THREE.Texture;
  /** Seamlessly tileable true-height fine stretched grain tile for forehead, eyelids & lips. */
  readonly poreTileLinearMap?: THREE.Texture;
  /** Legacy single detail map aliases (kept optional for backwards compatibility). */
  readonly albedoDetailMap?: THREE.Texture;
  readonly normalDetailMap?: THREE.Texture;
  readonly ormSssMap?: THREE.Texture;
  readonly poreTileMap?: THREE.Texture;
  readonly wrinkleAgeMap?: THREE.Texture;
  /**
   * When `true`, encodes per-pixel skin scatter weight in `output.a` AND splits pure diffuse vs
   * pure dual-lobe specular whenever the active render pass declares a `specularOut` MRT target
   * (e.g., `weblumen`'s `ScreenSpaceSSSPipeline`), so Separable SSSSS blurs diffuse lighting ONLY!
   */
  readonly enableSssMrtOutput?: boolean;
  /** Shader complexity tier: `'hero'` (LOD 0 full 4K/pores/SSSSS) or `'near'` (LOD 1 lightweight). */
  readonly qualityTier?: 'hero' | 'near';
  /** Multiply base albedo by Three.js `InstancedMesh` per-instance color (default `false`). */
  readonly enableInstancing?: boolean;
  /** Primary key light world-space direction (kept for API compatibility). */
  readonly keyLightDir?: readonly [number, number, number];
}

export interface SubstrateSkinMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uBaseColor: any;
    readonly uSubsurfaceColor: any;
    readonly uLipColor: any;
    readonly uSubsurfaceStrength: any;
    readonly uRoughness: any;
    readonly uOiliness: any;
    readonly uPoreStrength: any;
    readonly uPoreScale: any;
    readonly uRedness: any;
    readonly uFreckles: any;
    readonly uAgeWrinkles: any;
    readonly uStylized: any;
    readonly uKeyLightDir: any;
  };
  setParams(patch: Partial<SubstrateSkinParams>): void;
  setKeyLightDirection(dir: THREE.Vector3): void;
  dispose(): void;
}

/**
 * Custom Three.js WebGPU Skin Lighting Model:
 *  1. True light-driven Barre-Brisebois backlit transmission through anatomical thickness (ears, nostrils, lips)
 *     evaluated dynamically per scene light (ZERO emissive glow, ZERO fake wrapped diffuse!).
 *  2. Exact diffuse-vs-specular separation into `builder.context.sssSpecular` whenever a `specularOut`
 *     MRT target is active, so post-processing Separable SSSSS diffuses ONLY diffuse light while
 *     keeping dual-lobe specular highlights and micro-pores 100% razor-sharp!
 */
class SubstrateSkinLightingModel extends PhysicalLightingModel {
  private readonly thicknessNode: any;
  private readonly sssColorNode: any;
  private readonly sssStrengthNode: any;
  private readonly enableDiffuseSplit: boolean;

  constructor(
    clearcoatEnabled: boolean,
    sheenEnabled: boolean,
    thicknessNode: any,
    sssColorNode: any,
    sssStrengthNode: any,
    enableDiffuseSplit: boolean,
  ) {
    super(clearcoatEnabled, sheenEnabled, false, false, false, false, false, false);
    this.thicknessNode = thicknessNode;
    this.sssColorNode = sssColorNode;
    this.sssStrengthNode = sssStrengthNode;
    this.enableDiffuseSplit = enableDiffuseSplit;
  }

  public override direct(input: any, builder: any): void {
    const { lightDirection, lightColor, reflectedLight } = input;
    // Light-driven thin-tissue backlit transmission (ears, nose wings, lips) — zero emissive hack!
    const scatteringHalf = lightDirection.add(normalView.mul(float(0.32))).normalize();
    const backDot = positionViewDirection
      .dot(scatteringHalf.negate())
      .saturate()
      .pow(float(3.4));
    const transTint = this.sssColorNode.mul(diffuseColor.rgb.mul(0.85).add(vec3(0.06)));
    reflectedLight.directDiffuse.addAssign(
      transTint
        .mul(backDot)
        .mul(this.thicknessNode)
        .mul(this.sssStrengthNode)
        .mul(float(0.65))
        .mul(lightColor),
    );

    super.direct(input, builder);
  }

  public override finish(builder: any): void {
    super.finish(builder);

    if (!this.enableDiffuseSplit) return;
    const activeMrt = builder?.renderer?.getMRT?.();
    const hasSpecMrt = activeMrt?.outputNodes?.specularOut !== undefined;
    if (!hasSpecMrt) return;

    const { reflectedLight, outgoingLight } = builder.context;
    // Snapshot full lit radiance BEFORE mutating `outgoingLight` to diffuse-only,
    // otherwise a lazy TSL subtraction would evaluate `pureDiffuse - pureDiffuse = 0`!
    const fullRadiance: any = outgoingLight.toVar('skinFullRadiance');
    let pureDiffuse: any = reflectedLight.directDiffuse.add(reflectedLight.indirectDiffuse);
    if (this.clearcoat === true) {
      const dotNVcc: any = clearcoatNormalView.dot(positionViewDirection).clamp();
      const Fcc: any = F_Schlick({
        dotVH: dotNVcc,
        f0: vec3(0.04),
        f90: float(1.0),
      });
      pureDiffuse = pureDiffuse.mul((clearcoat as any).mul(Fcc).oneMinus());
    }
    const diffVar: any = max(pureDiffuse, vec3(0.0)).toVar('skinPureDiffuse');
    const specProp: any = property('vec3', 'sssSpecularOut');
    specProp.assign(max(fullRadiance.sub(diffVar), vec3(0.0)));
    outgoingLight.assign(diffVar);
    // Store directly on this shader build's `builder` (survives LightsNode child-context pop before MRT output!)
    builder.__sssSpecularProp = specProp;
  }
}

class SubstrateSkinNodeMaterial extends MeshPhysicalNodeMaterial {
  private readonly _skinThicknessNode: any;
  private readonly _skinSssColorNode: any;
  private readonly _skinSssStrengthNode: any;
  private readonly _enableDiffuseSplit: boolean;

  constructor(
    params: THREE.MeshPhysicalMaterialParameters,
    thicknessNode: any,
    sssColorNode: any,
    sssStrengthNode: any,
    enableDiffuseSplit: boolean,
  ) {
    super(params);
    this._skinThicknessNode = thicknessNode;
    this._skinSssColorNode = sssColorNode;
    this._skinSssStrengthNode = sssStrengthNode;
    this._enableDiffuseSplit = enableDiffuseSplit;
  }

  public override setupLightingModel(): any {
    return new SubstrateSkinLightingModel(
      this.useClearcoat,
      this.useSheen,
      this._skinThicknessNode,
      this._skinSssColorNode,
      this._skinSssStrengthNode,
      this._enableDiffuseSplit,
    );
  }
}

/**
 * Physically-based Dual-Lobe Subsurface Scattering Skin BSDF for Three.js WebGPU (`websubstrate`).
 *
 * Implements:
 * - Dedicated 4K Face UV remapping + 3-region true height-derived pore tile blending (zero pore parallax, zero Sobel-of-photo)
 * - True Dual-Lobe GGX specular (IOR 1.4, cavity-attenuated specularIntensity ~0.95; broad ~1.28x lobe on forehead/cheeks
 *   + tight ~0.72x sebum lobe on nose bridge/lower lip) with normal-derivative Specular Anti-Aliasing
 * - Clean high-pass albedo (<6mm mottling only), low-frequency anatomical hue zones, zero age darkening on albedo,
 *   and cavity AO strictly on ambient (`aoNode`) and specular
 * - Single scattering model: pure diffuse + light-driven backlit transmission split cleanly for millimeter-scaled
 *   Separable Screen-Space SSS while un-blurred dual-lobe specular composites razor-sharp on top
 */
export function createSubstrateSkinMaterial(
  options: SubstrateSkinParams = {},
): SubstrateSkinMaterialHandle {
  const isNearTier = options.qualityTier === 'near';
  const baseCol = new THREE.Color(options.baseColor ?? '#d69d7c');
  const sssCol = new THREE.Color(options.subsurfaceColor ?? '#c83622');
  const defaultLip = baseCol.clone().lerp(new THREE.Color('#a84b4f'), 0.52);
  const lipCol = options.lipColor !== undefined ? new THREE.Color(options.lipColor) : defaultLip;
  const keyDir = new THREE.Vector3(
    options.keyLightDir?.[0] ?? 0.55,
    options.keyLightDir?.[1] ?? 0.65,
    options.keyLightDir?.[2] ?? 0.52,
  ).normalize();

  const uBaseColor = uniform(baseCol);
  const uSubsurfaceColor = uniform(sssCol);
  const uLipColor = uniform(lipCol);
  const uSubsurfaceStrength = uniform(options.subsurfaceStrength ?? 0.65);
  const uRoughness = uniform(options.roughness ?? 0.46);
  const uOiliness = uniform(options.oiliness ?? 0.45);
  const uPoreStrength = uniform(options.poreStrength ?? 0.55);
  const uPoreScale = uniform(options.poreScale ?? 120.0);
  const uRedness = uniform(options.redness ?? 0.38);
  const uFreckles = uniform(options.freckles ?? 0.0);
  const uAgeWrinkles = uniform(options.ageWrinkles ?? 0.0);
  const uStylized = uniform(options.stylized ?? 0.0);
  const uKeyLightDir = uniform(keyDir);

  const uvCoord = uv();
  const vtxTint: any = options.useVertexColor
    ? attribute('color', 'vec3')
    : vec3(1.0, 1.0, 1.0);
  const instTint: any = options.enableInstancing ? instanceColor : vec3(1.0, 1.0, 1.0);

  // Fast LOD 1 (`'near'`) shader path: skips 4K wrinkle, 3 pore tiles, face mottle & SSSSS MRT!
  if (isNearTier) {
    const skinMaskNear: any = options.useSkinMaskAttribute
      ? attribute(SKIN_MASK_ATTR, 'vec4')
      : vec4(0.0, 0.2, 0.35, 0.3);
    const lipM: any = clamp(skinMaskNear.x, 0.0, 1.0);
    const blushM: any = clamp(skinMaskNear.y, 0.0, 1.0);
    const nearBase: any = uBaseColor.mul(instTint);
    const blushed: any = mix(nearBase, nearBase.mul(vec3(1.06, 0.90, 0.87)), blushM.mul(uRedness).mul(0.45));
    const nearAlbedo: any = mix(blushed, uLipColor, lipM.mul(0.75)).mul(vtxTint);

    const nearMat = new MeshPhysicalNodeMaterial({
      roughness: 0.48,
      metalness: 0.0,
      ior: 1.4,
    });
    nearMat.colorNode = vec4(nearAlbedo, float(1.0));
    nearMat.roughnessNode = clamp(uRoughness.sub(lipM.mul(0.14)), 0.22, 0.85);
    nearMat.specularIntensityNode = float(0.72);

    const uniforms = {
      uBaseColor,
      uSubsurfaceColor,
      uLipColor,
      uSubsurfaceStrength,
      uRoughness,
      uOiliness,
      uPoreStrength,
      uPoreScale,
      uRedness,
      uFreckles,
      uAgeWrinkles,
      uStylized,
      uKeyLightDir,
    };
    return {
      material: nearMat,
      uniforms,
      setParams(patch: Partial<SubstrateSkinParams>) {
        if (patch.baseColor !== undefined) {
          uBaseColor.value.set(patch.baseColor);
          if (patch.lipColor === undefined) {
            uLipColor.value.copy(uBaseColor.value).lerp(new THREE.Color('#a84b4f'), 0.52);
          }
        }
        if (patch.subsurfaceColor !== undefined) uSubsurfaceColor.value.set(patch.subsurfaceColor);
        if (patch.lipColor !== undefined) uLipColor.value.set(patch.lipColor);
        if (patch.subsurfaceStrength !== undefined) uSubsurfaceStrength.value = patch.subsurfaceStrength;
        if (patch.roughness !== undefined) uRoughness.value = patch.roughness;
        if (patch.oiliness !== undefined) uOiliness.value = patch.oiliness;
        if (patch.poreStrength !== undefined) uPoreStrength.value = patch.poreStrength;
        if (patch.poreScale !== undefined) uPoreScale.value = patch.poreScale;
        if (patch.redness !== undefined) uRedness.value = patch.redness;
        if (patch.freckles !== undefined) uFreckles.value = patch.freckles;
        if (patch.ageWrinkles !== undefined) uAgeWrinkles.value = patch.ageWrinkles;
        if (patch.stylized !== undefined) uStylized.value = patch.stylized;
        if (patch.keyLightDir !== undefined) {
          uKeyLightDir.value.set(patch.keyLightDir[0], patch.keyLightDir[1], patch.keyLightDir[2]).normalize();
        }
      },
      setKeyLightDirection(dir: THREE.Vector3) {
        if (dir.lengthSq() > 1e-6) uKeyLightDir.value.copy(dir).normalize();
      },
      dispose() {
        nearMat.dispose();
      },
    };
  }

  const bounds = options.faceUvBounds ?? HM08_FACE_UV_BOUNDS;
  const invDu = 1.0 / Math.max(1e-4, bounds.uMax - bounds.uMin);
  const invDv = 1.0 / Math.max(1e-4, bounds.vMax - bounds.vMin);
  const faceUvRaw = vec2(
    uvCoord.x.sub(bounds.uMin).mul(invDu),
    uvCoord.y.sub(bounds.vMin).mul(invDv),
  );
  const faceUV = clamp(faceUvRaw, vec2(0.001), vec2(0.999));
  // Smooth mask = 1 strictly inside the dedicated Face UV island, 0 on rest of body
  const inFaceU = smoothstep(0.0, 0.02, faceUvRaw.x).mul(smoothstep(1.0, 0.98, faceUvRaw.x));
  const inFaceV = smoothstep(0.0, 0.02, faceUvRaw.y).mul(smoothstep(1.0, 0.98, faceUvRaw.y));
  const inFaceMask: any = inFaceU.mul(inFaceV);

  const skinMask: any = options.useSkinMaskAttribute
    ? attribute(SKIN_MASK_ATTR, 'vec4')
    : vec4(0.0, 0.2, 0.35, 0.3);

  const realismFactor = float(1.0).sub(uStylized);

  // Sample dedicated Face UV maps (falling back gracefully to full-body maps / attributes for procedural mode)
  const faceOrmSample: any = options.faceOrmSssMap ? texture(options.faceOrmSssMap, faceUV) : null;
  const fallbackOrmSample: any = !faceOrmSample && options.ormSssMap ? texture(options.ormSssMap, uvCoord) : null;
  const regionSample: any = options.faceRegionsMap ? texture(options.faceRegionsMap, faceUV) : null;

  // Lip vermilion mask
  let lipMask: any = clamp(skinMask.x, 0.0, 1.0);
  if (faceOrmSample) {
    lipMask = max(lipMask, clamp(faceOrmSample.a.mul(inFaceMask), 0.0, 1.0));
  } else if (fallbackOrmSample) {
    lipMask = max(lipMask, clamp(fallbackOrmSample.a, 0.0, 1.0));
  } else if (options.lipMaskMap) {
    lipMask = max(lipMask, clamp(texture(options.lipMaskMap, uvCoord).r, 0.0, 1.0));
  }

  // Subsurface thickness (drives light-driven transmission through ears, nostrils, lips, eyelids!)
  let thicknessMask: any = clamp(skinMask.z, 0.0, 1.0);
  if (faceOrmSample) {
    const bodyThick = options.sssMap ? clamp(texture(options.sssMap, uvCoord).r, 0.08, 1.0) : thicknessMask;
    thicknessMask = mix(bodyThick, clamp(faceOrmSample.b, 0.08, 1.0), inFaceMask);
  } else if (fallbackOrmSample) {
    thicknessMask = clamp(fallbackOrmSample.b, 0.08, 1.0);
  } else if (options.sssMap) {
    thicknessMask = clamp(texture(options.sssMap, uvCoord).r, 0.08, 1.0);
  }

  // Anatomical cavity AO (strictly for ambient `aoNode` + specular attenuation — NEVER darkens diffuse albedo!)
  let macroCavityAO: any = clamp(vtxTint.y, 0.35, 1.0);
  if (faceOrmSample) {
    macroCavityAO = mix(macroCavityAO, clamp(faceOrmSample.g, 0.18, 1.0), inFaceMask);
  } else if (fallbackOrmSample) {
    macroCavityAO = clamp(fallbackOrmSample.g, 0.18, 1.0);
  }

  // Anatomical base roughness target & T-zone sebum mask
  const mapRoughTarget: any = faceOrmSample
    ? mix(float(0.56), faceOrmSample.r, inFaceMask)
    : fallbackOrmSample
      ? fallbackOrmSample.r
      : float(0.54).sub(clamp(skinMask.w, 0.0, 1.0).mul(0.18));
  const tZoneOilMask: any = clamp(float(0.60).sub(mapRoughTarget).mul(3.1), 0.0, 1.0);

  // Shared orthonormal cotangent frame (T=+U, B=+V, N=normalView) from screen-space derivatives
  const nGeom: any = normalize(normalView);
  const dp1: any = dFdx(positionView);
  const dp2: any = dFdy(positionView);
  const duv1: any = dFdx(uvCoord);
  const duv2: any = dFdy(uvCoord);
  const dp2perp: any = cross(dp2, nGeom);
  const dp1perp: any = cross(nGeom, dp1);
  const tanRaw: any = dp2perp.mul(duv1.x).add(dp1perp.mul(duv2.x));
  const bitanRaw: any = dp2perp.mul(duv1.y).add(dp1perp.mul(duv2.y));
  const invTanMax: any = float(1.0).div(max(max(dot(tanRaw, tanRaw), dot(bitanRaw, bitanRaw)).sqrt(), float(1e-5)));
  const tUnit: any = tanRaw.mul(invTanMax);
  const bUnit: any = bitanRaw.mul(invTanMax);

  // --- 1. True Height-Derived Regional Pore Normals + Cavity + Roughness (NO pore parallax!) ---
  let totalNx: any = float(0.0);
  let totalNy: any = float(0.0);
  let poreCavity: any = float(1.0);
  let poreRoughDelta: any = float(0.0);

  const dermisTile = options.poreTileDermisMap ?? options.poreTileMap;
  if (dermisTile) {
    // Region weights from `faceRegionsMap`: R = butterfly circular pores, G = linear forehead/lid/lip grain
    const wButterfly: any = regionSample ? clamp(regionSample.r.mul(inFaceMask), 0.0, 1.0) : float(0.0);
    const wLinear: any = regionSample ? clamp(regionSample.g.mul(inFaceMask), 0.0, 1.0) : float(0.0);
    const wDermis: any = clamp(float(1.0).sub(wButterfly.mul(0.85)).sub(wLinear.mul(0.85)), 0.15, 1.0);
    const wSum: any = wDermis.add(wButterfly).add(wLinear);
    const nWD: any = wDermis.div(wSum);
    const nWB: any = wButterfly.div(wSum);
    const nWL: any = wLinear.div(wSum);

    // Tile UV scales calibrated to real millimeter facial scale (no parallax warping!)
    const sDermis: any = texture(dermisTile, uvCoord.mul(float(20.0)));
    const sButterfly: any = options.poreTileButterflyMap
      ? texture(options.poreTileButterflyMap, uvCoord.mul(float(28.0)))
      : sDermis;
    const sLinear: any = options.poreTileLinearMap
      ? texture(options.poreTileLinearMap, uvCoord.mul(float(24.0)))
      : sDermis;

    const bNx: any = sDermis.r.mul(nWD).add(sButterfly.r.mul(nWB)).add(sLinear.r.mul(nWL)).mul(2.0).sub(1.0);
    const bNy: any = sDermis.g.mul(nWD).add(sButterfly.g.mul(nWB)).add(sLinear.g.mul(nWL)).mul(2.0).sub(1.0);
    const bCav: any = sDermis.b.mul(nWD).add(sButterfly.b.mul(nWB)).add(sLinear.b.mul(nWL));
    const bRgh: any = sDermis.a.mul(nWD).add(sButterfly.a.mul(nWB)).add(sLinear.a.mul(nWL)).sub(0.5);

    const poreNormalAmp: any = uPoreStrength
      .mul(1.15)
      .add(0.28)
      .mul(float(1.0).add(uAgeWrinkles.mul(0.25)))
      .mul(float(1.0).sub(lipMask.mul(0.70)))
      .mul(realismFactor);
    totalNx = totalNx.add(bNx.mul(poreNormalAmp));
    totalNy = totalNy.add(bNy.mul(poreNormalAmp));

    // Pore cavity attenuates specular & ambient ONLY (never darkens diffuse albedo!)
    poreCavity = mix(float(1.0), clamp(bCav, 0.38, 1.0), clamp(uPoreStrength.mul(0.95).add(0.25), 0.0, 1.0).mul(realismFactor));
    poreRoughDelta = bRgh.mul(0.26).mul(uPoreStrength.mul(0.85).add(0.25)).mul(realismFactor);
  } else {
    // Procedural fallback when no tile textures are bound (unit tests / pure procedural mode)
    const poreUV = uvCoord.mul(uPoreScale);
    const eps = float(0.28);
    const p0 = substrateValueNoise(poreUV);
    const px = substrateValueNoise(poreUV.add(vec2(eps, 0.0)));
    const py = substrateValueNoise(poreUV.add(vec2(0.0, eps)));
    const pAmp = uPoreStrength.mul(realismFactor).mul(0.06);
    totalNx = totalNx.sub(px.sub(p0).mul(pAmp));
    totalNy = totalNy.sub(py.sub(p0).mul(pAmp));
    poreRoughDelta = p0.sub(0.5).mul(0.05).mul(realismFactor);
  }

  // --- 2. Dedicated 4K True Height-Derived Sculpted Wrinkle Normals + Cavity + Roughness ---
  // Strictly affects relief, specular/ambient cavity, and roughness — NEVER darkens diffuse albedo!
  let wrinkleCavity: any = float(1.0);
  let wrinkleRoughAdd: any = float(0.0);
  if (options.faceWrinkleMap) {
    const wrkSample: any = texture(options.faceWrinkleMap, faceUV);
    const wNx: any = wrkSample.r.mul(2.0).sub(1.0);
    const wNy: any = wrkSample.g.mul(2.0).sub(1.0);
    // Keep vertical lip creases active at all ages; scale facial age furrows live by uAgeWrinkles
    const facialAgeWeight: any = clamp(uAgeWrinkles.mul(1.35), 0.0, 1.35);
    const wrinkleAmp: any = mix(facialAgeWeight, float(0.85), lipMask).mul(inFaceMask).mul(realismFactor);

    totalNx = totalNx.add(wNx.mul(wrinkleAmp.mul(1.15)));
    totalNy = totalNy.add(wNy.mul(wrinkleAmp.mul(1.15)));
    wrinkleCavity = mix(float(1.0), clamp(wrkSample.b, 0.35, 1.0), clamp(wrinkleAmp, 0.0, 1.0));
    wrinkleRoughAdd = wrkSample.a.mul(0.16).mul(clamp(wrinkleAmp, 0.0, 1.0));
  }

  const perturbedNormal: any = normalize(nGeom.add(tUnit.mul(totalNx)).add(bUnit.mul(totalNy)));

  // --- 3. Specular Anti-Aliasing (Tokuyoshi & Kaplanyan Normal-Derivative Variance AA) ---
  // Automatically broadens specular lobes when pores/wrinkles become sub-pixel at distance!
  const nDx: any = dFdx(perturbedNormal);
  const nDy: any = dFdy(perturbedNormal);
  const normalVariance: any = dot(nDx, nDx).add(dot(nDy, nDy));
  const specAA: any = clamp(normalVariance.mul(0.55), 0.0, 0.24);

  // --- 4. Clean Albedo (Strict <6mm High-Pass Mottling + Clean Low-Freq Hue Zones, ZERO Baked Shading!) ---
  const baseColVec: any = uBaseColor;
  const sssColVec: any = uSubsurfaceColor;
  const lipColVec: any = uLipColor;

  // Low-frequency anatomical hue zones (driven cleanly by blush/redness term & facial regions):
  //  - Redder: nose, cheeks, ears, chin
  //  - Yellower: forehead
  //  - Cooler: eye sockets & jaw
  const redZone: any = regionSample
    ? mix(clamp(skinMask.y, 0.0, 1.0), regionSample.a, inFaceMask)
    : clamp(skinMask.y, 0.0, 1.0);
  const hueZone: any = regionSample ? mix(float(0.5), regionSample.b, inFaceMask) : float(0.5);

  const warmForeheadAmt: any = clamp(hueZone.sub(0.5).mul(2.0), 0.0, 1.0).mul(realismFactor);
  const coolSocketJawAmt: any = clamp(float(0.5).sub(hueZone).mul(2.0), 0.0, 1.0).mul(realismFactor);

  let skinAlbedo: any = baseColVec;
  // Subtle yellower/warmer forehead + subtly cooler eye sockets & jaw
  skinAlbedo = mix(skinAlbedo, baseColVec.mul(vec3(1.03, 1.025, 0.93)), warmForeheadAmt.mul(0.55));
  skinAlbedo = mix(skinAlbedo, baseColVec.mul(vec3(0.95, 0.985, 1.045)), coolSocketJawAmt.mul(0.45));
  // Redder capillary hemoglobin on nose, cheeks, ears & chin (scaled by uRedness)
  const rosyTint: any = baseColVec.mul(vec3(1.09, 0.87, 0.83));
  skinAlbedo = mix(skinAlbedo, rosyTint, clamp(redZone.mul(uRedness).mul(0.58), 0.0, 0.55));

  // Strict <6mm high-pass photographic dermal mottling (zero dark nose tip, zero baked shading!)
  if (options.faceAlbedoMottleMap) {
    const mottleSample: any = texture(options.faceAlbedoMottleMap, faceUV).rgb;
    const mottleMult: any = mix(vec3(1.0, 1.0, 1.0), mottleSample.mul(2.0), inFaceMask.mul(realismFactor).mul(0.75));
    skinAlbedo = skinAlbedo.mul(mottleMult);
  } else {
    const subtleMottle = substrateFbm3(uvCoord.mul(22.0).add(vec2(3.1, 7.4))).sub(0.5).mul(0.04).mul(realismFactor);
    skinAlbedo = skinAlbedo.mul(float(1.0).add(subtleMottle));
  }

  // Optional sparse freckles across nose/cheeks
  const freckleNoise = substrateValueNoise(uvCoord.mul(105.0).add(vec2(11.4, 5.2)));
  const freckleDots = smoothstep(0.77, 0.93, freckleNoise).mul(clamp(redZone.mul(1.5).add(0.1), 0.0, 1.0));
  skinAlbedo = mix(skinAlbedo, baseColVec.mul(vec3(0.56, 0.39, 0.28)), freckleDots.mul(uFreckles).mul(0.48));

  // Natural lip vermilion (zero dark baked mouth patches!)
  skinAlbedo = mix(skinAlbedo, lipColVec, lipMask.mul(0.62));

  const finalAlbedo: any = mix(skinAlbedo, skinAlbedo.mul(vec3(1.04, 1.02, 1.0)), uStylized);

  // --- 5. Combined Cavity AO -> Applied STRICTLY to Ambient (`aoNode`) and Specular ONLY! ---
  const totalCavity: any = clamp(macroCavityAO.mul(poreCavity).mul(wrinkleCavity), 0.16, 1.0);

  // --- 6. True Dual-Lobe Skin Specular Response (Broad ~1.28x + Tight ~0.72x, IOR 1.4, Cavity-Gated!) ---
  // Base roughness driven by DNA `uRoughness`, anatomical map, pore breakup & wrinkle trough roughness
  const baseRoughCore: any = clamp(
    uRoughness
      .add(mapRoughTarget.sub(0.48).mul(0.65))
      .add(poreRoughDelta)
      .add(wrinkleRoughAdd)
      .sub(lipMask.mul(0.08)),
    0.22,
    0.72,
  );

  // Lobe 1 (Broad epidermal sheen across forehead, cheekbones, cheeks): ~1.28x base roughness + Specular AA!
  const broadRoughness: any = mix(
    clamp(baseRoughCore.mul(1.28).add(specAA), 0.30, 0.92),
    clamp(uRoughness.add(0.22), 0.56, 0.86),
    uStylized,
  );

  // Lobe 2 (Tight sebum/oil highlight on nose bridge, forehead center, cheekbones & lower lip): ~0.72x base roughness + Specular AA!
  const tightRoughness: any = clamp(
    baseRoughCore.mul(0.72).sub(lipMask.mul(0.04)).add(specAA),
    0.15,
    0.58,
  );

  // Primary specular intensity near 1.0 (`0.94`), strictly attenuated by cavity map inside pores & folds!
  const finalSpecularIntensity: any = clamp(float(0.94).mul(totalCavity), 0.12, 1.0);

  // Real weighted second lobe (strong enough to read clearly on nose bridge, forehead, cheekbones & lower lip!)
  const secondLobeWeight: any = clamp(
    float(0.18)
      .add(tZoneOilMask.mul(0.38))
      .add(lipMask.mul(0.24))
      .mul(float(0.55).add(uOiliness.mul(0.85)))
      .mul(totalCavity)
      .mul(realismFactor),
    0.0,
    0.76,
  );

  // Subtle vellus hair ("peach fuzz") microfiber grazing sheen (zero specular wash-out)
  const vellusSheen: any = baseColVec
    .mul(1.12)
    .add(vec3(0.04))
    .mul(float(0.14).mul(float(1.0).sub(lipMask.mul(0.85))).mul(realismFactor).mul(totalCavity));

  // Encode per-pixel skin SSSSS weight into `output.a` for diffuse-only Separable SSSSS (zero extra MRT cost!)
  const sssAlphaTag: any = options.enableSssMrtOutput
    ? float(1.0).sub(
        clamp(
          uSubsurfaceStrength.mul(realismFactor).mul(float(0.72).add(thicknessMask.mul(0.28))),
          0.0,
          1.0,
        ).mul(0.85),
      )
    : float(1.0);

  const material = new SubstrateSkinNodeMaterial(
    {
      roughness: 0.5,
      metalness: 0.0,
      ior: 1.4,
    },
    thicknessMask,
    sssColVec,
    uSubsurfaceStrength.mul(realismFactor),
    Boolean(options.enableSssMrtOutput),
  );

  material.colorNode = vec4(finalAlbedo.mul(instTint), sssAlphaTag);
  material.roughnessNode = broadRoughness;
  material.metalnessNode = float(0.0);
  material.specularIntensityNode = finalSpecularIntensity;
  material.aoNode = totalCavity;
  material.normalNode = perturbedNormal;
  material.clearcoatNode = secondLobeWeight;
  material.clearcoatRoughnessNode = tightRoughness;
  material.clearcoatNormalNode = perturbedNormal;
  material.sheenNode = vellusSheen;
  material.sheenRoughnessNode = float(0.78);
  // ZERO wrapped diffuse, ZERO fake emissive ear glow!
  material.emissiveNode = vec3(0.0, 0.0, 0.0);

  const uniforms = {
    uBaseColor,
    uSubsurfaceColor,
    uLipColor,
    uSubsurfaceStrength,
    uRoughness,
    uOiliness,
    uPoreStrength,
    uPoreScale,
    uRedness,
    uFreckles,
    uAgeWrinkles,
    uStylized,
    uKeyLightDir,
  };

  return {
    material,
    uniforms,
    setParams(patch: Partial<SubstrateSkinParams>) {
      if (patch.baseColor !== undefined) uBaseColor.value.set(patch.baseColor);
      if (patch.subsurfaceColor !== undefined) uSubsurfaceColor.value.set(patch.subsurfaceColor);
      if (patch.lipColor !== undefined) uLipColor.value.set(patch.lipColor);
      if (patch.subsurfaceStrength !== undefined) uSubsurfaceStrength.value = patch.subsurfaceStrength;
      if (patch.roughness !== undefined) uRoughness.value = patch.roughness;
      if (patch.oiliness !== undefined) uOiliness.value = patch.oiliness;
      if (patch.poreStrength !== undefined) uPoreStrength.value = patch.poreStrength;
      if (patch.poreScale !== undefined) uPoreScale.value = patch.poreScale;
      if (patch.redness !== undefined) uRedness.value = patch.redness;
      if (patch.freckles !== undefined) uFreckles.value = patch.freckles;
      if (patch.ageWrinkles !== undefined) uAgeWrinkles.value = patch.ageWrinkles;
      if (patch.stylized !== undefined) uStylized.value = patch.stylized;
      if (patch.keyLightDir !== undefined) {
        uKeyLightDir.value.set(patch.keyLightDir[0], patch.keyLightDir[1], patch.keyLightDir[2]).normalize();
      }
    },
    setKeyLightDirection(dir: THREE.Vector3) {
      if (dir.lengthSq() > 1e-6) {
        uKeyLightDir.value.copy(dir).normalize();
      }
    },
    dispose() {
      material.dispose();
    },
  };
}
