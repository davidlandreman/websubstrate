import * as THREE from 'three';
import { MeshPhysicalNodeMaterial, PhysicalLightingModel } from 'three/webgpu';
import {
  abs,
  asin,
  attribute,
  clamp,
  cos,
  cross,
  diffuseColor,
  dot,
  exp,
  float,
  length,
  log,
  max,
  mix,
  modelViewMatrix,
  modelWorldMatrixInverse,
  normalLocal,
  normalize,
  positionLocal,
  positionView,
  positionViewDirection,
  pow,
  property,
  smoothstep,
  sqrt,
  texture,
  uniform,
  varying,
  vec2,
  vec3,
  vec4,
  cameraPosition,
} from 'three/tsl';

/** Vertex attribute (`vec3`): unit hair strand tangent in object space. */
export const STRAND_TANGENT_ATTR = 'aStrandTangent';
/** Vertex attribute (`vec4`): `[sideSign (-1|+1), strandT (0..1), radiusMeters, strandSeed (0..1)]`. */
export const STRAND_PARAMS_ATTR = 'aStrandParams';
/** Vertex attribute (`vec3`): `[depthAO (0..1), clumpShade (0.7..1.2), strandThicknessMult]`. */
export const STRAND_AO_ATTR = 'aStrandAO';
/** Vertex attribute (`vec2`): `[guideIndex, guideNodeT (0..1)]` for real-time GPU guide-strand physics! */
export const STRAND_GUIDE_ATTR = 'aHairGuide';

export interface SubstrateStrandHairParams {
  /** Primary hair pigment color (e.g. `#261a12`, `#c29e68`, `#161414`, `#8e3b24`). */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Subtle sun-bleached tip pigment tint (defaults to slightly warmer/lighter baseColor). */
  readonly tipColor?: THREE.ColorRepresentation;
  /** Natural graying / salt-and-pepper strand blend in `[0..1]` (default `0.0`). */
  readonly grayness?: number;
  /** Longitudinal cuticle roughness in `[0.12..0.85]` (default `0.34`). */
  readonly roughness?: number;
  /** Marschner R / TRT / TT specular scattering intensity in `[0..2]` (default `0.95`). */
  readonly specularIntensity?: number;
  /** Root ambient occlusion depth in `[0..1]` (default `0.55`). */
  readonly rootOcclusion?: number;
  /** Minimum screen-space half-width scale per meter of camera distance for sub-pixel AA (default `0.00044`). */
  readonly minPixelWidthScale?: number;
  /** Smooth root emergence fade length along `strandT` in `[0..0.35]` (default `0.04`). */
  readonly rootFade?: number;
  /** Coverage opacity multiplier in `[0.2..2.2]` (default `1.0`). */
  readonly opacityScale?: number;
  /** WBOIT optical extinction multiplier in `[0.5..3.0]` so dense strand overlaps feel plush & opaque (default `1.85`). */
  readonly opticalDensity?: number;
  /** Hair cuticle scale tilt in radians (default `-0.115` ~= `-6.6 deg`, shifts R toward root and TRT toward tip). */
  readonly cuticleTilt?: number;
  /** Enable single-pass exact log-transmittance Weighted Blended OIT (default `false`). */
  readonly enableWboit?: boolean;
  /** Enable real-time GPU guide-strand physics displacement via `aHairGuide` + HalfFloat DataTexture (default `false`). */
  readonly enableGuidePhysics?: boolean;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** Optional key light direction (retained for backwards API compatibility; Marschner evaluates all scene lights). */
  readonly keyLightDir?: readonly [number, number, number];
}

export interface SubstrateStrandHairMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uBaseColor: any;
    readonly uTipColor: any;
    readonly uGrayness: any;
    readonly uRoughness: any;
    readonly uSpecularIntensity: any;
    readonly uRootOcclusion: any;
    readonly uMinWidthScale: any;
    readonly uRootFade: any;
    readonly uOpacityScale: any;
    readonly uOpticalDensity: any;
    readonly uCuticleTilt: any;
    readonly uFocusDepth: any;
    readonly uStylized: any;
    readonly uKeyLightDir: any;
  };
  setParams(patch: Partial<SubstrateStrandHairParams>): void;
  setKeyLightDirection(dir: THREE.Vector3): void;
  setFocusDepth(depthMeters: number): void;
  /** Bind or clear the live HalfFloat RGBA guide-strand displacement texture (`width = pointCount`, `height = guideCount`). */
  setGuideDisplacementTexture(tex: THREE.DataTexture | null, pointCount: number, guideCount: number): void;
  dispose(): void;
}

/**
 * Custom Three.js WebGPU Physically-Based Marschner + Dual-Scattering Hair Lighting Model:
 *  - Evaluates EVERY real scene light (`key`, `fill`, `rim`, `bounce`) WITH real Three.js shadow maps!
 *  - **R lobe**: cuticle-tilted primary uncolored specular highlight shifted toward the root (`-alpha`).
 *  - **TRT lobe**: melanin-absorption tinted secondary highlight shifted toward the tip (`+1.5 * alpha`),
 *    broader longitudinal roughness (`2.15x`) + subtle azimuthal caustic response.
 *  - **TT lobe**: forward backlit translucent transmission (`phi ~= PI`) for glowing backlit silhouettes.
 *  - **Dual-Scattering Multiple-Scattering Diffuse** + volumetric hair-mass self-shadowing.
 *  - **Single-Pass Exact Log-Transmittance WBOIT** when the active MRT declares `hairOpticalDepth`:
 *    emits `vec4(radiance * alpha * w, alpha * w)` to `output` and `-ln(1 - alpha)` to `hairOpticalDepth`!
 */
class SubstrateHairLightingModel extends PhysicalLightingModel {
  private readonly tangentViewNode: any;
  private readonly macroNormalViewNode: any;
  private readonly hairAlbedoNode: any;
  private readonly strandRoughnessNode: any;
  private readonly specIntensityNode: any;
  private readonly cuticleTiltNode: any;
  private readonly strandSeedNode: any;
  private readonly canopyDepthNode: any;
  private readonly stylizedNode: any;
  private readonly coverageAlphaNode: any;
  private readonly opticalDensityNode: any;
  private readonly focusDepthNode: any;
  private readonly enableWboit: boolean;

  constructor(cfg: {
    tangentViewNode: any;
    macroNormalViewNode: any;
    hairAlbedoNode: any;
    strandRoughnessNode: any;
    specIntensityNode: any;
    cuticleTiltNode: any;
    strandSeedNode: any;
    canopyDepthNode: any;
    stylizedNode: any;
    coverageAlphaNode: any;
    opticalDensityNode: any;
    focusDepthNode: any;
    enableWboit: boolean;
  }) {
    super(false, false, false, false, false, false, false, false);
    this.tangentViewNode = cfg.tangentViewNode;
    this.macroNormalViewNode = cfg.macroNormalViewNode;
    this.hairAlbedoNode = cfg.hairAlbedoNode;
    this.strandRoughnessNode = cfg.strandRoughnessNode;
    this.specIntensityNode = cfg.specIntensityNode;
    this.cuticleTiltNode = cfg.cuticleTiltNode;
    this.strandSeedNode = cfg.strandSeedNode;
    this.canopyDepthNode = cfg.canopyDepthNode;
    this.stylizedNode = cfg.stylizedNode;
    this.coverageAlphaNode = cfg.coverageAlphaNode;
    this.opticalDensityNode = cfg.opticalDensityNode;
    this.focusDepthNode = cfg.focusDepthNode;
    this.enableWboit = cfg.enableWboit;
  }

  public override direct(input: any): void {
    const { lightDirection, lightColor, reflectedLight } = input;

    const T: any = normalize(this.tangentViewNode);
    const V: any = normalize(positionViewDirection);
    const L: any = normalize(lightDirection);
    const macroN: any = normalize(this.macroNormalViewNode);

    // Marschner longitudinal angles (thetaI, thetaO, thetaH, thetaD)
    const sinTi: any = clamp(dot(T, L), -0.994, 0.994);
    const sinTo: any = clamp(dot(T, V), -0.994, 0.994);
    const cosTi: any = sqrt(max(float(1.0).sub(sinTi.mul(sinTi)), float(0.002)));
    const thetaI: any = asin(sinTi);
    const thetaO: any = asin(sinTo);
    const thetaH: any = thetaI.add(thetaO).mul(0.5);
    const thetaD: any = thetaO.sub(thetaI).mul(0.5);
    const cosTd: any = clamp(cos(thetaD), 0.0, 1.0);

    // Marschner azimuthal angle phi in the plane perpendicular to strand tangent T
    const Lp: any = L.sub(T.mul(sinTi));
    const Vp: any = V.sub(T.mul(sinTo));
    const perpDenom: any = max(length(Lp).mul(length(Vp)), float(0.001));
    const cosPhi: any = clamp(dot(Lp, Vp).div(perpDenom), -1.0, 1.0);
    const cosHalfPhi: any = sqrt(max(cosPhi.add(1.0).mul(0.5), float(0.0)));
    const sinHalfPhi: any = sqrt(max(float(1.0).sub(cosPhi).mul(0.5), float(0.0)));

    // Cuticle scale tilt alpha with subtle per-strand organic micro-jitter
    const alpha: any = this.cuticleTiltNode.add(this.strandSeedNode.sub(0.5).mul(0.055));

    // Longitudinal roughness widths (sharp R cuticle band, broad TRT secondary ~2.2x, crisp TT backlit ~0.62x)
    const rough: any = clamp(this.strandRoughnessNode, 0.08, 0.90);
    const betaR: any = mix(float(0.082), float(0.28), rough);
    const betaTRT: any = betaR.mul(2.20);
    const betaTT: any = betaR.mul(0.62);

    // Shifted Gaussian longitudinal scattering functions M_R, M_TRT, M_TT
    const dR: any = thetaH.sub(alpha).div(betaR);
    const dTRT: any = thetaH.add(alpha.mul(1.5)).div(betaTRT);
    const dTT: any = thetaH.add(alpha.mul(0.5)).div(betaTT);

    const invSqrt2Pi = float(0.39894228);
    const mR: any = exp(dR.mul(dR).mul(-0.5)).mul(invSqrt2Pi).div(betaR);
    const mTRT: any = exp(dTRT.mul(dTRT).mul(-0.5)).mul(invSqrt2Pi).div(betaTRT);
    const mTT: any = exp(dTT.mul(dTT).mul(-0.5)).mul(invSqrt2Pi).div(betaTT);

    // Schlick Fresnel for human keratin (IOR = 1.55 -> F0 = 0.0465)
    const fresnel: any = float(0.0465).add(
      float(0.9535).mul(pow(float(1.0).sub(cosTd), float(5.0))),
    );
    const transF: any = float(1.0).sub(fresnel);
    const transF2: any = transF.mul(transF);

    // Azimuthal scattering distributions N_R, N_TRT, N_TT
    const nR: any = cosHalfPhi.mul(0.28);
    const nTRT: any = float(0.12).add(exp(float(1.0).sub(cosHalfPhi).mul(-2.2)).mul(0.16));
    const nTT: any = exp(float(1.0).sub(sinHalfPhi).mul(-3.6)).mul(0.46);

    // Physical melanin-absorption tints derived from hair albedo (low 0.003 floor preserves true jet-black melanin!)
    const hairCol: any = max(this.hairAlbedoNode, vec3(0.003));
    // R: crisp uncolored cuticle reflection (shifted toward root)
    const tintR: any = vec3(1.0, 0.99, 0.97).mul(fresnel);
    // TRT: deeply saturated warm internal reflection (shifted toward tip, absorbs twice through cortex!)
    const tintTRT: any = pow(hairCol, vec3(1.28)).mul(transF2).mul(1.15);
    // TT: translucent single-pass forward backlit glow
    const tintTT: any = pow(hairCol, vec3(0.82)).mul(transF2).mul(0.85);

    // Volumetric hair-mass self-shadowing (soft transmittance along macro canopy orientation + depth!)
    const macroNdl: any = clamp(dot(macroN, L).mul(0.52).add(0.48), 0.0, 1.0);
    const volShadow: any = mix(
      float(0.22),
      float(1.0),
      pow(macroNdl, float(1.30)).mul(float(0.35).add(this.canopyDepthNode.mul(0.65))),
    );

    // Dual-Scattering Multiple-Scattering Diffuse (replaces flat Lambertian N·L without washing out jet-black hair!)
    const kajiyaWrap: any = float(0.24).add(cosTi.mul(0.76));
    const multiScatterCol: any = mix(hairCol, pow(hairCol, vec3(0.86)), float(0.22));
    const dualDiffuse: any = multiScatterCol
      .mul(kajiyaWrap)
      .mul(volShadow)
      .mul(float(0.31830988)); // 1 / PI

    // Combine realistic Marschner specular lobes (energy-conserving across melanin depth & roughness:
    // glossy smooth hair gets crisp white R + warm TRT bands; coarse matte black hair stays rich & deep, never frosty grey!)
    const hairLuma: any = dot(hairCol, vec3(0.299, 0.587, 0.114));
    const coarseAtten: any = mix(float(1.0), float(0.34), smoothstep(0.34, 0.68, rough));
    const rEnergy: any = mix(float(1.95), float(0.95), smoothstep(0.28, 0.74, hairLuma)).mul(coarseAtten);
    const trtEnergy: any = mix(float(3.25), float(0.90), smoothstep(0.18, 0.68, hairLuma)).mul(mix(float(1.0), float(0.55), smoothstep(0.38, 0.72, rough)));
    const ttEnergy: any = mix(float(1.75), float(0.80), smoothstep(0.25, 0.75, hairLuma));

    const specR: any = tintR.mul(mR).mul(nR).mul(rEnergy);
    const specTRT: any = tintTRT.mul(mTRT).mul(nTRT).mul(trtEnergy);
    const specTT: any = tintTT
      .mul(mTT)
      .mul(nTT)
      .mul(float(0.38).add(this.canopyDepthNode.mul(0.62)))
      .mul(ttEnergy);

    const realisticSpec: any = specR.add(specTRT).mul(volShadow).add(specTT);
    const stylizedBand: any = smoothstep(0.65, 0.92, mR.mul(0.45)).mul(0.24).mul(volShadow);
    const stylizedSpec: any = mix(vec3(1.0), hairCol, float(0.45)).mul(stylizedBand);

    const finalSpec: any = mix(realisticSpec, stylizedSpec, this.stylizedNode).mul(this.specIntensityNode);

    reflectedLight.directDiffuse.addAssign(dualDiffuse.mul(lightColor));
    reflectedLight.directSpecular.addAssign(finalSpec.mul(lightColor));
  }

  public override finish(builder: any): void {
    super.finish(builder);

    if (!this.enableWboit) return;
    const activeMrt = builder?.renderer?.getMRT?.();
    const hasWboitMrt = activeMrt?.outputNodes?.hairOpticalDepth !== undefined;
    if (!hasWboitMrt) return;

    const { outgoingLight } = builder.context;
    const fullRad: any = max(outgoingLight, vec3(0.0)).toVar('hairFullRadiance');
    const alpha: any = clamp(this.coverageAlphaNode, 0.0, 0.985).toVar('hairCoverageAlpha');

    // FP16-safe focus-relative exponential depth weight (front locks dominate back locks cleanly without FP16 overflow!)
    const linearZ: any = positionView.z.negate();
    const dz: any = linearZ.sub(this.focusDepthNode);
    const depthWeight: any = clamp(exp(dz.mul(-22.0)), 0.004, 120.0);
    const aw: any = alpha.mul(depthWeight).toVar('hairWeightedAlpha');

    // Attachment 0 (`output`): additive weighted color + weighted alpha sum
    outgoingLight.assign(fullRad.mul(aw));
    diffuseColor.a.assign(aw);

    // Attachment 1 (`hairOpticalDepth`): additive `-ln(1 - alpha) * opticalDensity` -> dense locks reach full opacity while wisps stay silky!
    const tauProp: any = property('float', 'hairOpticalDepthOut');
    tauProp.assign(log(max(float(1.0).sub(alpha), float(0.015))).negate().mul(this.opticalDensityNode));
    builder.__hairOpticalDepthProp = tauProp;
  }
}

class SubstrateHairNodeMaterial extends MeshPhysicalNodeMaterial {
  private readonly _hairCfg: {
    tangentViewNode: any;
    macroNormalViewNode: any;
    hairAlbedoNode: any;
    strandRoughnessNode: any;
    specIntensityNode: any;
    cuticleTiltNode: any;
    strandSeedNode: any;
    canopyDepthNode: any;
    stylizedNode: any;
    coverageAlphaNode: any;
    opticalDensityNode: any;
    focusDepthNode: any;
    enableWboit: boolean;
  };

  constructor(
    params: THREE.MeshPhysicalMaterialParameters,
    hairCfg: {
      tangentViewNode: any;
      macroNormalViewNode: any;
      hairAlbedoNode: any;
      strandRoughnessNode: any;
      specIntensityNode: any;
      cuticleTiltNode: any;
      strandSeedNode: any;
      canopyDepthNode: any;
      stylizedNode: any;
      coverageAlphaNode: any;
      opticalDensityNode: any;
      focusDepthNode: any;
      enableWboit: boolean;
    },
  ) {
    super(params);
    this._hairCfg = hairCfg;
  }

  public override setupLightingModel(): any {
    return new SubstrateHairLightingModel(this._hairCfg);
  }
}

/**
 * UE5 Groom-inspired WebGPU Marschner + Sub-Pixel Coverage + Single-Pass WBOIT Strand Hair BSDF.
 *
 * Vertex stage:
 * - Expands camera-facing ribbon strips perpendicular to `cross(viewLocal, aStrandTangent)`.
 * - Clamps physical micro-width (`~50-90 um`) to a crisp sub-pixel AA floor while passing the exact
 *   physical-to-rendered coverage ratio `vCoverage = physicalHalfW / renderedHalfW` to the fragment shader!
 *
 * Fragment stage:
 * - Evaluates true per-light **Marschner R (shifted primary) + TRT (tinted shifted secondary) +
 *   TT (backlit forward transmission) + Dual-Scattering Diffuse** with real scene shadow maps & IBL.
 * - Applies soft cross-strand edge AA, smooth root emergence fade, and silky tip feathering.
 * - When `enableWboit: true`, outputs exact log-transmittance Weighted Blended OIT for zero-aliasing,
 *   order-independent translucent hair wisps!
 */
export function createSubstrateStrandHairMaterial(
  options: SubstrateStrandHairParams = {},
): SubstrateStrandHairMaterialHandle {
  const baseCol = new THREE.Color(options.baseColor ?? '#2a1d15');
  const deriveTipColor = (c: THREE.Color) =>
    new THREE.Color(
      Math.min(1, c.r * 1.28),
      Math.min(1, c.g * 1.20),
      Math.min(1, c.b * 1.10),
    );
  const tipCol =
    options.tipColor !== undefined ? new THREE.Color(options.tipColor) : deriveTipColor(baseCol);
  const keyDir = new THREE.Vector3(
    options.keyLightDir?.[0] ?? 0.55,
    options.keyLightDir?.[1] ?? 0.68,
    options.keyLightDir?.[2] ?? 0.50,
  ).normalize();

  const enableWboit = options.enableWboit === true;
  const enableGuidePhysics = options.enableGuidePhysics === true;

  // 1x1 zero fallback HalfFloat RGBA texture (core linear-filterable in WebGPU!)
  const defaultGuideTex = new THREE.DataTexture(new Uint16Array(4), 1, 1, THREE.RGBAFormat, THREE.HalfFloatType);
  defaultGuideTex.minFilter = THREE.LinearFilter;
  defaultGuideTex.magFilter = THREE.LinearFilter;
  defaultGuideTex.generateMipmaps = false;
  defaultGuideTex.needsUpdate = true;

  const uGuidePointCount = uniform(13.0);
  const uGuideCount = uniform(1.0);
  const uGuidePhysicsActive = uniform(0.0);
  const guideTexNodes: any[] = [];

  const uBaseColor: any = uniform(baseCol);
  const uTipColor: any = uniform(tipCol);
  const uGrayness = uniform(options.grayness ?? 0.0);
  const uRoughness = uniform(options.roughness ?? 0.34);
  const uSpecularIntensity = uniform(options.specularIntensity ?? 0.95);
  const uRootOcclusion = uniform(options.rootOcclusion ?? 0.55);
  const uMinWidthScale = uniform(options.minPixelWidthScale ?? 0.00044);
  const uRootFade = uniform(options.rootFade ?? 0.04);
  const uOpacityScale = uniform(options.opacityScale ?? 1.0);
  const uOpticalDensity = uniform(options.opticalDensity ?? 1.85);
  const uCuticleTilt = uniform(options.cuticleTilt ?? -0.115);
  const uFocusDepth = uniform(0.85);
  const uStylized = uniform(options.stylized ?? 0.0);
  const uKeyLightDir = uniform(keyDir);

  const aTangent: any = attribute(STRAND_TANGENT_ATTR, 'vec3');
  const aParams: any = attribute(STRAND_PARAMS_ATTR, 'vec4');
  const aAO: any = attribute(STRAND_AO_ATTR, 'vec3');

  const sideSign = aParams.x;
  const strandT = aParams.y;
  const baseRadius = aParams.z;
  const strandSeed = aParams.w;

  // --- VERTEX STAGE: Optional Real-Time XPBD Guide-Strand Displacement + Camera-Facing Ribbon Expansion ---
  let basePosLocal: any = positionLocal;
  const rawTanLen: any = max(length(aTangent), float(1e-5));
  let tanUnit: any = aTangent.div(rawTanLen);

  if (enableGuidePhysics) {
    const aGuide: any = attribute(STRAND_GUIDE_ATTR, 'vec2');
    const gIdx: any = aGuide.x;
    const gT: any = clamp(aGuide.y, 0.0, 1.0);
    const invPts: any = float(1.0).div(max(uGuidePointCount, float(2.0)));
    const uC: any = gT.mul(uGuidePointCount.sub(1.0)).add(0.5).mul(invPts);
    const vC: any = gIdx.add(0.5).div(max(uGuideCount, float(1.0)));

    const uvCenter: any = vec2(uC, vC);
    const uvPrev: any = vec2(max(invPts.mul(0.5), uC.sub(invPts)), vC);
    const uvNext: any = vec2(clamp(uC.add(invPts), float(0.0), float(1.0).sub(invPts.mul(0.5))), vC);

    const texC: any = texture(defaultGuideTex, uvCenter);
    const texP: any = texture(defaultGuideTex, uvPrev);
    const texN: any = texture(defaultGuideTex, uvNext);
    guideTexNodes.push(texC, texP, texN);

    const dispC: any = texC.level(0).xyz.mul(uGuidePhysicsActive);
    const dispP: any = texP.level(0).xyz.mul(uGuidePhysicsActive);
    const dispN: any = texN.level(0).xyz.mul(uGuidePhysicsActive);

    basePosLocal = positionLocal.add(dispC);
    // Approximate live rotated strand tangent from guide finite-difference displacement
    const dDispTan: any = dispN.sub(dispP).mul(uGuidePointCount.mul(0.28));
    const liveTan: any = tanUnit.add(dDispTan);
    tanUnit = liveTan.div(max(length(liveTan), float(1e-5)));
  }

  const camLocal: any = modelWorldMatrixInverse.mul(vec4(cameraPosition, 1.0)).xyz;
  const toCam: any = camLocal.sub(basePosLocal);
  const camDist: any = max(length(toCam), float(0.05));
  const viewLocal: any = toCam.div(camDist);

  const sideRaw: any = cross(viewLocal, tanUnit);
  const sideLen: any = max(length(sideRaw), float(1e-5));
  const sideLocal: any = sideRaw.div(sideLen);

  // Smooth biological follicle-to-tip taper
  const tipTaper: any = float(1.0).sub(smoothstep(0.58, 1.0, strandT).mul(0.82));
  const rootPinch: any = smoothstep(0.0, 0.06, strandT).mul(0.24).add(0.76);
  const physicalHalfW: any = baseRadius.mul(tipTaper).mul(rootPinch);
  const minAntiAliasHalfW: any = camDist.mul(uMinWidthScale).mul(float(0.35).add(tipTaper.mul(0.65)));
  const halfWidth: any = max(physicalHalfW, minAntiAliasHalfW);

  // Exact physical-to-pixel coverage ratio for sub-pixel anti-aliasing!
  const subPixelCoverage: any = clamp(physicalHalfW.div(max(halfWidth, float(1e-6))), 0.16, 1.0);

  const expandedPosition: any = basePosLocal.add(sideLocal.mul(sideSign).mul(halfWidth));

  // Pass interpolated cylindrical coordinates, tangent & macro canopy normal to fragment stage
  const rawTanView: any = modelViewMatrix.mul(vec4(tanUnit, 0.0)).xyz;
  const rawSideView: any = modelViewMatrix.mul(vec4(sideLocal, 0.0)).xyz;
  const rawMacroNView: any = modelViewMatrix.mul(vec4(normalLocal, 0.0)).xyz;

  const vCross: any = varying(sideSign, 'vStrandCross');
  const vT: any = varying(strandT, 'vStrandT');
  const vSeed: any = varying(strandSeed, 'vStrandSeed');
  const vAO: any = varying(aAO, 'vStrandAO');
  const vCoverage: any = varying(subPixelCoverage, 'vStrandCoverage');
  const vTanView: any = varying(
    rawTanView.div(max(length(rawTanView), float(1e-5))),
    'vStrandTanView',
  );
  const vSideView: any = varying(
    rawSideView.div(max(length(rawSideView), float(1e-5))),
    'vStrandSideView',
  );
  const vMacroNView: any = varying(
    rawMacroNView.div(max(length(rawMacroNView), float(1e-5))),
    'vStrandMacroNView',
  );

  // --- FRAGMENT STAGE: Biological Melanin Pigment + Soft Sub-Pixel Edge Coverage ---
  const viewDir = normalize(positionViewDirection);
  const uCross = clamp(vCross, -0.99, 0.99);
  const cylZ = sqrt(max(float(0.04), float(1.0).sub(uCross.mul(uCross))));
  const cylNormal = normalize(viewDir.mul(cylZ).add(normalize(vSideView).mul(uCross)));
  const macroNormalView: any = normalize(vMacroNView);
  // Soft blended normal for smooth IBL & hemisphere ambient wrapping around the head
  const iblNormal: any = normalize(mix(macroNormalView, cylNormal, float(0.45)));

  // Per-strand melanin/pheomelanin warmth variation & organic tip lightening
  let hairColor: any = mix(uBaseColor, uTipColor, smoothstep(0.28, 1.0, vT));
  const melaninJitter = float(0.76).add(vSeed.mul(0.48));
  const warmthShift = mix(vec3(0.95, 0.98, 1.03), vec3(1.08, 0.99, 0.92), vSeed);
  hairColor = hairColor.mul(melaninJitter).mul(warmthShift);

  // Organic salt-and-pepper silver strands
  const graySel = smoothstep(uGrayness.add(0.06), uGrayness.sub(0.06), vSeed);
  const silverCol = vec3(0.78, 0.79, 0.82);
  hairColor = mix(hairColor, silverCol, clamp(graySel.mul(smoothstep(0.0, 0.04, uGrayness)), 0.0, 0.94));

  // Root-to-tip depth occlusion + subtle clump shade variation
  const rootAO = mix(float(1.0).sub(uRootOcclusion.mul(0.72)), float(1.0), smoothstep(0.0, 0.36, vT));
  const strandAO = clamp(rootAO.mul(vAO.x).mul(vAO.y), 0.12, 1.15);
  const finalAlbedo: any = hairColor.mul(strandAO);

  // Soft anti-aliased cross-strand edge profile + smooth root & silky tip feathering
  const edgeSoft: any = float(1.0).sub(smoothstep(0.26, 1.0, abs(uCross)));
  const rootFadeMask: any = smoothstep(float(0.0), max(uRootFade, float(0.005)), vT);
  const tipFadeMask: any = float(1.0).sub(smoothstep(0.76, 1.0, vT).mul(0.82));
  const hairCoverageAlpha: any = clamp(
    vCoverage.mul(edgeSoft).mul(rootFadeMask).mul(tipFadeMask).mul(uOpacityScale),
    0.0,
    0.98,
  );

  const matParams: THREE.MeshPhysicalMaterialParameters = enableWboit
    ? {
        roughness: 0.48,
        metalness: 0.0,
        side: THREE.DoubleSide,
        transparent: true,
        depthWrite: false,
        depthTest: true,
        blending: THREE.CustomBlending,
        blendEquation: THREE.AddEquation,
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneFactor,
        blendEquationAlpha: THREE.AddEquation,
        blendSrcAlpha: THREE.OneFactor,
        blendDstAlpha: THREE.OneFactor,
      }
    : {
        roughness: 0.48,
        metalness: 0.0,
        side: THREE.DoubleSide,
      };

  const material = new SubstrateHairNodeMaterial(matParams, {
    tangentViewNode: vTanView,
    macroNormalViewNode: macroNormalView,
    hairAlbedoNode: hairColor,
    strandRoughnessNode: uRoughness,
    specIntensityNode: uSpecularIntensity,
    cuticleTiltNode: uCuticleTilt,
    strandSeedNode: vSeed,
    canopyDepthNode: clamp(vAO.x, 0.15, 1.0),
    stylizedNode: uStylized,
    coverageAlphaNode: hairCoverageAlpha,
    opticalDensityNode: uOpticalDensity,
    focusDepthNode: uFocusDepth,
    enableWboit,
  });

  if (enableWboit) {
    material.userData.wboitHair = true;
  }

  material.positionNode = expandedPosition;
  material.normalNode = iblNormal;
  material.colorNode = vec4(finalAlbedo, enableWboit ? hairCoverageAlpha : float(1.0));
  material.aoNode = clamp(rootAO.mul(vAO.x), 0.18, 1.0);
  material.roughnessNode = clamp(uRoughness.add(0.22), 0.28, 0.90);
  material.metalnessNode = float(0.0);
  material.specularIntensityNode = float(0.08);

  const uniforms = {
    uBaseColor,
    uTipColor,
    uGrayness,
    uRoughness,
    uSpecularIntensity,
    uRootOcclusion,
    uMinWidthScale,
    uRootFade,
    uOpacityScale,
    uOpticalDensity,
    uCuticleTilt,
    uFocusDepth,
    uStylized,
    uKeyLightDir,
  };

  return {
    material,
    uniforms,
    setParams(patch: Partial<SubstrateStrandHairParams>) {
      if (patch.baseColor !== undefined) {
        uBaseColor.value.set(patch.baseColor);
        if (patch.tipColor === undefined) {
          uTipColor.value.copy(deriveTipColor(uBaseColor.value));
        }
      }
      if (patch.tipColor !== undefined) uTipColor.value.set(patch.tipColor);
      if (patch.grayness !== undefined) uGrayness.value = patch.grayness;
      if (patch.roughness !== undefined) uRoughness.value = patch.roughness;
      if (patch.specularIntensity !== undefined) uSpecularIntensity.value = patch.specularIntensity;
      if (patch.rootOcclusion !== undefined) uRootOcclusion.value = patch.rootOcclusion;
      if (patch.minPixelWidthScale !== undefined) uMinWidthScale.value = patch.minPixelWidthScale;
      if (patch.rootFade !== undefined) uRootFade.value = patch.rootFade;
      if (patch.opacityScale !== undefined) uOpacityScale.value = patch.opacityScale;
      if (patch.opticalDensity !== undefined) uOpticalDensity.value = patch.opticalDensity;
      if (patch.cuticleTilt !== undefined) uCuticleTilt.value = patch.cuticleTilt;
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
    setFocusDepth(depthMeters: number) {
      uFocusDepth.value = Math.max(0.12, depthMeters);
    },
    setGuideDisplacementTexture(tex: THREE.DataTexture | null, pointCount: number, guideCount: number) {
      const target = tex ?? defaultGuideTex;
      for (const tn of guideTexNodes) {
        tn.value = target;
      }
      uGuidePointCount.value = Math.max(2, pointCount);
      uGuideCount.value = Math.max(1, guideCount);
      uGuidePhysicsActive.value = tex && guideCount > 0 ? 1.0 : 0.0;
    },
    dispose() {
      defaultGuideTex.dispose();
      material.dispose();
    },
  };
}
