import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  cameraViewMatrix,
  clamp,
  cross,
  dFdx,
  dFdy,
  dot,
  float,
  max,
  mix,
  normalView,
  normalize,
  positionView,
  positionViewDirection,
  pow,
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

export interface SubstrateSkinParams {
  /** Linear or sRGB hex/THREE.Color base skin albedo. */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Warm hemoglobin subsurface scatter tint (default `#c83b2b`). */
  readonly subsurfaceColor?: THREE.ColorRepresentation;
  /** Lip vermilion color override (default derived from baseColor + warm rose). */
  readonly lipColor?: THREE.ColorRepresentation;
  /** Subsurface wrap/transmission strength in `[0..1]` (default `0.55`). */
  readonly subsurfaceStrength?: number;
  /** Base microfacet skin roughness in `[0.2..0.9]` (default `0.46`). */
  readonly roughness?: number;
  /** Dual-lobe sebum clearcoat intensity in `[0..1]` (default `0.26`). */
  readonly oiliness?: number;
  /** Procedural skin pore micro-normal relief in `[0..1]` (default `0.45`). */
  readonly poreStrength?: number;
  /** Pore spatial frequency multiplier in UV space (default `120`). */
  readonly poreScale?: number;
  /** Subtle vascular rosy blush strength in `[0..1]` (default `0.35`). */
  readonly redness?: number;
  /** Sparse cheek/nose freckle density in `[0..1]` (default `0.0`). */
  readonly freckles?: number;
  /** Fine age creases & micro-wrinkle depth in `[0..1]` (default `0.0`). */
  readonly ageWrinkles?: number;
  /** Photorealistic (0) to Stylized/Cartoon (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** Whether the mesh provides `aSkinMask` (`vec4`) attribute (default `false`). */
  readonly useSkinMaskAttribute?: boolean;
  /** Whether the mesh provides vertex `color` attribute for regional tint/AO (default `false`). */
  readonly useVertexColor?: boolean;
  /** Optional UV-space lip vermilion mask texture (R channel in [0..1]) for razor-sharp lip borders. */
  readonly lipMaskMap?: THREE.Texture;
  /** Optional UV-space subsurface thickness map (R channel in [0..1]) for anatomical SSS (ears, nose, lips). */
  readonly sssMap?: THREE.Texture;
  /** Primary key light world-space direction for wrap-SSS evaluation. */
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
 * Compute a safe cotangent-frame view-space normal perturbation from a scalar UV height gradient
 * (`dhdu`, `dhdv`). Works seamlessly with `SkinnedMesh` and morph targets without static tangents.
 */
const perturbViewNormalFromUvGrad = Fn(([nView, posV, uvCoord, gradUV]: [any, any, any, any]) => {
  const dp1: any = dFdx(posV);
  const dp2: any = dFdy(posV);
  const duv1: any = dFdx(uvCoord);
  const duv2: any = dFdy(uvCoord);

  const dp2perp: any = cross(dp2, nView);
  const dp1perp: any = cross(nView, dp1);

  const T: any = dp2perp.mul(duv1.x).add(dp1perp.mul(duv2.x));
  const B: any = dp2perp.mul(duv1.y).add(dp1perp.mul(duv2.y));

  const maxLenSq: any = max(dot(T, T), dot(B, B));
  const invMax: any = float(1.0).div(max(maxLenSq.sqrt(), float(1e-5)));
  const tUnit: any = T.mul(invMax);
  const bUnit: any = B.mul(invMax);

  return normalize(nView.sub(tUnit.mul(gradUV.x)).sub(bUnit.mul(gradUV.y)));
});

/**
 * UE5 Substrate-inspired dual-lobe Subsurface Scattering Skin BSDF material for Three.js WebGPU.
 *
 * Features:
 * - Zero-recompile uniform controls for skin melanin/tone, redness, freckles, age wrinkles & oiliness
 * - Wrap/pre-integrated hemoglobin subsurface diffusion + backlit thin-tissue glow (ears/nostrils/lips)
 * - Dual-lobe specular (broad microfacet skin + sebum/lip clearcoat)
 * - Screen-space cotangent-frame procedural skin pores & micro-wrinkles (compatible with skinning & morphs)
 * - Built-in Photorealistic <-> Stylized/Cartoon toggle (`stylized` uniform)
 */
export function createSubstrateSkinMaterial(
  options: SubstrateSkinParams = {},
): SubstrateSkinMaterialHandle {
  const baseCol = new THREE.Color(options.baseColor ?? '#d69d7c');
  const sssCol = new THREE.Color(options.subsurfaceColor ?? '#c93a28');
  const defaultLip = baseCol.clone().lerp(new THREE.Color('#a64549'), 0.58);
  const lipCol = options.lipColor !== undefined ? new THREE.Color(options.lipColor) : defaultLip;
  const keyDir = new THREE.Vector3(
    options.keyLightDir?.[0] ?? 0.55,
    options.keyLightDir?.[1] ?? 0.65,
    options.keyLightDir?.[2] ?? 0.52,
  ).normalize();

  const uBaseColor = uniform(baseCol);
  const uSubsurfaceColor = uniform(sssCol);
  const uLipColor = uniform(lipCol);
  const uSubsurfaceStrength = uniform(options.subsurfaceStrength ?? 0.55);
  const uRoughness = uniform(options.roughness ?? 0.46);
  const uOiliness = uniform(options.oiliness ?? 0.26);
  const uPoreStrength = uniform(options.poreStrength ?? 0.45);
  const uPoreScale = uniform(options.poreScale ?? 120.0);
  const uRedness = uniform(options.redness ?? 0.35);
  const uFreckles = uniform(options.freckles ?? 0.0);
  const uAgeWrinkles = uniform(options.ageWrinkles ?? 0.0);
  const uStylized = uniform(options.stylized ?? 0.0);
  const uKeyLightDir = uniform(keyDir);

  const uvCoord = uv();
  const skinMask: any = options.useSkinMaskAttribute
    ? attribute(SKIN_MASK_ATTR, 'vec4')
    : vec4(0.0, 0.2, 0.35, 0.3);
  const vtxTint: any = options.useVertexColor
    ? attribute('color', 'vec3')
    : vec3(1.0, 1.0, 1.0);

  const lipMaskAttr = clamp(skinMask.x, 0.0, 1.0);
  const lipMask: any = options.lipMaskMap
    ? max(lipMaskAttr, clamp(texture(options.lipMaskMap, uvCoord).r, 0.0, 1.0))
    : lipMaskAttr;
  const blushMask = clamp(skinMask.y, 0.0, 1.0);
  const thicknessAttr = clamp(skinMask.z, 0.0, 1.0);
  const thicknessMask: any = options.sssMap
    ? clamp(texture(options.sssMap, uvCoord).r.mul(1.35), 0.0, 1.0)
    : thicknessAttr;
  const oilMask = clamp(skinMask.w, 0.0, 1.0);

  // Multi-scale procedural skin micro-detail (pores + subtle epidermis grain + fine age creases)
  const realismFactor = float(1.0).sub(uStylized);
  const poreUV = uvCoord.mul(uPoreScale);
  const poreEps = float(0.28);
  const p0 = substrateValueNoise(poreUV);
  const px = substrateValueNoise(poreUV.add(vec2(poreEps, 0.0)));
  const py = substrateValueNoise(poreUV.add(vec2(0.0, poreEps)));

  // Fine secondary epidermal grain
  const grainUV = uvCoord.mul(uPoreScale.mul(2.35)).add(vec2(17.3, 9.1));
  const g0 = substrateValueNoise(grainUV);
  const gx = substrateValueNoise(grainUV.add(vec2(poreEps, 0.0)));
  const gy = substrateValueNoise(grainUV.add(vec2(0.0, poreEps)));

  // Horizontal fine wrinkles / age lines
  const wrinkleUV = vec2(uvCoord.x.mul(18.0), uvCoord.y.mul(86.0));
  const w0 = substrateFbm3(wrinkleUV);
  const wx = substrateFbm3(wrinkleUV.add(vec2(0.08, 0.0)));
  const wy = substrateFbm3(wrinkleUV.add(vec2(0.0, 0.14)));

  // Combine UV micro-relief gradients (softened on lips & flattened in Stylized mode)
  const poreAmp = uPoreStrength.mul(realismFactor).mul(float(1.0).sub(lipMask.mul(0.55))).mul(0.055);
  const wrinkleAmp = uAgeWrinkles.mul(realismFactor).mul(0.09);
  const gradU = px.sub(p0).mul(poreAmp).add(gx.sub(g0).mul(poreAmp.mul(0.55))).add(wx.sub(w0).mul(wrinkleAmp));
  const gradV = py.sub(p0).mul(poreAmp).add(gy.sub(g0).mul(poreAmp.mul(0.55))).add(wy.sub(w0).mul(wrinkleAmp.mul(1.8)));

  const perturbedNormal = perturbViewNormalFromUvGrad(
    normalize(normalView),
    positionView,
    uvCoord,
    vec2(gradU, gradV),
  );

  // Melanin & vascular color variation
  const baseColVec: any = uBaseColor;
  const sssColVec: any = uSubsurfaceColor;
  const lipColVec: any = uLipColor;
  const macroMottle = substrateFbm3(uvCoord.mul(14.0).add(vec2(3.1, 7.4))).sub(0.5);
  const rosyTint = baseColVec.mul(vec3(1.08, 0.84, 0.80));
  const blushWeight = clamp(blushMask.mul(uRedness).mul(0.65).add(macroMottle.mul(0.06).mul(realismFactor)), 0.0, 0.65);

  // Sparse freckles clustered across vascular cheek/nose mask
  const freckleNoise = substrateValueNoise(uvCoord.mul(95.0).add(vec2(11.4, 5.2)));
  const freckleDots = smoothstep(0.76, 0.93, freckleNoise).mul(clamp(blushMask.mul(1.6).add(0.15), 0.0, 1.0));
  const freckleAmt = freckleDots.mul(uFreckles).mul(0.55);
  const freckleCol = baseColVec.mul(vec3(0.52, 0.36, 0.25));

  // Fine pore/wrinkle micro-cavity darkening
  const microCavity = float(1.0)
    .sub(smoothstep(0.32, 0.10, p0).mul(uPoreStrength).mul(realismFactor).mul(0.06))
    .sub(smoothstep(0.45, 0.22, w0).mul(uAgeWrinkles).mul(realismFactor).mul(0.10));

  let skinAlbedo: any = mix(baseColVec, rosyTint, blushWeight);
  skinAlbedo = mix(skinAlbedo, freckleCol, freckleAmt);
  skinAlbedo = mix(skinAlbedo, lipColVec, lipMask.mul(0.88));
  skinAlbedo = skinAlbedo.mul(vtxTint).mul(microCavity);

  // Stylized mode warms and slightly lifts albedo saturation for clean painter-like look
  const stylizedAlbedo = skinAlbedo.mul(vec3(1.04, 1.02, 1.0));
  const finalAlbedo: any = mix(skinAlbedo, stylizedAlbedo, uStylized);

  // Dual-lobe roughness & sebum clearcoat (soft velvety human epidermis, subtle T-zone & lip sheen)
  const tZoneSmooth = oilMask.mul(0.07);
  const lipSmooth = lipMask.mul(0.18);
  const poreRoughJitter = p0.sub(0.5).mul(0.05).mul(uPoreStrength).mul(realismFactor);
  const baseRough = clamp(
    uRoughness.add(0.10).sub(tZoneSmooth).sub(lipSmooth).add(poreRoughJitter),
    0.26,
    0.88,
  );
  const finalRoughness = mix(baseRough, clamp(uRoughness.add(0.20), 0.52, 0.84), uStylized);

  const finalClearcoat = clamp(
    uOiliness
      .mul(float(0.18).add(oilMask.mul(0.32)))
      .add(lipMask.mul(0.24))
      .mul(realismFactor),
    0.0,
    0.45,
  );
  const finalClearcoatRoughness = clamp(
    mix(float(0.46), float(0.24), lipMask).sub(oilMask.mul(0.06)),
    0.18,
    0.58,
  );

  // Subtle physically plausible wrap Subsurface Scattering (modulated by cavity AO so
  // under-nose / under-chin shadows NEVER glow red!)
  const keyDirView = normalize(cameraViewMatrix.mul(vec4(uKeyLightDir, 0.0)).xyz);
  const ndl = dot(perturbedNormal, keyDirView);
  const litMask = smoothstep(-0.35, 0.25, ndl);
  const terminatorBand = clamp(float(1.0).sub(abs(ndl.sub(0.06)).mul(1.9)), 0.0, 1.0);
  const wrapScatter = terminatorBand.mul(terminatorBand).mul(0.085).mul(litMask);

  // View-dependent backlit translucency on thin zones (ears, nostrils, lips)
  const viewDir = normalize(positionViewDirection);
  const backDot = pow(clamp(dot(viewDir, keyDirView.negate()), 0.0, 1.0), float(3.2));
  const rimFresnel = pow(clamp(float(1.0).sub(max(dot(perturbedNormal, viewDir), 0.0)), 0.0, 1.0), float(3.0));
  const thinGlow = thicknessMask.mul(backDot.mul(0.16).add(rimFresnel.mul(0.055)));

  // Soft stylized warm rim lift when uStylized > 0
  const stylizedRim = rimFresnel.mul(0.05).mul(uStylized);
  const sssStrength = uSubsurfaceStrength.mul(mix(float(1.0), float(0.35), uStylized));
  const cavityGate = smoothstep(0.55, 0.92, vtxTint.y);
  const sssRadiance: any = sssColVec
    .mul(baseColVec.mul(0.85).add(vec3(0.05)))
    .mul(wrapScatter.add(thinGlow).mul(sssStrength).add(stylizedRim))
    .mul(vtxTint)
    .mul(cavityGate);

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.5,
    metalness: 0.0,
    ior: 1.4,
  });

  material.colorNode = vec4(finalAlbedo, float(1.0));
  material.roughnessNode = finalRoughness;
  material.metalnessNode = float(0.0);
  material.normalNode = perturbedNormal;
  material.clearcoatNode = finalClearcoat;
  material.clearcoatRoughnessNode = finalClearcoatRoughness;
  material.emissiveNode = sssRadiance;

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
