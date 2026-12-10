import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  Fn,
  attribute,
  clamp,
  cos,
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
  sin,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateValueNoise } from '../core/noise';

export type ClothWeaveType = 'cotton' | 'denim' | 'knit' | 'leather';

const WEAVE_TO_FLOAT: Readonly<Record<ClothWeaveType, number>> = {
  cotton: 0,
  denim: 1,
  knit: 2,
  leather: 3,
};

export interface SubstrateClothParams {
  /** Base garment fabric color. */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Fabric weave pattern (`'cotton' | 'denim' | 'knit' | 'leather'`). */
  readonly weaveType?: ClothWeaveType;
  /** Weave frequency scale in UV space (default `90`). */
  readonly weaveScale?: number;
  /** Micro-weave normal relief strength in `[0..1]` (default `0.45`). */
  readonly weaveStrength?: number;
  /** Base roughness in `[0.2..0.98]` (default `0.82`). */
  readonly roughness?: number;
  /** Microfiber grazing-angle Charlie sheen intensity in `[0..1]` (default `0.45`). */
  readonly sheen?: number;
  /** Sheen roughness in `[0.15..0.95]` (default `0.58`). */
  readonly sheenRoughness?: number;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** Multiply by vertex `color` attribute for crease/seam ambient occlusion (default `false`). */
  readonly useVertexColor?: boolean;
}

export interface SubstrateClothMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uBaseColor: any;
    readonly uWeaveType: any;
    readonly uWeaveScale: any;
    readonly uWeaveStrength: any;
    readonly uRoughness: any;
    readonly uSheen: any;
    readonly uSheenRoughness: any;
    readonly uStylized: any;
  };
  setParams(patch: Partial<SubstrateClothParams>): void;
  dispose(): void;
}

const perturbClothNormal = Fn(([nView, posV, uvCoord, gradUV]: [any, any, any, any]) => {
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
  return normalize(nView.sub(T.mul(invMax).mul(gradUV.x)).sub(B.mul(invMax).mul(gradUV.y)));
});

/**
 * UE5 Substrate-inspired Woven Cloth / Fabric BSDF material for Three.js WebGPU.
 *
 * Features procedural warp/weft twill, knit ribbing, and pebbled leather grain with
 * screen-space normal perturbation (fully compatible with `SkinnedMesh`), Charlie-style
 * grazing microfiber sheen, and Photorealistic <-> Stylized toggling.
 */
export function createSubstrateClothMaterial(
  options: SubstrateClothParams = {},
): SubstrateClothMaterialHandle {
  const uBaseColor = uniform(new THREE.Color(options.baseColor ?? '#34495e'));
  const uWeaveType = uniform(WEAVE_TO_FLOAT[options.weaveType ?? 'cotton']);
  const uWeaveScale = uniform(options.weaveScale ?? 90.0);
  const uWeaveStrength = uniform(options.weaveStrength ?? 0.45);
  const uRoughness = uniform(options.roughness ?? 0.82);
  const uSheen = uniform(options.sheen ?? 0.45);
  const uSheenRoughness = uniform(options.sheenRoughness ?? 0.58);
  const uStylized = uniform(options.stylized ?? 0.0);

  const uvCoord = uv();
  const vtxTint: any = options.useVertexColor ? attribute('color', 'vec3') : vec3(1.0, 1.0, 1.0);
  const realismFactor = float(1.0).sub(uStylized);

  // Evaluate procedural weave height & derivatives analytically
  const p = uvCoord.mul(uWeaveScale);
  // Plain cotton / twill cross-weave + diagonal denim twill + knit rib + leather pebble
  const cottonH = sin(p.x.mul(6.28318)).mul(cos(p.y.mul(6.28318))).mul(0.5).add(0.5);
  const denimDiag = sin(p.x.add(p.y).mul(5.2)).mul(0.5).add(0.5);
  const knitRib = sin(p.x.mul(3.8)).mul(0.6).add(sin(p.y.mul(8.0)).mul(0.4)).mul(0.5).add(0.5);
  const leatherGrain = substrateValueNoise(uvCoord.mul(uWeaveScale.mul(0.65)));

  const isDenim = clamp(float(1.0).sub(uWeaveType.sub(1.0).abs()), 0.0, 1.0);
  const isKnit = clamp(float(1.0).sub(uWeaveType.sub(2.0).abs()), 0.0, 1.0);
  const isLeather = clamp(float(1.0).sub(uWeaveType.sub(3.0).abs()), 0.0, 1.0);

  const weaveH = mix(
    mix(mix(cottonH, denimDiag, isDenim), knitRib, isKnit),
    leatherGrain,
    isLeather,
  );

  // Finite-difference UV gradient for screen-space normal perturbation
  const eps = float(0.0022);
  const pX = uvCoord.add(vec2(eps, 0.0)).mul(uWeaveScale);
  const pY = uvCoord.add(vec2(0.0, eps)).mul(uWeaveScale);
  const hX = mix(
    mix(
      mix(sin(pX.x.mul(6.28318)).mul(cos(pX.y.mul(6.28318))).mul(0.5).add(0.5), sin(pX.x.add(pX.y).mul(5.2)).mul(0.5).add(0.5), isDenim),
      sin(pX.x.mul(3.8)).mul(0.6).add(sin(pX.y.mul(8.0)).mul(0.4)).mul(0.5).add(0.5),
      isKnit,
    ),
    substrateValueNoise(uvCoord.add(vec2(eps, 0.0)).mul(uWeaveScale.mul(0.65))),
    isLeather,
  );
  const hY = mix(
    mix(
      mix(sin(pY.x.mul(6.28318)).mul(cos(pY.y.mul(6.28318))).mul(0.5).add(0.5), sin(pY.x.add(pY.y).mul(5.2)).mul(0.5).add(0.5), isDenim),
      sin(pY.x.mul(3.8)).mul(0.6).add(sin(pY.y.mul(8.0)).mul(0.4)).mul(0.5).add(0.5),
      isKnit,
    ),
    substrateValueNoise(uvCoord.add(vec2(0.0, eps)).mul(uWeaveScale.mul(0.65))),
    isLeather,
  );

  const amp = uWeaveStrength.mul(realismFactor).mul(0.11);
  const clothNormal = perturbClothNormal(
    normalize(normalView),
    positionView,
    uvCoord,
    vec2(hX.sub(weaveH).mul(amp), hY.sub(weaveH).mul(amp)),
  );

  // Subtle multiplicative fabric color variation & denim weft slub (linear-safe for dark garments!)
  const macroVar = substrateValueNoise(uvCoord.mul(9.5)).sub(0.5).mul(0.10).mul(realismFactor);
  const weaveShade = mix(float(1.0), float(0.92).add(weaveH.mul(0.15)), uWeaveStrength.mul(realismFactor));
  const baseColVec: any = uBaseColor;
  const denimWeftLift = mix(
    vec3(0.0),
    baseColVec.mul(0.18).add(vec3(0.012, 0.014, 0.018)).mul(denimDiag),
    isDenim.mul(realismFactor),
  );

  const finalAlbedo: any = baseColVec
    .mul(weaveShade.add(macroVar))
    .add(denimWeftLift)
    .mul(vtxTint);

  // Leather gets crisper specular & lower sheen; woven fabrics get soft matte + microfiber sheen
  const roughEffective = mix(uRoughness, clamp(uRoughness.mul(0.55), 0.24, 0.55), isLeather);
  const finalRoughness = clamp(
    roughEffective.add(weaveH.sub(0.5).mul(0.08).mul(realismFactor)),
    0.20,
    0.96,
  );
  const finalSheen = clamp(uSheen.mul(float(1.0).sub(isLeather.mul(0.85))).mul(mix(float(1.0), float(0.45), uStylized)), 0.0, 1.0);
  const sheenTint: any = baseColVec.mul(0.55).add(vec3(0.42));

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.82,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });

  material.colorNode = vec4(finalAlbedo, float(1.0));
  material.roughnessNode = finalRoughness;
  material.metalnessNode = float(0.0);
  material.normalNode = clothNormal;
  material.sheenNode = sheenTint.mul(finalSheen);
  material.sheenRoughnessNode = clamp(uSheenRoughness, 0.15, 0.95);

  const uniforms = {
    uBaseColor,
    uWeaveType,
    uWeaveScale,
    uWeaveStrength,
    uRoughness,
    uSheen,
    uSheenRoughness,
    uStylized,
  };

  return {
    material,
    uniforms,
    setParams(patch: Partial<SubstrateClothParams>) {
      if (patch.baseColor !== undefined) uBaseColor.value.set(patch.baseColor);
      if (patch.weaveType !== undefined) uWeaveType.value = WEAVE_TO_FLOAT[patch.weaveType];
      if (patch.weaveScale !== undefined) uWeaveScale.value = patch.weaveScale;
      if (patch.weaveStrength !== undefined) uWeaveStrength.value = patch.weaveStrength;
      if (patch.roughness !== undefined) uRoughness.value = patch.roughness;
      if (patch.sheen !== undefined) uSheen.value = patch.sheen;
      if (patch.sheenRoughness !== undefined) uSheenRoughness.value = patch.sheenRoughness;
      if (patch.stylized !== undefined) uStylized.value = patch.stylized;
    },
    dispose() {
      material.dispose();
    },
  };
}
