import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  clamp,
  cross,
  dFdx,
  dFdy,
  dot,
  float,
  fract,
  fwidth,
  instanceColor,
  length,
  max,
  mix,
  normalView,
  normalize,
  positionView,
  sin,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateFbm3, substrateValueNoise } from '../core/noise';

export type ClothWeaveType =
  | 'cotton'
  | 'denim'
  | 'knit'
  | 'leather'
  | 'rubber'
  | 'metal'
  | 'wool'
  | 'fleece'
  | 'corduroy';

export type ClothPatternType = 'solid' | 'pinstripe' | 'heather';

const WEAVE_TO_FLOAT: Readonly<Record<ClothWeaveType, number>> = {
  cotton: 0,
  denim: 1,
  knit: 2,
  leather: 3,
  rubber: 4,
  metal: 5,
  wool: 0,
  fleece: 2,
  corduroy: 2,
};

const PATTERN_TO_FLOAT: Readonly<Record<ClothPatternType, number>> = {
  solid: 0,
  pinstripe: 1,
  heather: 2,
};

export interface SubstrateClothFabricMaps {
  /** Seamless OpenGL tangent-space normal map (`nor_gl`) from scanned fabric. */
  readonly normalMap?: THREE.Texture | null;
  /** Packed linear ORM map (`R = Cavity AO`, `G = Roughness`, `B = Warp/Weft Dye Mask`). */
  readonly ormMap?: THREE.Texture | null;
  /** High-pass color-neutral yarn luminance variation centered at `0.5`. */
  readonly detailMap?: THREE.Texture | null;
  /** Real-world tiles per meter (for meter-scaled garment UVs, typically `4.0..9.0`). */
  readonly textureRepeat?: number;
  /** Normal relief scale in `[0..2.2]` (default `1.0`). */
  readonly normalStrength?: number;
  /** Two-tone warp/weft contrast dye blend in `[0..1]`. */
  readonly weftStrength?: number;
  /** High-pass yarn tonal contrast in `[0..1]`. */
  readonly detailStrength?: number;
}

export interface SubstrateClothParams {
  /** Primary fabric dye color (dyes warp threads / main yarn body cleanly in linear space). */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Optional custom secondary weft / heather contrast dye color (omitted = auto-derived from `baseColor`). */
  readonly weftColor?: THREE.ColorRepresentation;
  /** Two-tone warp/weft blend strength in `[0..1]` (default `0.42` denim, `0.22` woven, `0.0` leather). */
  readonly weftStrength?: number;
  /** Fabric weave pattern (`'cotton' | 'wool' | 'fleece' | 'denim' | 'knit' | 'corduroy' | 'leather' | 'rubber' | 'metal'`). */
  readonly weaveType?: ClothWeaveType;
  /** Optional woven pattern overlay (`'solid' | 'pinstripe' | 'heather'`). */
  readonly patternType?: ClothPatternType;
  /** Optional scanned PBR normal map (`nor_gl`). */
  readonly normalMap?: THREE.Texture;
  /** Optional packed linear ORM+Weft map (`R=AO, G=Roughness, B=WeftMask`). */
  readonly ormMap?: THREE.Texture;
  /** Optional high-pass color-neutral yarn detail map (centered at `0.5`). */
  readonly detailMap?: THREE.Texture;
  /** Real-world texture repeat in tiles per meter (default `4.5`). */
  readonly textureRepeat?: number;
  /** Tangent-space normal relief strength in `[0..2.2]` (default `1.15`). */
  readonly normalStrength?: number;
  /** High-pass yarn luminance variation strength in `[0..1.2]` (default `0.38`). */
  readonly detailStrength?: number;
  /** Edge/fold wash & wear amount in `[0..1]` (e.g. faded denim stone-wash or burnished leather, default `0.0`). */
  readonly wearAmount?: number;
  /** Procedural fallback weave frequency scale in UV space (default `125`). */
  readonly weaveScale?: number;
  /** Procedural micro-weave relief strength in `[0..1]` (default `0.52`). */
  readonly weaveStrength?: number;
  /** Base roughness target in `[0.15..0.98]` (default `0.82`). */
  readonly roughness?: number;
  /** Microfiber grazing-angle Charlie sheen intensity in `[0..1]` (default `0.45`). */
  readonly sheen?: number;
  /** Sheen roughness in `[0.15..0.95]` (default `0.58`). */
  readonly sheenRoughness?: number;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** Multiply by vertex `color` attribute for drape/crease/seam ambient occlusion (default `false`). */
  readonly useVertexColor?: boolean;
  /** Shader complexity tier: `'hero'` (default) or `'near'` (LOD 1 skips FBM creases & high-pass detail). */
  readonly qualityTier?: 'hero' | 'near';
  /** Multiply base albedo by Three.js `InstancedMesh` per-instance color (default `false`). */
  readonly enableInstancing?: boolean;
}

export interface SubstrateClothMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uBaseColor: any;
    readonly uWeftColor: any;
    readonly uUseCustomWeft: any;
    readonly uWeftStrength: any;
    readonly uWeaveType: any;
    readonly uPatternType: any;
    readonly uUseFabricMaps: any;
    readonly uTextureRepeat: any;
    readonly uNormalStrength: any;
    readonly uDetailStrength: any;
    readonly uWearAmount: any;
    readonly uWeaveScale: any;
    readonly uWeaveStrength: any;
    readonly uRoughness: any;
    readonly uSheen: any;
    readonly uSheenRoughness: any;
    readonly uStylized: any;
  };
  setParams(patch: Partial<SubstrateClothParams>): void;
  /** Hot-swap scanned PBR fabric maps with ZERO shader recompilation! */
  setFabricMaps(maps: SubstrateClothFabricMaps | null): void;
  dispose(): void;
}

function makeFlatTexture(r: number, g: number, b: number, a = 255): THREE.DataTexture {
  const tex = new THREE.DataTexture(new Uint8Array([r, g, b, a]), 1, 1, THREE.RGBAFormat);
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.colorSpace = THREE.NoColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Analytic per-pixel Cotangent Frame (MikkTSpace-equivalent without a pre-baked tangent attribute!)
 * Applies both an OpenGL tangent-space normal map (`nTS`) AND an optional scalar height gradient (`gradUV`)
 * cleanly on deforming `SkinnedMesh` garments!
 */
const applyClothCotangentNormal = Fn(
  ([nView, posV, uvCoord, nTS, gradUV]: [any, any, any, any, any]) => {
    const dp1: any = dFdx(posV);
    const dp2: any = dFdy(posV);
    const duv1: any = dFdx(uvCoord);
    const duv2: any = dFdy(uvCoord);

    const dp2perp: any = cross(dp2, nView);
    const dp1perp: any = cross(nView, dp1);

    const T: any = dp2perp.mul(duv1.x).add(dp1perp.mul(duv2.x));
    const B: any = dp2perp.mul(duv1.y).add(dp1perp.mul(duv2.y));

    const maxLenSq: any = max(dot(T, T), dot(B, B));
    const validFrame: any = smoothstep(float(1e-10), float(1e-7), maxLenSq);
    const invMax: any = float(1.0).div(max(maxLenSq.sqrt(), float(1e-5)));

    const tUnit: any = T.mul(invMax);
    const bUnit: any = B.mul(invMax);

    const nx: any = nTS.x.sub(gradUV.x);
    const ny: any = nTS.y.sub(gradUV.y);
    const nz: any = max(nTS.z, float(0.15));

    const perturbed: any = normalize(tUnit.mul(nx).add(bUnit.mul(ny)).add(nView.mul(nz)));
    const blended: any = mix(nView, perturbed, validFrame);
    return normalize(blended);
  },
);

/**
 * Procedural fallback multi-scale weave height (used when scanned PBR fabric maps are not bound,
 * e.g. hardware metal buttons, vulcanized shoe soles, or untextured standalone usage).
 */
const evalWeaveHeight = Fn(
  ([uvP, scale, isDenim, isKnit, isLeather, isRubber, isMetal]: [
    any,
    any,
    any,
    any,
    any,
    any,
    any,
  ]) => {
    const p: any = uvP.mul(scale);

    const warpWave: any = sin(p.x.mul(6.28318));
    const weftWave: any = sin(p.y.mul(6.28318));
    const checker: any = sin(p.x.mul(3.14159)).mul(sin(p.y.mul(3.14159)));
    const yarnSlub: any = substrateValueNoise(vec2(p.x.mul(0.08), p.y.mul(0.35)))
      .sub(0.5)
      .mul(0.22);
    const cottonH: any = clamp(
      float(0.52)
        .add(warpWave.mul(weftWave).mul(0.26))
        .add(checker.mul(0.16))
        .add(yarnSlub),
      0.0,
      1.0,
    );

    const twillPhase: any = p.x.mul(1.65).add(p.y.mul(0.85)).mul(6.28318);
    const twillRib: any = sin(twillPhase).mul(0.5).add(0.5);
    const twillRidge: any = twillRib.mul(twillRib);
    const warpSlub: any = substrateValueNoise(vec2(p.x.mul(0.75), p.y.mul(0.06)));
    const denimH: any = clamp(twillRidge.mul(0.72).add(warpSlub.mul(0.28)), 0.0, 1.0);

    const colFract: any = fract(p.x.mul(0.45));
    const vSlant: any = abs(colFract.sub(0.5)).mul(2.0);
    const loopPhase: any = p.y.mul(0.95).add(vSlant.mul(0.62)).mul(6.28318);
    const waleRib: any = sin(p.x.mul(0.45).mul(6.28318)).mul(0.5).add(0.5);
    const knitH: any = clamp(
      sin(loopPhase).mul(0.32).add(0.52).mul(float(0.65).add(waleRib.mul(0.35))),
      0.0,
      1.0,
    );

    const lp: any = uvP.mul(scale.mul(0.42));
    const lWarp: any = vec2(
      substrateValueNoise(lp.mul(0.35).add(vec2(3.1, 7.4))),
      substrateValueNoise(lp.mul(0.35).add(vec2(11.2, 2.8))),
    )
      .sub(0.5)
      .mul(0.85);
    const pebble1: any = substrateValueNoise(lp.add(lWarp));
    const pebble2: any = substrateValueNoise(lp.mul(2.15).add(vec2(5.3, 9.1)));
    const grainCrease: any = float(1.0).sub(abs(pebble1.sub(0.5)).mul(2.0));
    const leatherH: any = clamp(
      pebble1.mul(0.52).add(pebble2.mul(0.28)).add(grainCrease.mul(0.20)),
      0.0,
      1.0,
    );

    const rubberH: any = substrateValueNoise(uvP.mul(scale.mul(0.75)))
      .mul(0.65)
      .add(substrateValueNoise(uvP.mul(scale.mul(1.85))).mul(0.35));

    const metalH: any = substrateValueNoise(vec2(uvP.x.mul(scale.mul(0.35)), uvP.y.mul(scale.mul(2.4))))
      .mul(0.35)
      .add(0.5);

    let h: any = cottonH;
    h = mix(h, denimH, isDenim);
    h = mix(h, knitH, isKnit);
    h = mix(h, leatherH, isLeather);
    h = mix(h, rubberH, isRubber);
    h = mix(h, metalH, isMetal);
    return h;
  },
);

/**
 * UE5 Substrate-inspired Physically-Based Scanned PBR Fabric & Dye BSDF for Three.js WebGPU.
 *
 * Supports hot-swappable color-neutral scanned PBR tile sets (`normalMap`, `ormMap`, `detailMap`)
 * with two-tone warp/weft dyeing, optional woven suiting pinstripes/heather, edge & crease wear,
 * cavity-modulated Charlie microfiber grazing sheen, mip-aware specular AA, and seamless fallback
 * to procedural multi-scale weaves for trims/hardware.
 */
export function createSubstrateClothMaterial(
  options: SubstrateClothParams = {},
): SubstrateClothMaterialHandle {
  const defaultNormalTex = makeFlatTexture(128, 128, 255, 255);
  const defaultOrmTex = makeFlatTexture(255, 209, 0, 255);
  const defaultDetailTex = makeFlatTexture(128, 128, 128, 255);

  const hasInitialMaps = Boolean(options.normalMap || options.ormMap || options.detailMap);
  const weaveType = options.weaveType ?? 'cotton';

  const uBaseColor = uniform(new THREE.Color(options.baseColor ?? '#34495e'));
  const uWeftColor = uniform(
    new THREE.Color(options.weftColor !== undefined ? options.weftColor : '#d6d2c8'),
  );
  const uUseCustomWeft = uniform(options.weftColor !== undefined ? 1.0 : 0.0);
  const defaultWeftStr =
    weaveType === 'denim'
      ? 0.52
      : weaveType === 'leather' || weaveType === 'rubber' || weaveType === 'metal'
        ? 0.0
        : weaveType === 'wool' || weaveType === 'fleece' || weaveType === 'knit' || weaveType === 'corduroy'
          ? 0.24
          : 0.14;
  const uWeftStrength = uniform(options.weftStrength ?? defaultWeftStr);
  const uWeaveType = uniform(WEAVE_TO_FLOAT[weaveType]);
  const uPatternType = uniform(PATTERN_TO_FLOAT[options.patternType ?? 'solid']);
  const uUseFabricMaps = uniform(hasInitialMaps ? 1.0 : 0.0);
  const uTextureRepeat = uniform(options.textureRepeat ?? 4.5);
  const uNormalStrength = uniform(options.normalStrength ?? 1.15);
  const uDetailStrength = uniform(options.detailStrength ?? 0.36);
  const uWearAmount = uniform(options.wearAmount ?? 0.0);
  const uWeaveScale = uniform(options.weaveScale ?? 125.0);
  const uWeaveStrength = uniform(options.weaveStrength ?? 0.52);
  const uRoughness = uniform(options.roughness ?? 0.82);
  const uSheen = uniform(options.sheen ?? 0.45);
  const uSheenRoughness = uniform(options.sheenRoughness ?? 0.58);
  const uStylized = uniform(options.stylized ?? 0.0);

  const uvCoord: any = uv();
  const mapUv: any = uvCoord.mul(uTextureRepeat);
  const vtxTint: any = options.useVertexColor ? attribute('color', 'vec3') : vec3(1.0, 1.0, 1.0);
  const instTint: any = options.enableInstancing ? instanceColor : vec3(1.0, 1.0, 1.0);
  const isNearTier = options.qualityTier === 'near';
  const realismFactor: any = float(1.0).sub(uStylized);

  const isDenim: any = clamp(float(1.0).sub(abs(uWeaveType.sub(1.0))), 0.0, 1.0);
  const isKnit: any = clamp(float(1.0).sub(abs(uWeaveType.sub(2.0))), 0.0, 1.0);
  const isLeather: any = clamp(float(1.0).sub(abs(uWeaveType.sub(3.0))), 0.0, 1.0);
  const isRubber: any = clamp(float(1.0).sub(abs(uWeaveType.sub(4.0))), 0.0, 1.0);
  const isMetal: any = clamp(float(1.0).sub(abs(uWeaveType.sub(5.0))), 0.0, 1.0);
  const isFabric: any = clamp(
    float(1.0).sub(isLeather).sub(isRubber).sub(isMetal),
    0.0,
    1.0,
  );

  // --- 1. Scanned CC0 PBR Fabric Texture Sampling (hot-swappable TextureNodes!) ---
  const normalTexNode: any = texture(options.normalMap ?? defaultNormalTex, mapUv);
  const ormTexNode: any = texture(options.ormMap ?? defaultOrmTex, mapUv);
  const detailTexNode: any = texture(options.detailMap ?? defaultDetailTex, mapUv);

  const mapNormRaw: any = normalTexNode.xyz.mul(2.0).sub(1.0);
  const mapNormScale: any = uNormalStrength.mul(realismFactor).mul(uUseFabricMaps);
  const mapNTS: any = normalize(
    vec3(mapNormRaw.x.mul(mapNormScale), mapNormRaw.y.mul(mapNormScale), max(mapNormRaw.z, float(0.15))),
  );

  const mapAO: any = mix(float(1.0), ormTexNode.r, uUseFabricMaps.mul(realismFactor));
  const mapRough: any = ormTexNode.g;
  const mapWeftMask: any = ormTexNode.b.mul(uUseFabricMaps);
  const mapDetail: any = detailTexNode.r; // high-pass neutral luminance centered at 0.50

  // --- 2. Procedural Fallback Weave + Organic Macro Cloth Micro-Creases ---
  const uvFootprint: any = length(fwidth(uvCoord)).mul(uWeaveScale);
  const weaveAA: any = float(1.0).sub(smoothstep(0.32, 1.45, uvFootprint));
  const procWeight: any = float(1.0).sub(uUseFabricMaps);

  const weaveH: any = evalWeaveHeight(
    uvCoord,
    uWeaveScale,
    isDenim,
    isKnit,
    isLeather,
    isRubber,
    isMetal,
  );
  const eps: any = float(0.16).div(max(uWeaveScale, float(10.0)));
  const hX: any = evalWeaveHeight(
    uvCoord.add(vec2(eps, 0.0)),
    uWeaveScale,
    isDenim,
    isKnit,
    isLeather,
    isRubber,
    isMetal,
  );
  const hY: any = evalWeaveHeight(
    uvCoord.add(vec2(0.0, eps)),
    uWeaveScale,
    isDenim,
    isKnit,
    isLeather,
    isRubber,
    isMetal,
  );

  // Subtle macro cloth tension ripples (skipped on `'near'` LOD 1 tier to save FBM ALU!)
  const creaseUv: any = vec2(uvCoord.x.mul(4.8), uvCoord.y.mul(6.8));
  const creaseH: any = isNearTier ? float(0.5) : substrateFbm3(creaseUv);
  const cEps: any = float(0.022);
  const creaseHX: any = isNearTier ? float(0.5) : substrateFbm3(creaseUv.add(vec2(cEps, 0.0)));
  const creaseHY: any = isNearTier ? float(0.5) : substrateFbm3(creaseUv.add(vec2(0.0, cEps)));
  const creaseAmp: any = mix(
    float(0.015),
    float(0.006),
    clamp(isLeather.add(isRubber).add(isMetal), 0.0, 1.0),
  ).mul(realismFactor);

  const procWeaveAmp: any = uWeaveStrength
    .mul(realismFactor)
    .mul(weaveAA)
    .mul(procWeight)
    .mul(mix(float(0.14), float(0.20), clamp(isKnit.add(isLeather), 0.0, 1.0)));

  const gradX: any = hX.sub(weaveH).mul(procWeaveAmp).add(creaseHX.sub(creaseH).mul(creaseAmp));
  const gradY: any = hY.sub(weaveH).mul(procWeaveAmp).add(creaseHY.sub(creaseH).mul(creaseAmp));

  const clothNormal: any = applyClothCotangentNormal(
    normalize(normalView),
    positionView,
    uvCoord,
    mapNTS,
    vec2(gradX, gradY),
  );

  // --- 3. Color-Neutral Two-Tone Warp/Weft Dyeing + Pattern + Wear ---
  const baseColVec: any = uBaseColor.mul(instTint);
  const baseLuma: any = dot(baseColVec, vec3(0.2126, 0.7152, 0.0722));

  // Auto-derived secondary weft/heather color (ecru slub for denim, gentle heather lift for wool/fleece/knit)
  const autoDenimWeft: any = mix(baseColVec.mul(1.35), vec3(0.74, 0.72, 0.68), float(0.68));
  const autoHeatherWeft: any = mix(baseColVec.mul(1.18).add(vec3(0.018)), vec3(baseLuma.add(0.06)), float(0.28));
  const autoWeftCol: any = mix(autoHeatherWeft, autoDenimWeft, isDenim);
  const effectiveWeftCol: any = mix(autoWeftCol, uWeftColor, uUseCustomWeft);

  // Blend primary warp dye & secondary weft dye using scanned ORM.B mask!
  const isHeatherPat: any = clamp(float(1.0).sub(abs(uPatternType.sub(2.0))), 0.0, 1.0);
  const effWeftWeight: any = clamp(
    uWeftStrength.add(isHeatherPat.mul(0.24)).mul(mapWeftMask).mul(realismFactor),
    0.0,
    0.85,
  );
  let dyedAlbedo: any = mix(baseColVec, effectiveWeftCol, effWeftWeight);

  // Optional tailored woven pinstripe overlay (`patternType === 'pinstripe'`)
  const isPinstripe: any = clamp(float(1.0).sub(abs(uPatternType.sub(1.0))), 0.0, 1.0);
  const stripePhase: any = fract(uvCoord.x.mul(52.0));
  const stripeMask: any = smoothstep(0.08, 0.03, abs(stripePhase.sub(0.5)))
    .mul(float(0.65).add(mapDetail.mul(0.55)))
    .mul(isPinstripe)
    .mul(realismFactor);
  const stripeCol: any = mix(baseColVec.mul(1.65).add(vec3(0.14)), vec3(0.84, 0.84, 0.82), float(0.35));
  dyedAlbedo = mix(dyedAlbedo, stripeCol, clamp(stripeMask.mul(0.55), 0.0, 0.65));

  // Color-neutral high-pass yarn luminance variation + subtle macro dye mottling
  const macroVar: any = substrateFbm3(uvCoord.mul(3.6)).sub(0.5).mul(0.065).mul(realismFactor);
  const scannedDetailMul: any = float(1.0).add(
    mapDetail.sub(0.5).mul(uDetailStrength.mul(1.35)).mul(realismFactor),
  );
  const procCavity: any = mix(
    float(1.0),
    float(0.88).add(weaveH.mul(0.20)),
    uWeaveStrength.mul(realismFactor).mul(mix(float(0.45), float(1.0), weaveAA)),
  );
  const cavityMul: any = mix(procCavity, mapAO.mul(scannedDetailMul), uUseFabricMaps);

  // Procedural denim/knit accents only when maps are not bound
  const weftSpeckle: any = smoothstep(0.62, 0.94, weaveH).mul(
    float(0.55).add(substrateValueNoise(uvCoord.mul(uWeaveScale.mul(0.28))).mul(0.45)),
  );
  const procDenimLift: any = mix(
    vec3(0.0),
    baseColVec.mul(0.24).add(vec3(0.016, 0.018, 0.022)).mul(weftSpeckle),
    isDenim.mul(realismFactor).mul(procWeight),
  );

  // Organic edge / thigh / fold wear & stone-wash fading (`uWearAmount`)
  const vtxLuma: any = dot(vtxTint, vec3(0.333, 0.333, 0.334));
  const exposedCrest: any = smoothstep(0.84, 1.02, vtxLuma);
  const wearNoise: any = substrateFbm3(uvCoord.mul(3.2).add(vec2(1.7, 4.3)));
  const wearMask: any = clamp(
    uWearAmount
      .mul(exposedCrest.mul(0.68).add(0.32))
      .mul(float(0.55).add(wearNoise.mul(0.65)))
      .mul(mix(float(1.0), mapAO, uUseFabricMaps))
      .mul(realismFactor),
    0.0,
    0.75,
  );
  const fadedTone: any = mix(
    dyedAlbedo.mul(1.22).add(vec3(0.06, 0.065, 0.07)),
    mix(dyedAlbedo, vec3(0.76, 0.77, 0.80), float(0.45)),
    isDenim,
  );
  dyedAlbedo = mix(dyedAlbedo, fadedTone, wearMask.mul(mix(float(0.45), float(0.72), isDenim)));

  const finalAlbedo: any = dyedAlbedo
    .mul(clamp(cavityMul.add(macroVar), 0.62, 1.24))
    .add(procDenimLift)
    .mul(vtxTint);

  // --- 4. Physically-Calibrated Roughness + Mip-Aware Specular Anti-Aliasing ---
  const mapFootprint: any = length(fwidth(mapUv));
  const mapAaRoughBoost: any = smoothstep(0.015, 0.16, mapFootprint)
    .mul(0.055)
    .mul(clamp(isLeather.add(isMetal).add(float(0.35)), 0.0, 1.0));
  const procAaRoughBoost: any = float(1.0)
    .sub(weaveAA)
    .mul(0.045)
    .mul(clamp(isLeather.add(isMetal), 0.0, 1.0));

  let roughBase: any = uRoughness;
  roughBase = mix(roughBase, clamp(uRoughness.mul(0.62), 0.24, 0.55), isLeather);
  roughBase = mix(roughBase, clamp(uRoughness, 0.68, 0.92), isRubber);
  roughBase = mix(roughBase, float(0.28), isMetal);

  // Combine scanned roughness micro-variation centered around user target `roughBase`
  const scannedRoughDelta: any = mapRough.sub(0.75).mul(mix(float(0.36), float(0.55), isLeather));
  const procRoughDelta: any = weaveH.sub(0.5).mul(mix(float(0.09), float(0.14), isLeather));
  const roughDelta: any = mix(procRoughDelta, scannedRoughDelta, uUseFabricMaps);
  // Leather wear slightly burnishes (lowers roughness); fabric wear slightly fuzzes (raises roughness)
  const wearRoughShift: any = wearMask.mul(mix(float(0.05), float(-0.08), isLeather));

  const finalRoughness: any = clamp(
    roughBase
      .add(roughDelta.mul(realismFactor))
      .add(creaseH.sub(0.5).mul(0.035).mul(realismFactor))
      .add(wearRoughShift)
      .add(mix(procAaRoughBoost, mapAaRoughBoost, uUseFabricMaps)),
    0.16,
    0.97,
  );

  const finalMetalness: any = mix(float(0.0), float(0.86), isMetal);

  // --- 5. Cavity-Modulated Charlie Microfiber Grazing Sheen ---
  // Raised yarn crests glow with soft microfiber rim scatter; recessed weave cavities stay deep!
  const fabricSheenScale: any = isFabric.mul(mix(float(1.0), float(1.18), isKnit));
  const crestSheenMod: any = mix(float(1.0), smoothstep(0.45, 0.96, mapAO), uUseFabricMaps);
  const finalSheen: any = clamp(
    uSheen
      .mul(fabricSheenScale)
      .mul(crestSheenMod)
      .mul(mix(float(1.0), float(0.45), uStylized)),
    0.0,
    1.0,
  );
  const sheenLuma: any = dot(dyedAlbedo, vec3(0.2126, 0.7152, 0.0722));
  const sheenTint: any = mix(dyedAlbedo, vec3(sheenLuma), float(0.32)).mul(0.65).add(vec3(0.28));

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.82,
    metalness: 0.0,
    side: THREE.DoubleSide,
  });

  material.colorNode = vec4(finalAlbedo, float(1.0));
  material.roughnessNode = finalRoughness;
  material.metalnessNode = finalMetalness;
  material.normalNode = clothNormal;
  material.sheenNode = sheenTint.mul(finalSheen);
  material.sheenRoughnessNode = clamp(uSheenRoughness, 0.18, 0.95);

  const uniforms = {
    uBaseColor,
    uWeftColor,
    uUseCustomWeft,
    uWeftStrength,
    uWeaveType,
    uPatternType,
    uUseFabricMaps,
    uTextureRepeat,
    uNormalStrength,
    uDetailStrength,
    uWearAmount,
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
      if (patch.weftColor !== undefined) {
        uWeftColor.value.set(patch.weftColor);
        uUseCustomWeft.value = 1.0;
      }
      if (patch.weftStrength !== undefined) uWeftStrength.value = patch.weftStrength;
      if (patch.weaveType !== undefined) uWeaveType.value = WEAVE_TO_FLOAT[patch.weaveType];
      if (patch.patternType !== undefined) uPatternType.value = PATTERN_TO_FLOAT[patch.patternType];
      if (patch.textureRepeat !== undefined) uTextureRepeat.value = patch.textureRepeat;
      if (patch.normalStrength !== undefined) uNormalStrength.value = patch.normalStrength;
      if (patch.detailStrength !== undefined) uDetailStrength.value = patch.detailStrength;
      if (patch.wearAmount !== undefined) uWearAmount.value = patch.wearAmount;
      if (patch.weaveScale !== undefined) uWeaveScale.value = patch.weaveScale;
      if (patch.weaveStrength !== undefined) uWeaveStrength.value = patch.weaveStrength;
      if (patch.roughness !== undefined) uRoughness.value = patch.roughness;
      if (patch.sheen !== undefined) uSheen.value = patch.sheen;
      if (patch.sheenRoughness !== undefined) uSheenRoughness.value = patch.sheenRoughness;
      if (patch.stylized !== undefined) uStylized.value = patch.stylized;
    },
    setFabricMaps(maps: SubstrateClothFabricMaps | null) {
      normalTexNode.value = maps?.normalMap ?? defaultNormalTex;
      ormTexNode.value = maps?.ormMap ?? defaultOrmTex;
      detailTexNode.value = maps?.detailMap ?? defaultDetailTex;
      const active = Boolean(maps && (maps.normalMap || maps.ormMap || maps.detailMap));
      uUseFabricMaps.value = active ? 1.0 : 0.0;
      if (maps?.textureRepeat !== undefined) uTextureRepeat.value = maps.textureRepeat;
      if (maps?.normalStrength !== undefined) uNormalStrength.value = maps.normalStrength;
      if (maps?.weftStrength !== undefined) uWeftStrength.value = maps.weftStrength;
      if (maps?.detailStrength !== undefined) uDetailStrength.value = maps.detailStrength;
    },
    dispose() {
      defaultNormalTex.dispose();
      defaultOrmTex.dispose();
      defaultDetailTex.dispose();
      material.dispose();
    },
  };
}
