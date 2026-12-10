import * as THREE from 'three';
import { MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  Fn,
  abs,
  attribute,
  clamp,
  cos,
  cross,
  dFdx,
  dFdy,
  dot,
  float,
  fract,
  fwidth,
  length,
  max,
  mix,
  normalView,
  normalize,
  positionView,
  sin,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateFbm3, substrateValueNoise } from '../core/noise';

export type ClothWeaveType = 'cotton' | 'denim' | 'knit' | 'leather' | 'rubber' | 'metal';

const WEAVE_TO_FLOAT: Readonly<Record<ClothWeaveType, number>> = {
  cotton: 0,
  denim: 1,
  knit: 2,
  leather: 3,
  rubber: 4,
  metal: 5,
};

export interface SubstrateClothParams {
  /** Base garment fabric color. */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Fabric weave pattern (`'cotton' | 'denim' | 'knit' | 'leather' | 'rubber' | 'metal'`). */
  readonly weaveType?: ClothWeaveType;
  /** Weave frequency scale in UV space (default `130` for meter-scaled garment UVs). */
  readonly weaveScale?: number;
  /** Micro-weave normal relief strength in `[0..1]` (default `0.50`). */
  readonly weaveStrength?: number;
  /** Base roughness in `[0.15..0.98]` (default `0.82`). */
  readonly roughness?: number;
  /** Microfiber grazing-angle Charlie sheen intensity in `[0..1]` (default `0.45`). */
  readonly sheen?: number;
  /** Sheen roughness in `[0.15..0.95]` (default `0.58`). */
  readonly sheenRoughness?: number;
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
  /** Multiply by vertex `color` attribute for drape/crease/seam ambient occlusion (default `false`). */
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
 * Evaluate multi-scale physical weave height in [0, 1] at UV coordinate `uvP`
 * across cotton/wool plain weave, 3x1 indigo denim twill, V-chevron knit wales,
 * pebbled full-grain leather, stippled vulcanized rubber, and brushed metal.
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

    // 1. Cotton / Wool suiting: interlocking warp + weft yarns with organic yarn slub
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

    // 2. Authentic 3x1 Denim Twill: steep diagonal ribs + warp/weft slub fibers
    const twillPhase: any = p.x.mul(1.65).add(p.y.mul(0.85)).mul(6.28318);
    const twillRib: any = sin(twillPhase).mul(0.5).add(0.5);
    const twillRidge: any = twillRib.mul(twillRib);
    const warpSlub: any = substrateValueNoise(vec2(p.x.mul(0.75), p.y.mul(0.06)));
    const denimH: any = clamp(twillRidge.mul(0.72).add(warpSlub.mul(0.28)), 0.0, 1.0);

    // 3. Chunky Knit Jersey: chevron V-loop knit columns (left/right slanted loops!)
    const colFract: any = fract(p.x.mul(0.45));
    const vSlant: any = abs(colFract.sub(0.5)).mul(2.0); // triangle wave for V-stitch chevron
    const loopPhase: any = p.y.mul(0.95).add(vSlant.mul(0.62)).mul(6.28318);
    const waleRib: any = sin(p.x.mul(0.45).mul(6.28318)).mul(0.5).add(0.5);
    const knitH: any = clamp(
      sin(loopPhase).mul(0.32).add(0.52).mul(float(0.65).add(waleRib.mul(0.35))),
      0.0,
      1.0,
    );

    // 4. Full-Grain Tumbled Leather: 2-octave pebbled grain + fine pore creases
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

    // 5. Vulcanized Rubber (midsole / outsole micro-stipple)
    const rubberH: any = substrateValueNoise(uvP.mul(scale.mul(0.75)))
      .mul(0.65)
      .add(substrateValueNoise(uvP.mul(scale.mul(1.85))).mul(0.35));

    // 6. Brushed Hardware Metal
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
 * UE5 Substrate-inspired Physically-Based Woven Cloth, Leather & Trim BSDF for Three.js WebGPU.
 *
 * Features anti-aliased multi-scale fabric weaves (plain cotton/wool, 3x1 denim twill,
 * V-chevron knit jersey, pebbled full-grain leather, vulcanized rubber, hardware metal),
 * organic medium-scale micro-creases, Charlie microfiber sheen, specular roughness
 * anti-aliasing, and baked vertex drape/seam AO compatibility (`SkinnedMesh` & GLB safe).
 */
export function createSubstrateClothMaterial(
  options: SubstrateClothParams = {},
): SubstrateClothMaterialHandle {
  const uBaseColor = uniform(new THREE.Color(options.baseColor ?? '#34495e'));
  const uWeaveType = uniform(WEAVE_TO_FLOAT[options.weaveType ?? 'cotton']);
  const uWeaveScale = uniform(options.weaveScale ?? 125.0);
  const uWeaveStrength = uniform(options.weaveStrength ?? 0.52);
  const uRoughness = uniform(options.roughness ?? 0.82);
  const uSheen = uniform(options.sheen ?? 0.45);
  const uSheenRoughness = uniform(options.sheenRoughness ?? 0.58);
  const uStylized = uniform(options.stylized ?? 0.0);

  const uvCoord: any = uv();
  const vtxTint: any = options.useVertexColor ? attribute('color', 'vec3') : vec3(1.0, 1.0, 1.0);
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

  // Screen-space UV footprint for frequency-aware weave anti-aliasing (zero far-field moire!)
  const uvFootprint: any = length(fwidth(uvCoord)).mul(uWeaveScale);
  const weaveAA: any = float(1.0).sub(smoothstep(0.32, 1.45, uvFootprint));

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

  // Organic medium-scale cloth micro-wrinkle / tension ripple (subtle so sculpted folds stay dominant)
  const creaseUv: any = vec2(uvCoord.x.mul(5.8), uvCoord.y.mul(8.6));
  const creaseH: any = substrateFbm3(creaseUv);
  const cEps: any = float(0.018);
  const creaseHX: any = substrateFbm3(creaseUv.add(vec2(cEps, 0.0)));
  const creaseHY: any = substrateFbm3(creaseUv.add(vec2(0.0, cEps)));
  const creaseAmp: any = mix(float(0.018), float(0.008), isLeather.add(isRubber).add(isMetal).clamp(0.0, 1.0))
    .mul(realismFactor);

  // Combine fine anti-aliased weave normal + subtle macro cloth irregularity
  const weaveAmp: any = uWeaveStrength
    .mul(realismFactor)
    .mul(weaveAA)
    .mul(mix(float(0.14), float(0.20), isKnit.add(isLeather).clamp(0.0, 1.0)));

  const gradX: any = hX.sub(weaveH).mul(weaveAmp).add(creaseHX.sub(creaseH).mul(creaseAmp));
  const gradY: any = hY.sub(weaveH).mul(weaveAmp).add(creaseHY.sub(creaseH).mul(creaseAmp));

  const clothNormal: any = perturbClothNormal(
    normalize(normalView),
    positionView,
    uvCoord,
    vec2(gradX, gradY),
  );

  // Subtle macro dye mottling + weave cavity AO (strictly linear-safe for dark wool/charcoal!)
  const macroVar: any = substrateFbm3(uvCoord.mul(4.2)).sub(0.5).mul(0.085).mul(realismFactor);
  const weaveCavity: any = mix(
    float(1.0),
    float(0.88).add(weaveH.mul(0.20)),
    uWeaveStrength.mul(realismFactor).mul(mix(float(0.45), float(1.0), weaveAA)),
  );

  const baseColVec: any = uBaseColor;

  // Authentic denim weft slub speckle (pale ecru weft peeking through indigo 3x1 twill)
  const weftSpeckle: any = smoothstep(0.62, 0.94, weaveH).mul(
    float(0.55).add(substrateValueNoise(uvCoord.mul(uWeaveScale.mul(0.28))).mul(0.45)),
  );
  const denimWeftLift: any = mix(
    vec3(0.0),
    baseColVec.mul(0.24).add(vec3(0.016, 0.018, 0.022)).mul(weftSpeckle),
    isDenim.mul(realismFactor),
  );

  // Subtle knit fuzz lift on raised yarn tops
  const knitTipLift: any = mix(
    vec3(0.0),
    baseColVec.mul(0.12).mul(smoothstep(0.58, 0.92, weaveH)),
    isKnit.mul(realismFactor),
  );

  const finalAlbedo: any = baseColVec
    .mul(clamp(weaveCavity.add(macroVar), 0.72, 1.18))
    .add(denimWeftLift)
    .add(knitTipLift)
    .mul(vtxTint);

  // Specular Anti-Aliasing: slightly increase roughness as micro-weave filters out at distance
  const aaRoughBoost: any = float(1.0).sub(weaveAA).mul(0.045).mul(isLeather.add(isMetal).clamp(0.0, 1.0));
  let roughBase: any = uRoughness;
  roughBase = mix(roughBase, clamp(uRoughness.mul(0.58), 0.24, 0.52), isLeather);
  roughBase = mix(roughBase, clamp(uRoughness, 0.68, 0.92), isRubber);
  roughBase = mix(roughBase, float(0.28), isMetal);

  const finalRoughness: any = clamp(
    roughBase
      .add(weaveH.sub(0.5).mul(mix(float(0.09), float(0.14), isLeather)).mul(realismFactor))
      .add(creaseH.sub(0.5).mul(0.04).mul(realismFactor))
      .add(aaRoughBoost),
    0.16,
    0.97,
  );

  const finalMetalness: any = mix(float(0.0), float(0.86), isMetal);

  // Charlie grazing microfiber sheen (plush on knit/cotton/wool, subtle on denim, off on leather/rubber/metal)
  const fabricSheenScale: any = isFabric.mul(mix(float(1.0), float(1.18), isKnit));
  const finalSheen: any = clamp(
    uSheen
      .mul(fabricSheenScale)
      .mul(mix(float(1.0), float(0.45), uStylized)),
    0.0,
    1.0,
  );
  // Sheen tint is a brightened, slightly desaturated version of fabric color (microfiber forward scatter)
  const luma: any = dot(baseColVec, vec3(0.2126, 0.7152, 0.0722));
  const sheenTint: any = mix(baseColVec, vec3(luma), float(0.32)).mul(0.65).add(vec3(0.28));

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
