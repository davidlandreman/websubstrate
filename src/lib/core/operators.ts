import { clamp, float, mix, normalize, smoothstep, vec3 } from 'three/tsl';

/**
 * UE5 Substrate-inspired physical BSDF Slab state evaluated in TSL.
 *
 * Every surface and modifier (road wear, rain wetness/puddles, snow accumulation,
 * fallen leaves, grime, clearcoat) operates on this uniform Slab contract so layers
 * compose cleanly in any order on both Three.js NodeMaterials and Webnite meshes.
 */
export interface SubstrateSlab {
  /** Linear-space base diffuse/F0 albedo RGB (`vec3` TSL node). */
  readonly albedo: any;
  /** Surface microfacet roughness in [0.02, 1.0] (`float` TSL node). */
  readonly roughness: any;
  /** Metallic conductor factor in [0, 1] (`float` TSL node). */
  readonly metalness: any;
  /** View-space surface normal (`vec3` TSL node, normalized). */
  readonly normalView: any;
  /** Normalized surface micro-height in [0, 1] used by Height-Lerp operators (`float` TSL node). */
  readonly height: any;
  /** Additive emissive radiance RGB (`vec3` TSL node, optional). */
  readonly emissive?: any;
  /** Optional vertical vertex displacement in world meters (`float` TSL node). */
  readonly displacementY?: any;
}

export interface VerticalLayerOptions {
  /**
   * Beer-Lambert-inspired absorption factor for thin translucent coats (e.g. wet water film).
   * When > 0, darkens the underlying porous substrate smoothly as `coverage` rises before
   * transitioning to opaque top-layer albedo.
   */
  readonly transmittanceDarken?: any;
  /** Extra normal blend weight multiplier (defaults to 1.0). */
  readonly normalBlendScale?: any;
}

/**
 * Smoothly blend two view-space normals while keeping unit length.
 */
export function blendViewNormals(nA: any, nB: any, weight: any): any {
  const blended: any = mix(vec3(nA), vec3(nB), clamp(float(weight), 0.0, 1.0));
  return normalize(blended);
}

/**
 * Substrate Horizontal Blend operator: linearly combines two physical BSDF slabs
 * side-by-side according to `weight in [0, 1]` (0 = slabA, 1 = slabB).
 */
export function horizontalBlend(
  slabA: SubstrateSlab,
  slabB: SubstrateSlab,
  weight: any,
): SubstrateSlab {
  const w = clamp(weight, 0.0, 1.0);
  return {
    albedo: mix(slabA.albedo, slabB.albedo, w),
    roughness: mix(slabA.roughness, slabB.roughness, w),
    metalness: mix(slabA.metalness, slabB.metalness, w),
    normalView: blendViewNormals(slabA.normalView, slabB.normalView, w),
    height: mix(slabA.height, slabB.height, w),
    emissive:
      slabA.emissive || slabB.emissive
        ? mix(slabA.emissive ?? vec3(0.0), slabB.emissive ?? vec3(0.0), w)
        : undefined,
    displacementY:
      slabA.displacementY || slabB.displacementY
        ? mix(slabA.displacementY ?? float(0.0), slabB.displacementY ?? float(0.0), w)
        : undefined,
  };
}

/**
 * Substrate Height-Lerp operator: transitions crisply between two slabs using their
 * micro-heights (`slabA.height` vs `slabB.height`) so puddles pool in low depressions,
 * snow catches crevices first, and asphalt patches show sharp aggregate seams.
 */
export function heightLerp(
  slabA: SubstrateSlab,
  slabB: SubstrateSlab,
  weight: any,
  contrast = 0.12,
): { slab: SubstrateSlab; mask: any } {
  const w = clamp(weight, 0.0, 1.0);
  const c = float(Math.max(0.01, contrast));
  const hDiff = slabB.height.sub(slabA.height).mul(0.5).add(0.5);
  const threshold = float(1.0).sub(w);
  const rawMask = smoothstep(threshold.sub(c), threshold.add(c), hDiff);
  // Guarantee exact 0 when w=0 and exact 1 when w=1
  const mask = clamp(rawMask.mul(smoothstep(0.0, 0.04, w)).add(smoothstep(0.96, 1.0, w)), 0.0, 1.0);
  return {
    slab: horizontalBlend(slabA, slabB, mask),
    mask,
  };
}

/**
 * Substrate Vertical Layering operator: physically coats `bottom` with `top` according to
 * `coverage in [0, 1]`, optionally darkening porous bottom albedo through a thin coat
 * (e.g. wet rain film) before blending into the top slab's albedo, roughness, normal & height.
 */
export function verticalLayer(
  top: SubstrateSlab,
  bottom: SubstrateSlab,
  coverage: any,
  opts?: VerticalLayerOptions,
): SubstrateSlab {
  const cov = clamp(coverage, 0.0, 1.0);
  const baseAlbedo = opts?.transmittanceDarken
    ? bottom.albedo.mul(float(1.0).sub(clamp(opts.transmittanceDarken, 0.0, 0.72)))
    : bottom.albedo;
  const normalW = opts?.normalBlendScale ? clamp(cov.mul(opts.normalBlendScale), 0.0, 1.0) : cov;

  return {
    albedo: mix(baseAlbedo, top.albedo, cov),
    roughness: mix(bottom.roughness, top.roughness, cov),
    metalness: mix(bottom.metalness, top.metalness, cov),
    normalView: blendViewNormals(bottom.normalView, top.normalView, normalW),
    height: mix(bottom.height, top.height, cov),
    emissive:
      top.emissive || bottom.emissive
        ? mix(bottom.emissive ?? vec3(0.0), top.emissive ?? vec3(0.0), cov)
        : undefined,
    displacementY:
      top.displacementY || bottom.displacementY
        ? (bottom.displacementY ?? float(0.0)).add((top.displacementY ?? float(0.0)).mul(cov))
        : undefined,
  };
}
