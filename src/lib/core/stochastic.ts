import {
  Fn,
  If,
  abs,
  dFdx,
  dFdy,
  dot,
  float,
  floor,
  fract,
  max,
  min,
  mix,
  normalize,
  pow,
  smoothstep,
  step,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

/** Deterministic 2D -> [0, 1] hash for stochastic tile cell randomization. */
const stochasticHash21 = Fn(([p]: [any]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, p3.yzx.add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
}).setLayout({
  name: 'substrateStochasticHash21',
  type: 'float',
  inputs: [{ name: 'p', type: 'vec2' }],
});

/** Deterministic 2D -> [0, 1]^2 hash for per-cell UV offsets. */
const stochasticHash22 = Fn(([p]: [any]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(vec3(0.1031, 0.1030, 0.0973))).toVar();
  p3.addAssign(dot(p3, p3.yzx.add(33.33)));
  return fract(vec2(p3.x.add(p3.x), p3.y.add(p3.z)).mul(vec2(p3.z, p3.y)));
}).setLayout({
  name: 'substrateStochasticHash22',
  type: 'vec2',
  inputs: [{ name: 'p', type: 'vec2' }],
});

/** Exact 90-degree quadrant rotation (q = 0, 1, 2, 3) preserving sharp mip gradients. */
const rotQuad2 = Fn(([v, q]: [any, any]) => {
  const out = vec2(v).toVar();
  If(q.greaterThan(0.5).and(q.lessThan(1.5)), () => {
    out.assign(vec2(v.y.negate(), v.x));
  })
    .ElseIf(q.greaterThan(1.5).and(q.lessThan(2.5)), () => {
      out.assign(v.negate());
    })
    .ElseIf(q.greaterThan(2.5), () => {
      out.assign(vec2(v.y, v.x.negate()));
    });
  return out;
}).setLayout({
  name: 'substrateRotQuad2',
  type: 'vec2',
  inputs: [
    { name: 'v', type: 'vec2' },
    { name: 'q', type: 'float' },
  ],
});

/** Inverse 90-degree quadrant rotation for restoring tangent-space normal XY orientation. */
const invRotQuad2 = Fn(([v, q]: [any, any]) => {
  const out = vec2(v).toVar();
  If(q.greaterThan(0.5).and(q.lessThan(1.5)), () => {
    out.assign(vec2(v.y, v.x.negate()));
  })
    .ElseIf(q.greaterThan(1.5).and(q.lessThan(2.5)), () => {
      out.assign(v.negate());
    })
    .ElseIf(q.greaterThan(2.5), () => {
      out.assign(vec2(v.y.negate(), v.x));
    });
  return out;
}).setLayout({
  name: 'substrateInvRotQuad2',
  type: 'vec2',
  inputs: [
    { name: 'v', type: 'vec2' },
    { name: 'q', type: 'float' },
  ],
});

/**
 * Precomputed 3-tap Heitz & Burley hexagonal stochastic tiling coordinates,
 * cell quadrant rotations, barycentric blend weights, and analytical UV derivatives.
 */
export interface StochasticTilingNodes {
  readonly baseUv: any;
  readonly uv1: any;
  readonly uv2: any;
  readonly uv3: any;
  readonly q1: any;
  readonly q2: any;
  readonly q3: any;
  readonly w: any;
  readonly ddx: any;
  readonly ddy: any;
  readonly ddx1: any;
  readonly ddy1: any;
  readonly ddx2: any;
  readonly ddy2: any;
  readonly ddx3: any;
  readonly ddy3: any;
  /** Optional pop-free distance LOD blend factor `[0 = full 3-tap, 1 = fast 1-tap baseUv]`. */
  readonly singleTapBlend?: any;
}

export interface StochasticLodOptions {
  /** Camera distance node in meters (e.g. `length(cameraPosition.sub(positionWorld))`). */
  readonly camDist: any;
  /** Uniform distance in meters where 3-tap collapses cleanly to 1-tap (`<= 0` disables LOD). */
  readonly uSingleTapDist: any;
}

/**
 * Builds a 3-tap hexagonal simplex stochastic tiling lookup from any 2D UV or world-XZ coordinate.
 * Eliminates visible periodic texture repetition on large continuous surfaces (snowfields, asphalt,
 * grass, dirt, rock) while preserving razor-sharp mipmap filtering via explicit `.grad(...)` derivatives.
 *
 * When `lod` is supplied, smoothly transitions from 3-tap stochastic tiling to a single mipmapped
 * `baseUv` fetch over `[0.65 * uSingleTapDist, uSingleTapDist]`, cutting distant texture fetches by 3×
 * with zero visual popping!
 */
export function buildStochasticTiling(
  baseUv: any,
  cellFrequency = 0.72,
  lod?: StochasticLodOptions,
): StochasticTilingNodes {
  const p = baseUv.mul(cellFrequency);
  const skew = vec2(p.x.sub(p.y.mul(0.57735027)), p.y.mul(1.15470054));
  const cell = floor(skew);
  const f = fract(skew);

  const v1 = cell;
  const xGeY = step(f.y, f.x);
  const v2 = cell.add(vec2(xGeY, float(1.0).sub(xGeY)));
  const v3 = cell.add(vec2(1.0, 1.0));

  const wRaw = vec3(float(1.0).sub(max(f.x, f.y)), abs(f.x.sub(f.y)), min(f.x, f.y));
  const wSharp = pow(max(wRaw, vec3(0.0001)), vec3(3.0));
  const w = wSharp.div(wSharp.x.add(wSharp.y).add(wSharp.z)).toVar();

  const q1 = floor(stochasticHash21(v1.add(vec2(17.3, 9.1))).mul(4.0)).toVar();
  const q2 = floor(stochasticHash21(v2.add(vec2(17.3, 9.1))).mul(4.0)).toVar();
  const q3 = floor(stochasticHash21(v3.add(vec2(17.3, 9.1))).mul(4.0)).toVar();

  const uv1 = rotQuad2(baseUv, q1).add(stochasticHash22(v1).mul(4.13)).toVar();
  const uv2 = rotQuad2(baseUv, q2).add(stochasticHash22(v2).mul(4.13)).toVar();
  const uv3 = rotQuad2(baseUv, q3).add(stochasticHash22(v3).mul(4.13)).toVar();

  const ddx = dFdx(baseUv).toVar();
  const ddy = dFdy(baseUv).toVar();

  const ddx1 = rotQuad2(ddx, q1).toVar();
  const ddy1 = rotQuad2(ddy, q1).toVar();
  const ddx2 = rotQuad2(ddx, q2).toVar();
  const ddy2 = rotQuad2(ddy, q2).toVar();
  const ddx3 = rotQuad2(ddx, q3).toVar();
  const ddy3 = rotQuad2(ddy, q3).toVar();

  const singleTapBlend = lod
    ? smoothstep(lod.uSingleTapDist.mul(0.65), max(lod.uSingleTapDist, float(1.0)), lod.camDist)
        .mul(step(float(0.5), lod.uSingleTapDist))
        .toVar()
    : undefined;

  return {
    baseUv,
    uv1,
    uv2,
    uv3,
    q1,
    q2,
    q3,
    w,
    ddx,
    ddy,
    ddx1,
    ddy1,
    ddx2,
    ddy2,
    ddx3,
    ddy3,
    singleTapBlend,
  };
}

/**
 * Samples an albedo, roughness, height, or mask `TextureNode` using 3-tap hexagonal stochastic tiling
 * with exact rotated screen-space derivatives (zero mip seams across cell boundaries).
 * Automatically collapses to a single mipmapped fetch beyond `uSingleTapDist` when LOD is configured!
 */
export function sampleStochastic(texNode: any, tile: StochasticTilingNodes): any {
  if (!tile.singleTapBlend) {
    const c1 = texNode.sample(tile.uv1).grad(tile.ddx1, tile.ddy1);
    const c2 = texNode.sample(tile.uv2).grad(tile.ddx2, tile.ddy2);
    const c3 = texNode.sample(tile.uv3).grad(tile.ddx3, tile.ddy3);
    return c1.mul(tile.w.x).add(c2.mul(tile.w.y)).add(c3.mul(tile.w.z));
  }

  return Fn(() => {
    const out = vec4(0.0).toVar();
    If(tile.singleTapBlend.greaterThan(float(0.995)), () => {
      out.assign(texNode.sample(tile.baseUv).grad(tile.ddx, tile.ddy));
    }).Else(() => {
      const c1 = texNode.sample(tile.uv1).grad(tile.ddx1, tile.ddy1);
      const c2 = texNode.sample(tile.uv2).grad(tile.ddx2, tile.ddy2);
      const c3 = texNode.sample(tile.uv3).grad(tile.ddx3, tile.ddy3);
      const stoch = c1.mul(tile.w.x).add(c2.mul(tile.w.y)).add(c3.mul(tile.w.z));
      If(tile.singleTapBlend.greaterThan(float(0.005)), () => {
        const single = texNode.sample(tile.baseUv).grad(tile.ddx, tile.ddy);
        out.assign(mix(stoch, single, tile.singleTapBlend));
      }).Else(() => {
        out.assign(stoch);
      });
    });
    return out;
  })();
}

/**
 * Samples a tangent-space OpenGL normal map `TextureNode` using 3-tap hexagonal stochastic tiling,
 * inverse-rotating each tap's XY normal vector back into the unrotated tangent frame.
 * Returns a unit tangent-space `vec3` in `[-1, 1]`, with automatic 3-tap -> 1-tap distance LOD!
 */
export function sampleStochasticNormalTS(texNode: any, tile: StochasticTilingNodes): any {
  if (!tile.singleTapBlend) {
    const n1Raw = texNode.sample(tile.uv1).grad(tile.ddx1, tile.ddy1).xyz.mul(2.0).sub(1.0);
    const n2Raw = texNode.sample(tile.uv2).grad(tile.ddx2, tile.ddy2).xyz.mul(2.0).sub(1.0);
    const n3Raw = texNode.sample(tile.uv3).grad(tile.ddx3, tile.ddy3).xyz.mul(2.0).sub(1.0);

    const n1 = vec3(invRotQuad2(n1Raw.xy, tile.q1), n1Raw.z);
    const n2 = vec3(invRotQuad2(n2Raw.xy, tile.q2), n2Raw.z);
    const n3 = vec3(invRotQuad2(n3Raw.xy, tile.q3), n3Raw.z);

    return normalize(n1.mul(tile.w.x).add(n2.mul(tile.w.y)).add(n3.mul(tile.w.z)));
  }

  return Fn(() => {
    const out = vec3(0.0, 0.0, 1.0).toVar();
    If(tile.singleTapBlend.greaterThan(float(0.995)), () => {
      out.assign(normalize(texNode.sample(tile.baseUv).grad(tile.ddx, tile.ddy).xyz.mul(2.0).sub(1.0)));
    }).Else(() => {
      const n1Raw = texNode.sample(tile.uv1).grad(tile.ddx1, tile.ddy1).xyz.mul(2.0).sub(1.0);
      const n2Raw = texNode.sample(tile.uv2).grad(tile.ddx2, tile.ddy2).xyz.mul(2.0).sub(1.0);
      const n3Raw = texNode.sample(tile.uv3).grad(tile.ddx3, tile.ddy3).xyz.mul(2.0).sub(1.0);
      const n1 = vec3(invRotQuad2(n1Raw.xy, tile.q1), n1Raw.z);
      const n2 = vec3(invRotQuad2(n2Raw.xy, tile.q2), n2Raw.z);
      const n3 = vec3(invRotQuad2(n3Raw.xy, tile.q3), n3Raw.z);
      const stoch = normalize(n1.mul(tile.w.x).add(n2.mul(tile.w.y)).add(n3.mul(tile.w.z)));
      If(tile.singleTapBlend.greaterThan(float(0.005)), () => {
        const single: any = normalize(texNode.sample(tile.baseUv).grad(tile.ddx, tile.ddy).xyz.mul(2.0).sub(1.0));
        out.assign(normalize(mix(stoch, single, tile.singleTapBlend)));
      }).Else(() => {
        out.assign(stoch);
      });
    });
    return out;
  })();
}

/**
 * Samples a tangent-space normal map `TextureNode` with 3-tap hexagonal stochastic tiling
 * and returns a `[0, 1]`-encoded `vec3` ready to pass directly into Three.js TSL `normalMap(...)`.
 */
export function sampleStochasticNormal(texNode: any, tile: StochasticTilingNodes): any {
  return sampleStochasticNormalTS(texNode, tile).mul(0.5).add(0.5);
}
