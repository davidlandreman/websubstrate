import {
  Fn,
  abs,
  cameraViewMatrix,
  clamp,
  dot,
  float,
  floor,
  fract,
  length,
  max,
  mix,
  normalize,
  sin,
  smoothstep,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

/** Fast deterministic 2D -> [0, 1] GPU hash (Dave Hoskins style, zero texture reads). */
export const substrateHash21 = Fn(([p]: [any]) => {
  const p3 = fract(vec3(p.x, p.y, p.x).mul(0.1031)).toVar();
  p3.addAssign(dot(p3, p3.yzx.add(33.33)));
  return fract(p3.x.add(p3.y).mul(p3.z));
});

/** Smooth Hermite-interpolated 2D value noise in [0, 1]. */
export const substrateValueNoise = Fn(([p]: [any]) => {
  const i = floor(p);
  const f = fract(p);
  const u = f.mul(f).mul(vec2(3.0).sub(f.mul(2.0)));
  const a = substrateHash21(i);
  const b = substrateHash21(i.add(vec2(1.0, 0.0)));
  const c = substrateHash21(i.add(vec2(0.0, 1.0)));
  const d = substrateHash21(i.add(vec2(1.0, 1.0)));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
});

/** 3-octave fractional Brownian motion in [0, 1] for snow drifts, puddles, and asphalt patches. */
export const substrateFbm3 = Fn(([p]: [any]) => {
  const n0 = substrateValueNoise(p).mul(0.55);
  const n1 = substrateValueNoise(p.mul(2.07).add(vec2(13.4, 7.9))).mul(0.30);
  const n2 = substrateValueNoise(p.mul(4.19).add(vec2(29.1, 19.3))).mul(0.15);
  return n0.add(n1).add(n2);
});

/**
 * Ridged cellular/fractal hairline crack field in [0, 1] (1 = thin dark tar-sealed crack seam).
 * Used for weathered road asphalt variability without texture tiling artifacts.
 */
export const substrateCrackMask = Fn(([worldXZ]: [any]) => {
  // Warp domain slightly so cracks meander organically rather than forming straight grid lines
  const warp = vec2(
    substrateValueNoise(worldXZ.mul(0.55).add(vec2(4.2, 1.7))),
    substrateValueNoise(worldXZ.mul(0.55).add(vec2(11.8, 9.3))),
  )
    .sub(0.5)
    .mul(1.35);
  const p = worldXZ.mul(0.42).add(warp);
  const v1 = substrateValueNoise(p);
  const v2 = substrateValueNoise(p.mul(1.93).add(vec2(5.7, 14.1)));
  // Thin ridge along the 0.5 isoline of warped value noise
  const ridge1 = float(1.0).sub(smoothstep(0.0, 0.036, abs(v1.sub(0.5))));
  const ridge2 = float(1.0).sub(smoothstep(0.0, 0.028, abs(v2.sub(0.5)))).mul(0.65);
  // Modulate by macro patch mask so cracks cluster realistically in worn road zones
  const cluster = smoothstep(0.38, 0.72, substrateValueNoise(worldXZ.mul(0.11).add(vec2(2.3, 8.9))));
  return clamp(max(ridge1, ridge2).mul(cluster), 0.0, 1.0);
});

/**
 * Analytical wind-sculpted snow drift heightfield in [0, 1] at world XZ.
 * Combines broad rolling pillowy drifts with finer wind-rippled sastrugi ridges.
 */
export const substrateSnowDriftHeight = Fn(([worldXZ, windDirXZ]: [any, any]) => {
  // Align drift ripples perpendicular to wind direction
  const along = dot(worldXZ, windDirXZ);
  const across = worldXZ.x.mul(windDirXZ.y.negate()).add(worldXZ.y.mul(windDirXZ.x));
  const broad = substrateFbm3(worldXZ.mul(0.14).add(vec2(3.7, 11.2)));
  const sastrugi = substrateValueNoise(vec2(along.mul(0.48), across.mul(0.22)).add(vec2(19.3, 6.4)));
  const pillow = substrateValueNoise(worldXZ.mul(0.75).add(vec2(31.1, 4.8)));
  return clamp(broad.mul(0.56).add(sastrugi.mul(0.28)).add(pillow.mul(0.16)), 0.0, 1.0);
});

/**
 * Animated concentric raindrop ripple normal perturbation in XZ for wet puddles.
 * Returns a vec2 (dH/dx, dH/dz) ripple gradient.
 */
export const substrateRainRipples = Fn(([worldXZ, time, intensity]: [any, any, any]) => {
  const evalLayer = (p: any, tShift: any, scale: number) => {
    const scaled = p.mul(scale);
    const cell = floor(scaled);
    const local = fract(scaled).sub(0.5);
    const rnd = substrateHash21(cell);
    const rnd2 = substrateHash21(cell.add(vec2(17.3, 9.1)));

    const center = vec2(rnd.sub(0.5).mul(0.46), rnd2.sub(0.5).mul(0.46));
    const offset = local.sub(center);
    const r = length(offset);

    const phase = fract(time.mul(1.15).add(rnd.mul(4.7)).add(tShift));
    const ringRadius = phase.mul(0.45);
    const ringDist = abs(r.sub(ringRadius));
    const envelope = float(1.0).sub(smoothstep(0.0, 0.12, ringDist));
    const fade = float(1.0).sub(phase).mul(smoothstep(0.03, 0.16, phase));
    const wave = sin(r.sub(ringRadius).mul(32.0)).mul(envelope).mul(fade);

    const dir = offset.div(max(r, float(0.002)));
    return dir.mul(wave);
  };

  const layerA = evalLayer(worldXZ, float(0.0), 1.35);
  const layerB = evalLayer(worldXZ.add(vec2(7.3, 13.7)), float(0.52), 2.05);
  return layerA.add(layerB.mul(0.65)).mul(intensity).mul(0.22);
});

/**
 * Convert a world-space XZ height gradient (dH/dx, dH/dz) into a perturbed view-space normal.
 */
export function gradientToViewNormal(gradXZ: any, strength: any): any {
  const worldN = normalize(vec3(gradXZ.x.negate().mul(strength), float(1.0), gradXZ.y.negate().mul(strength)));
  return normalize(cameraViewMatrix.mul(vec4(worldN, 0.0)).xyz);
}
