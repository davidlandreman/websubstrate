import {
  Break,
  Fn,
  If,
  Loop,
  abs,
  cameraPosition,
  cameraViewMatrix,
  clamp,
  dFdx,
  dFdy,
  dot,
  float,
  floor,
  int,
  ivec2,
  length,
  max,
  mix,
  normalWorldGeometry,
  normalize,
  positionWorld,
  select,
  smoothstep,
  step,
  struct,
  textureLoad,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { substrateFbm3, substrateValueNoise } from '../core/noise';
import { blendViewNormals, type SubstrateSlab } from '../core/operators';
import type { WorldDecalResources, WorldDecalSystem } from '../fields/WorldDecalSystem';
import type { WorldSurfaceField } from '../fields/WorldSurfaceField';

export interface DecalEvalParams {
  readonly decals: WorldDecalSystem;
  readonly field: WorldSurfaceField;
  readonly uRoadWear: any;
  readonly uEnabled: any;
  readonly uSunDir?: any;
  readonly uSunIntensity?: any;
  /** Distance (m) where decal POM & directional micro-shadows fade & skip (default 38). */
  readonly uDecalReliefMax?: any;
  /** Distance (m) where Pass-2 decal normal perturbation fades & skips (default 65). */
  readonly uDecalNormalMax?: any;
  /** Distance (m) where Pass-1 projected decals fade & early-out completely (`<= 0` = infinite, default 160). */
  readonly uDecalCullMax?: any;
  readonly receiveDecals: boolean;
}

export interface DecalEvaluation {
  readonly slab: SubstrateSlab;
  /** Accumulated decal coverage mask in `[0, 1]` (for debug visualization). */
  readonly decalMask: any;
}

const DecalSurfaceStruct = struct(
  {
    albedo: 'vec3',
    rmhMask: 'vec4',
  },
  'SubstrateDecalSurface',
);

/** Computes `(colBase, row)` inside the unified `WorldDecalSystem.dataTexture` for decal `idx`. */
function decalTexelOrigin(idx: any, res: WorldDecalResources): { colBase: any; row: any } {
  const rowOff = idx.div(int(res.decalsPerRow));
  const colSlot = idx.sub(rowOff.mul(int(res.decalsPerRow)));
  return {
    colBase: colSlot.mul(int(res.texelsPerDecal)),
    row: int(res.gridRes).add(rowOff),
  };
}

/**
 * Evaluates Steep Parallax Occlusion Mapping (POM) + linear refinement in `[0, 1]` decal UV space
 * driven by `rmhAtlas.r` (`1.0` = top surface flush with road, `0.0` = recessed depth `parallaxDepth` m).
 *
 * Only executes inside `If(parallaxDepth > 0.001 && uHasRmhAtlas > 0.5)` so flat painted road markings
 * pay ZERO parallax overhead, while manholes, storm drain grates, and tar patches exhibit true 3D depth!
 */
function applyDecalParallaxUv(
  uNorm: any,
  vNorm: any,
  parallaxDepth: any,
  tBounds: any,
  tXform: any,
  isWallMode: any,
  tUvRect: any,
  atlasDdx: any,
  atlasDdy: any,
  viewDirWorld: any,
  wNorm: any,
  camDist: any,
  reliefMaxDist: any,
  res: WorldDecalResources,
): { pomU: any; pomV: any } {
  const pomU = float(uNorm).toVar();
  const pomV = float(vNorm).toVar();

  const distFade = float(1.0).sub(smoothstep(reliefMaxDist.mul(0.48), max(reliefMaxDist, float(1.0)), camDist));
  const rawDepth = parallaxDepth.mul(distFade);

  If(rawDepth.greaterThan(float(0.001)).and(res.uHasRmhAtlas.greaterThan(float(0.5))), () => {
    const startAtlasUv = vec2(
      tUvRect.x.add(clamp(uNorm, float(0.002), float(0.998)).mul(tUvRect.z)),
      tUvRect.y.add(clamp(vNorm, float(0.002), float(0.998)).mul(tUvRect.w)),
    );
    // Gate parallax depth by initial decal opacity so outer silhouette borders stay razor-crisp
    const startAlpha = res.albedoAtlasNode.sample(startAtlasUv).grad(atlasDdx, atlasDdy).a;
    const effDepth = rawDepth.mul(smoothstep(float(0.08), float(0.45), startAlpha));

    If(effDepth.greaterThan(float(0.001)), () => {
      const cosY = tXform.z;
      const sinY = tXform.w;
      // Project surface->camera view vector into decal local tangent basis:
      // Ground: T (+U) = (cosY, 0, -sinY), B (+V) = (sinY, 0, cosY)
      // Wall:   T (+U) = (cosY, 0, -sinY), B (+V) = (0, 1, 0)
      const vLocX = viewDirWorld.x.mul(cosY).sub(viewDirWorld.z.mul(sinY));
      const vLocZGround = viewDirWorld.x.mul(sinY).add(viewDirWorld.z.mul(cosY));
      const vLocV = select(isWallMode, viewDirWorld.y, vLocZGround);
      const invSpanV = select(isWallMode, tBounds.w.mul(0.5), tXform.y.mul(0.5));
      const vLocN = max(dot(viewDirWorld, wNorm), float(0.24));

      // Ray marches along -V into recessed decal depth
      const duTotal = vLocX.div(vLocN).negate().mul(effDepth).mul(tXform.x.mul(0.5));
      const dvTotal = vLocV.div(vLocN).negate().mul(effDepth).mul(invSpanV);

      const stepsF = float(6.0);
      const layerStep = float(1.0).div(stepsF);
      const duStep = duTotal.mul(layerStep);
      const dvStep = dvTotal.mul(layerStep);

      const curU = float(uNorm).toVar();
      const curV = float(vNorm).toVar();
      const curLayer = float(1.0).toVar();

      const curH = float(res.rmhAtlasNode.sample(startAtlasUv).grad(atlasDdx, atlasDdy).r).toVar();
      const prevH = float(curH).toVar();
      const prevU = float(curU).toVar();
      const prevV = float(curV).toVar();
      const prevLayer = float(1.0).toVar();

      Loop(int(6), () => {
        If(curH.greaterThanEqual(curLayer), () => {
          Break();
        });
        prevU.assign(curU);
        prevV.assign(curV);
        prevH.assign(curH);
        prevLayer.assign(curLayer);

        curU.addAssign(duStep);
        curV.addAssign(dvStep);
        curLayer.subAssign(layerStep);

        const stepUv = vec2(
          tUvRect.x.add(clamp(curU, float(0.002), float(0.998)).mul(tUvRect.z)),
          tUvRect.y.add(clamp(curV, float(0.002), float(0.998)).mul(tUvRect.w)),
        );
        curH.assign(res.rmhAtlasNode.sample(stepUv).grad(atlasDdx, atlasDdy).r);
      });

      // Linear intersection refinement eliminates discrete layer stair-stepping
      const afterD = curH.sub(curLayer);
      const beforeD = prevLayer.sub(prevH);
      const denom = max(afterD.add(beforeD), float(0.0001));
      const tBlend = clamp(afterD.div(denom), float(0.0), float(1.0));
      pomU.assign(clamp(mix(curU, prevU, tBlend), float(0.002), float(0.998)));
      pomV.assign(clamp(mix(curV, prevV, tBlend), float(0.002), float(0.998)));
    });
  });

  return { pomU, pomV };
}

/**
 * Evaluates world-space projected PBR decals directly on top of a `SubstrateSlab` BEFORE
 * rain wetness/puddles and 3D snow accumulation.
 *
 * Features:
 *   - Built-in **64×64 2D spatial acceleration grid** packed inside `WorldDecalSystem.dataTexture`
 *     (O(1) cell lookup; 0 iterations outside decals, 1–4 iterations under decals)
 *   - Optional **6-step Steep Parallax Occlusion Mapping (POM)** driven by `rmh.r` height for
 *     true 3D perspective depth on cast-iron manholes, recessed storm drains, and tar patches
 *   - **Directional heightfield micro-self-shadowing & recessed cavity AO** driven by live sun direction
 */
export function evaluateProjectedDecals(
  baseSlab: SubstrateSlab,
  params: DecalEvalParams,
  options?: { skipNormal?: boolean },
): DecalEvaluation {
  if (!params.receiveDecals) {
    return { slab: baseSlab, decalMask: float(0.0) };
  }

  const res = params.decals.resources;
  const gridResF = float(res.gridRes);
  const maxCellF = float(res.gridRes - 1);
  const reliefMaxDist = params.uDecalReliefMax ?? float(38.0);
  const cullMaxDist = params.uDecalCullMax ?? float(160.0);

  // Pass 1 (Fragment sub-build): Albedo, Roughness, Metalness, Micro-Height, Micro-Shadow & Decal Mask
  const surfResult = Fn(() => {
    const wp = positionWorld;
    const wNorm = normalWorldGeometry;
    const dpdx = dFdx(wp).toVar();
    const dpdy = dFdy(wp).toVar();

    const outAlbedo = vec3(baseSlab.albedo).toVar();
    const outRough = float(baseSlab.roughness).toVar();
    const outMetal = float(baseSlab.metalness).toVar();
    const outHeight = float(baseSlab.height).toVar();
    const outMask = float(0.0).toVar();

    const toCam = cameraPosition.sub(wp);
    const camDist = length(toCam).toVar();
    const withinCull = cullMaxDist.lessThanEqual(float(0.5)).or(camDist.lessThan(cullMaxDist));

    const gx = wp.x.sub(res.uGridBounds.x).mul(res.uGridBounds.z);
    const gz = wp.z.sub(res.uGridBounds.y).mul(res.uGridBounds.w);
    const inGrid = params.uEnabled
      .greaterThan(0.5)
      .and(res.uHasAtlas.greaterThan(0.5))
      .and(res.uDecalCount.greaterThan(int(0)))
      .and(withinCull)
      .and(gx.greaterThanEqual(float(0.0)))
      .and(gx.lessThan(float(1.0)))
      .and(gz.greaterThanEqual(float(0.0)))
      .and(gz.lessThan(float(1.0)));

    If(inGrid, () => {
      const cx = int(clamp(floor(gx.mul(gridResF)), float(0.0), maxCellF));
      const cz = int(clamp(floor(gz.mul(gridResF)), float(0.0), maxCellF));
      const cell = textureLoad(res.dataTexture, ivec2(cx, cz)).toVar();
      const isOverflow = cell.w.lessThan(float(-1.5));

      If(cell.x.greaterThanEqual(float(-0.5)).or(isOverflow), () => {
        const tireWear = clamp(params.field.sampleNode(wp.xz).y, 0.0, 1.0).toVar();
        const scuffNoise = substrateFbm3(wp.xz.mul(3.6).add(vec2(7.3, 19.1))).toVar();
        const isGroundFace = smoothstep(float(0.55), float(0.78), wNorm.y).toVar();
        const isWallFace = float(1.0).sub(smoothstep(float(0.25), float(0.55), abs(wNorm.y))).toVar();
        const viewDir = toCam.div(max(camDist, float(0.001))).toVar();

        const iterCount = select(isOverflow, res.uDecalCount, int(4));
        Loop(iterCount, ({ i }) => {
          const k = int(i);
          const slotF = float(-1.0).toVar();
          If(isOverflow, () => {
            slotF.assign(float(k));
          })
            .ElseIf(k.equal(int(0)), () => {
              slotF.assign(cell.x);
            })
            .ElseIf(k.equal(int(1)), () => {
              slotF.assign(cell.y);
            })
            .ElseIf(k.equal(int(2)), () => {
              slotF.assign(cell.z);
            })
            .Else(() => {
              slotF.assign(cell.w);
            });

          If(slotF.lessThan(float(-0.5)), () => {
            Break();
          });

          const idx = int(slotF.add(0.5));
          const { colBase, row } = decalTexelOrigin(idx, res);

          const tBounds = textureLoad(res.dataTexture, ivec2(colBase, row));
          const vNormDist = abs(wp.y.sub(tBounds.y)).mul(tBounds.w);

          If(vNormDist.lessThan(float(1.0)), () => {
            const tXform = textureLoad(res.dataTexture, ivec2(colBase.add(int(1)), row));
            const dx = wp.x.sub(tBounds.x);
            const dz = wp.z.sub(tBounds.z);
            const cosY = tXform.z;
            const sinY = tXform.w;

            const lx = dx.mul(cosY).sub(dz.mul(sinY));
            const lz = dx.mul(sinY).add(dz.mul(cosY));
            const uNorm = lx.mul(tXform.x).mul(0.5).add(0.5);
            const zNorm = lz.mul(tXform.y).mul(0.5).add(0.5);

            const inBox = uNorm
              .greaterThan(float(0.0))
              .and(uNorm.lessThan(float(1.0)))
              .and(zNorm.greaterThan(float(0.0)))
              .and(zNorm.lessThan(float(1.0)));

            If(inBox, () => {
              const tUvRect = textureLoad(res.dataTexture, ivec2(colBase.add(int(2)), row));
              const tTint = textureLoad(res.dataTexture, ivec2(colBase.add(int(3)), row));
              const tPbr = textureLoad(res.dataTexture, ivec2(colBase.add(int(4)), row));
              const tRelief = textureLoad(res.dataTexture, ivec2(colBase.add(int(5)), row));

              const isWallMode = tPbr.z.greaterThan(float(0.5)).and(tPbr.z.lessThan(float(1.5)));
              const wallFacing = smoothstep(
                float(0.28),
                float(0.68),
                wNorm.x.mul(sinY).add(wNorm.z.mul(cosY)),
              );
              const surfMask = float(1.0).toVar();
              If(tPbr.z.lessThan(0.5), () => {
                surfMask.assign(isGroundFace);
              }).ElseIf(isWallMode, () => {
                surfMask.assign(isWallFace.mul(wallFacing));
              });

              const vNormWall = wp.y.sub(tBounds.y).mul(tBounds.w).mul(0.5).add(0.5);
              const vNorm = select(isWallMode, vNormWall, zNorm);
              const wallDepthNorm = abs(lz).mul(tXform.y);
              const vFade = select(
                isWallMode,
                float(1.0).sub(smoothstep(float(0.60), float(1.0), wallDepthNorm)),
                float(1.0).sub(smoothstep(float(0.65), float(1.0), vNormDist)),
              );

              const dLxDx = dpdx.x.mul(cosY).sub(dpdx.z.mul(sinY));
              const dLzDx = dpdx.x.mul(sinY).add(dpdx.z.mul(cosY));
              const dLxDy = dpdy.x.mul(cosY).sub(dpdy.z.mul(sinY));
              const dLzDy = dpdy.x.mul(sinY).add(dpdy.z.mul(cosY));
              const scaleU = tXform.x.mul(0.5).mul(tUvRect.z);
              const scaleVGround = tXform.y.mul(0.5).mul(tUvRect.w);
              const scaleVWall = tBounds.w.mul(0.5).mul(tUvRect.w);
              const atlasDdx = vec2(
                dLxDx.mul(scaleU),
                select(isWallMode, dpdx.y.mul(scaleVWall), dLzDx.mul(scaleVGround)),
              );
              const atlasDdy = vec2(
                dLxDy.mul(scaleU),
                select(isWallMode, dpdy.y.mul(scaleVWall), dLzDy.mul(scaleVGround)),
              );

              // Per-decal + global distance fade & early-out before any atlas texture fetches!
              const perMax = tRelief.w;
              const effMaxDist = select(
                perMax.greaterThan(float(0.5)),
                select(cullMaxDist.greaterThan(float(0.5)), select(perMax.lessThan(cullMaxDist), perMax, cullMaxDist), perMax),
                cullMaxDist,
              );
              const distFadeAlpha = select(
                effMaxDist.greaterThan(float(0.5)),
                float(1.0).sub(smoothstep(effMaxDist.mul(0.72), effMaxDist, camDist)),
                float(1.0),
              );

              If(distFadeAlpha.greaterThan(float(0.004)), () => {
                // True 3D Steep Parallax Occlusion Mapping (only runs within reliefMaxDist when parallaxDepth > 0!)
                const { pomU, pomV } = applyDecalParallaxUv(
                  uNorm,
                  vNorm,
                  tRelief.x,
                  tBounds,
                  tXform,
                  isWallMode,
                  tUvRect,
                  atlasDdx,
                  atlasDdy,
                  viewDir,
                  wNorm,
                  camDist,
                  reliefMaxDist,
                  res,
                );

                const atlasUv = vec2(
                  tUvRect.x.add(pomU.mul(tUvRect.z)),
                  tUvRect.y.add(pomV.mul(tUvRect.w)),
                );

                const albSample = res.albedoAtlasNode.sample(atlasUv).grad(atlasDdx, atlasDdy);

                // Organic GTA/AAA traffic wear on road paint (skipped for wear-resistant iron manholes, drains & cracks!):
                const wearable = float(1.0).sub(tPbr.w).mul(params.uRoadWear);
                const flakeDetail = substrateValueNoise(wp.xz.mul(16.5).add(vec2(31.7, 11.3)));
                const stoneRelief = smoothstep(float(0.24), float(0.86), baseSlab.height);
                const flakeSignal = stoneRelief
                  .mul(0.42)
                  .add(scuffNoise.mul(0.36))
                  .add(flakeDetail.mul(0.24));
                const wearCutThreshold = float(1.0).sub(
                  wearable.mul(float(0.50).add(tireWear.mul(0.22))),
                );
                const wearActive = smoothstep(float(0.02), float(0.18), wearable);
                const flakeOff = smoothstep(
                  wearCutThreshold.sub(float(0.065)),
                  wearCutThreshold.add(float(0.065)),
                  flakeSignal,
                ).mul(wearActive);
                const flakeKeep = float(1.0).sub(flakeOff);

                // Progressive wear-driven onset: 0 = permanent; >0 = smooth fade; <0 = binary 0%/100% opaque snap!
                const rawThresh = tRelief.z;
                const absThresh = abs(rawThresh);
                const smoothOnset = smoothstep(
                  absThresh,
                  clamp(absThresh.add(float(0.18)), float(0.08), float(1.0)),
                  params.uRoadWear,
                );
                const hardOnset = step(absThresh, params.uRoadWear);
                const isHard = step(rawThresh, float(-0.001));
                const wearScale = mix(
                  float(1.0),
                  mix(smoothOnset, hardOnset, isHard),
                  smoothstep(float(0.0), float(0.002), absThresh),
                );

                const effAlpha = clamp(
                  albSample.a.mul(tTint.w).mul(surfMask).mul(vFade).mul(flakeKeep).mul(wearScale).mul(distFadeAlpha),
                  0.0,
                  1.0,
                );

                If(effAlpha.greaterThan(float(0.004)), () => {
                  const rmhSample = res.rmhAtlasNode.sample(atlasUv).grad(atlasDdx, atlasDdy);

                  // Directional heightfield micro-self-shadowing + recessed cavity AO (gated by reliefMaxDist!)
                  const reliefShade = float(1.0).toVar();
                  const reliefDistFade = float(1.0).sub(
                    smoothstep(reliefMaxDist.mul(0.55), max(reliefMaxDist, float(1.0)), camDist),
                  );
                  const shadowStr = tRelief.y.mul(reliefDistFade);
                  If(shadowStr.greaterThan(float(0.01)).and(res.uHasRmhAtlas.greaterThan(float(0.5))), () => {
                    const cavityAo = mix(
                      float(1.0).sub(shadowStr.mul(0.46)),
                      float(1.06),
                      smoothstep(float(0.12), float(0.78), rmhSample.r),
                    );
                    const sunShadow = float(1.0).toVar();
                    if (params.uSunDir) {
                      const sunN: any = normalize(params.uSunDir);
                      const sunNProj = max(select(isWallMode, dot(sunN, wNorm), sunN.y), float(0.22));
                      const sLocX = sunN.x.mul(cosY).sub(sunN.z.mul(sinY));
                      const sLocZGround = sunN.x.mul(sinY).add(sunN.z.mul(cosY));
                      const sLocV = select(isWallMode, sunN.y, sLocZGround);
                      const invSpanV = select(isWallMode, tBounds.w.mul(0.5), tXform.y.mul(0.5));
                      const rayD = max(tRelief.x, float(0.018));
                      const duSun = sLocX.div(sunNProj).mul(rayD).mul(tXform.x.mul(0.5));
                      const dvSun = sLocV.div(sunNProj).mul(rayD).mul(invSpanV);

                      const uvS1 = vec2(
                        tUvRect.x.add(clamp(pomU.add(duSun.mul(0.45)), float(0.002), float(0.998)).mul(tUvRect.z)),
                        tUvRect.y.add(clamp(pomV.add(dvSun.mul(0.45)), float(0.002), float(0.998)).mul(tUvRect.w)),
                      );
                      const uvS2 = vec2(
                        tUvRect.x.add(clamp(pomU.add(duSun.mul(1.0)), float(0.002), float(0.998)).mul(tUvRect.z)),
                        tUvRect.y.add(clamp(pomV.add(dvSun.mul(1.0)), float(0.002), float(0.998)).mul(tUvRect.w)),
                      );
                      const hS1 = res.rmhAtlasNode.sample(uvS1).grad(atlasDdx, atlasDdy).r;
                      const hS2 = res.rmhAtlasNode.sample(uvS2).grad(atlasDdx, atlasDdy).r;
                      const occ1 = clamp(hS1.sub(rmhSample.r).sub(0.06).mul(2.8), float(0.0), float(1.0));
                      const occ2 = clamp(hS2.sub(rmhSample.r).sub(0.14).mul(2.2), float(0.0), float(1.0));
                      const directSunGate = params.uSunIntensity
                        ? clamp(params.uSunIntensity, float(0.0), float(1.0)).mul(smoothstep(float(0.05), float(0.25), sunN.y))
                        : smoothstep(float(0.05), float(0.25), sunN.y);
                      const occ = max(occ1, occ2.mul(0.82)).mul(shadowStr).mul(directSunGate);
                      sunShadow.assign(float(1.0).sub(occ.mul(0.62)));
                    }
                    reliefShade.assign(cavityAo.mul(sunShadow));
                  });

                  // Aged sun-fading, pore dirt & tire-track rubber smudging layered ON TOP of surviving road paint!
                  const basePaintRgb = albSample.rgb.mul(tTint.xyz);
                  const paintLuma = basePaintRgb.x.mul(0.299).add(basePaintRgb.y.mul(0.587)).add(basePaintRgb.z.mul(0.114));
                  const sunFadedRgb = mix(basePaintRgb, vec3(paintLuma).mul(0.86).add(vec3(0.07, 0.068, 0.064)), wearable.mul(0.24));
                  const poreDirt = float(1.0).sub(stoneRelief).mul(wearable).mul(0.26);
                  const rubberSmudge = clamp(
                    tireWear.mul(0.42).add(scuffNoise.mul(0.16)).mul(wearable).add(poreDirt),
                    0.0,
                    0.64,
                  );
                  const grimeColor = vec3(0.085, 0.088, 0.094);
                  const weatheredRgb = mix(sunFadedRgb, grimeColor, rubberSmudge);
                  const decalRgb = weatheredRgb.mul(reliefShade);
                  outAlbedo.assign(mix(outAlbedo, decalRgb, effAlpha));

                  const pbrW = effAlpha.mul(rmhSample.a).mul(res.uHasRmhAtlas);
                  const weatheredRough = clamp(rmhSample.g.sub(tireWear.mul(wearable).mul(0.16)), 0.04, 0.98);
                  outRough.assign(mix(outRough, weatheredRough, pbrW));
                  outMetal.assign(mix(outMetal, clamp(rmhSample.b, 0.0, 1.0), pbrW));

                  const decalH = clamp(rmhSample.r.add(tPbr.y), 0.0, 1.0);
                  const hBlend = effAlpha.mul(max(res.uHasRmhAtlas.mul(rmhSample.a), abs(tPbr.y).mul(2.0)));
                  outHeight.assign(mix(outHeight, decalH, clamp(hBlend, 0.0, 1.0)));

                  outMask.assign(max(outMask, effAlpha));
                });
              });
            });
          });
        });
      });
    });

    return DecalSurfaceStruct(outAlbedo, vec4(outRough, outMetal, outHeight, outMask));
  })() as any;

  const decalNormalView = options?.skipNormal
    ? baseSlab.normalView
    : evaluateDecalNormalView(baseSlab.normalView, params);

  const surfVar: any = surfResult.toVar('substrateDecalSurf');
  const rmhMask: any = surfVar.get('rmhMask');

  return {
    slab: {
      albedo: surfVar.get('albedo'),
      roughness: rmhMask.x,
      metalness: rmhMask.y,
      normalView: decalNormalView,
      height: rmhMask.z,
      emissive: baseSlab.emissive,
      displacementY: baseSlab.displacementY,
    },
    decalMask: rmhMask.w,
  };
}

/**
 * Evaluates ONLY the projected decal normal perturbation (Pass 2 / `NORMAL` sub-build)
 * with matching POM UV offset + full steep-slope normal reconstruction (`wNorm * nRaw.z + perturb`)!
 */
export function evaluateDecalNormalView(
  baseNormalView: any,
  params: DecalEvalParams,
): any {
  if (!params.receiveDecals) {
    return baseNormalView;
  }

  const res = params.decals.resources;
  const gridResF = float(res.gridRes);
  const maxCellF = float(res.gridRes - 1);
  const reliefMaxDist = params.uDecalReliefMax ?? float(38.0);
  const normalMaxDist = params.uDecalNormalMax ?? float(65.0);

  return Fn(() => {
    const wp = positionWorld;
    const wNorm = normalWorldGeometry;
    const dpdx = dFdx(wp).toVar();
    const dpdy = dFdy(wp).toVar();

    const outNormal = vec3(baseNormalView).toVar();

    const toCam = cameraPosition.sub(wp);
    const camDist = length(toCam).toVar();
    const withinNormalLod = normalMaxDist.lessThanEqual(float(0.5)).or(camDist.lessThan(normalMaxDist));

    const gx = wp.x.sub(res.uGridBounds.x).mul(res.uGridBounds.z);
    const gz = wp.z.sub(res.uGridBounds.y).mul(res.uGridBounds.w);
    const inGrid = params.uEnabled
      .greaterThan(0.5)
      .and(res.uHasAtlas.greaterThan(0.5))
      .and(res.uHasNormalAtlas.greaterThan(0.5))
      .and(res.uDecalCount.greaterThan(int(0)))
      .and(withinNormalLod)
      .and(gx.greaterThanEqual(float(0.0)))
      .and(gx.lessThan(float(1.0)))
      .and(gz.greaterThanEqual(float(0.0)))
      .and(gz.lessThan(float(1.0)));

    If(inGrid, () => {
      const cx = int(clamp(floor(gx.mul(gridResF)), float(0.0), maxCellF));
      const cz = int(clamp(floor(gz.mul(gridResF)), float(0.0), maxCellF));
      const cell = textureLoad(res.dataTexture, ivec2(cx, cz)).toVar();
      const isOverflow = cell.w.lessThan(float(-1.5));

      If(cell.x.greaterThanEqual(float(-0.5)).or(isOverflow), () => {
        const isGroundFace = smoothstep(float(0.55), float(0.78), wNorm.y).toVar();
        const isWallFace = float(1.0).sub(smoothstep(float(0.25), float(0.55), abs(wNorm.y))).toVar();
        const viewDir = toCam.div(max(camDist, float(0.001))).toVar();
        const normalLodFade = select(
          normalMaxDist.greaterThan(float(0.5)),
          float(1.0).sub(smoothstep(normalMaxDist.mul(0.65), normalMaxDist, camDist)),
          float(1.0),
        ).toVar();

        const iterCount = select(isOverflow, res.uDecalCount, int(4));
        Loop(iterCount, ({ i }) => {
          const k = int(i);
          const slotF = float(-1.0).toVar();
          If(isOverflow, () => {
            slotF.assign(float(k));
          })
            .ElseIf(k.equal(int(0)), () => {
              slotF.assign(cell.x);
            })
            .ElseIf(k.equal(int(1)), () => {
              slotF.assign(cell.y);
            })
            .ElseIf(k.equal(int(2)), () => {
              slotF.assign(cell.z);
            })
            .Else(() => {
              slotF.assign(cell.w);
            });

          If(slotF.lessThan(float(-0.5)), () => {
            Break();
          });

          const idx = int(slotF.add(0.5));
          const { colBase, row } = decalTexelOrigin(idx, res);

          const tBounds = textureLoad(res.dataTexture, ivec2(colBase, row));
          const vNormDist = abs(wp.y.sub(tBounds.y)).mul(tBounds.w);

          If(vNormDist.lessThan(float(1.0)), () => {
            const tXform = textureLoad(res.dataTexture, ivec2(colBase.add(int(1)), row));
            const dx = wp.x.sub(tBounds.x);
            const dz = wp.z.sub(tBounds.z);
            const cosY = tXform.z;
            const sinY = tXform.w;

            const lx = dx.mul(cosY).sub(dz.mul(sinY));
            const lz = dx.mul(sinY).add(dz.mul(cosY));
            const uNorm = lx.mul(tXform.x).mul(0.5).add(0.5);
            const zNorm = lz.mul(tXform.y).mul(0.5).add(0.5);

            const inBox = uNorm
              .greaterThan(float(0.0))
              .and(uNorm.lessThan(float(1.0)))
              .and(zNorm.greaterThan(float(0.0)))
              .and(zNorm.lessThan(float(1.0)));

            If(inBox, () => {
              const tPbr = textureLoad(res.dataTexture, ivec2(colBase.add(int(4)), row));
              const nStr = tPbr.x;
              If(nStr.greaterThan(float(0.01)), () => {
                const tUvRect = textureLoad(res.dataTexture, ivec2(colBase.add(int(2)), row));
                const tTint = textureLoad(res.dataTexture, ivec2(colBase.add(int(3)), row));
                const tRelief = textureLoad(res.dataTexture, ivec2(colBase.add(int(5)), row));

                const isWallMode = tPbr.z.greaterThan(float(0.5)).and(tPbr.z.lessThan(float(1.5)));
                const wallFacing = smoothstep(
                  float(0.28),
                  float(0.68),
                  wNorm.x.mul(sinY).add(wNorm.z.mul(cosY)),
                );
                const surfMask = float(1.0).toVar();
                If(tPbr.z.lessThan(0.5), () => {
                  surfMask.assign(isGroundFace);
                }).ElseIf(isWallMode, () => {
                  surfMask.assign(isWallFace.mul(wallFacing));
                });

                const vNormWall = wp.y.sub(tBounds.y).mul(tBounds.w).mul(0.5).add(0.5);
                const vNorm = select(isWallMode, vNormWall, zNorm);
                const wallDepthNorm = abs(lz).mul(tXform.y);
                const vFade = select(
                  isWallMode,
                  float(1.0).sub(smoothstep(float(0.60), float(1.0), wallDepthNorm)),
                  float(1.0).sub(smoothstep(float(0.65), float(1.0), vNormDist)),
                );

                const dLxDx = dpdx.x.mul(cosY).sub(dpdx.z.mul(sinY));
                const dLzDx = dpdx.x.mul(sinY).add(dpdx.z.mul(cosY));
                const dLxDy = dpdy.x.mul(cosY).sub(dpdy.z.mul(sinY));
                const dLzDy = dpdy.x.mul(sinY).add(dpdy.z.mul(cosY));
                const scaleU = tXform.x.mul(0.5).mul(tUvRect.z);
                const scaleVGround = tXform.y.mul(0.5).mul(tUvRect.w);
                const scaleVWall = tBounds.w.mul(0.5).mul(tUvRect.w);
                const atlasDdx = vec2(
                  dLxDx.mul(scaleU),
                  select(isWallMode, dpdx.y.mul(scaleVWall), dLzDx.mul(scaleVGround)),
                );
                const atlasDdy = vec2(
                  dLxDy.mul(scaleU),
                  select(isWallMode, dpdy.y.mul(scaleVWall), dLzDy.mul(scaleVGround)),
                );

                const { pomU, pomV } = applyDecalParallaxUv(
                  uNorm,
                  vNorm,
                  tRelief.x,
                  tBounds,
                  tXform,
                  isWallMode,
                  tUvRect,
                  atlasDdx,
                  atlasDdy,
                  viewDir,
                  wNorm,
                  camDist,
                  reliefMaxDist,
                  res,
                );

                const atlasUv = vec2(
                  tUvRect.x.add(pomU.mul(tUvRect.z)),
                  tUvRect.y.add(pomV.mul(tUvRect.w)),
                );

                const rawThresh = tRelief.z;
                const absThresh = abs(rawThresh);
                const smoothOnset = smoothstep(
                  absThresh,
                  clamp(absThresh.add(float(0.18)), float(0.08), float(1.0)),
                  params.uRoadWear,
                );
                const hardOnset = step(absThresh, params.uRoadWear);
                const isHard = step(rawThresh, float(-0.001));
                const wearScale = mix(
                  float(1.0),
                  mix(smoothOnset, hardOnset, isHard),
                  smoothstep(float(0.0), float(0.002), absThresh),
                );
                const alpha = res.albedoAtlasNode
                  .sample(atlasUv)
                  .grad(atlasDdx, atlasDdy)
                  .a.mul(tTint.w)
                  .mul(surfMask)
                  .mul(vFade)
                  .mul(wearScale)
                  .mul(normalLodFade);

                If(alpha.greaterThan(float(0.01)), () => {
                  const nRaw = res.normalAtlasNode
                    .sample(atlasUv)
                    .grad(atlasDdx, atlasDdy)
                    .xyz.mul(2.0)
                    .sub(1.0);
                  const groundPerturb = vec3(
                    nRaw.x.mul(cosY).add(nRaw.y.mul(sinY)),
                    float(0.0),
                    nRaw.x.mul(sinY).negate().add(nRaw.y.mul(cosY)),
                  );
                  const wallPerturb = vec3(
                    nRaw.x.mul(cosY),
                    nRaw.y,
                    nRaw.x.mul(sinY).negate(),
                  );
                  const worldPerturb = select(isWallMode, wallPerturb, groundPerturb).mul(nStr);
                  // Preserve true steep bevel angles by weighting wNorm by nRaw.z!
                  const decalWorldN = normalize(wNorm.mul(max(nRaw.z, float(0.08))).add(worldPerturb));
                  const decalViewN = normalize(cameraViewMatrix.mul(vec4(decalWorldN, 0.0)).xyz);
                  outNormal.assign(
                    blendViewNormals(outNormal, decalViewN, clamp(alpha.mul(clamp(nStr, 0.0, 1.0)), 0.0, 1.0)),
                  );
                });
              });
            });
          });
        });
      });
    });

    return outNormal;
  })();
}
