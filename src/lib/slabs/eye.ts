import * as THREE from 'three';
import { MeshBasicNodeMaterial, MeshPhysicalNodeMaterial } from 'three/webgpu';
import {
  abs,
  atan,
  clamp,
  cos,
  dot,
  float,
  length,
  max,
  mix,
  modelViewMatrix,
  modelWorldMatrix,
  normalLocal,
  normalView,
  normalize,
  positionLocal,
  positionViewDirection,
  pow,
  sin,
  smoothstep,
  sqrt,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
  vertexColor,
} from 'three/tsl';
import { substrateFbm3, substrateValueNoise } from '../core/noise';

export interface SubstrateEyeParams {
  /** Primary iris stroma color (e.g. `#3b6e8c`, `#5e3d24`, `#4b7a4f`). */
  readonly irisColor?: THREE.ColorRepresentation;
  /** Secondary inner collarette iris color (e.g. amber/gold central ring `#b68443`). */
  readonly secondaryIrisColor?: THREE.ColorRepresentation;
  /** Warm ivory sclera base color (default `#eae2d8`). */
  readonly scleraColor?: THREE.ColorRepresentation;
  /** Limbal outer ring darkness in `[0..1]` (default `0.78`). */
  readonly limbalDarkness?: number;
  /** Iris radius in normalized front-hemisphere space (default `0.415`). */
  readonly irisRadius?: number;
  /** Pupil radius fraction of iris radius in `[0.16..0.68]` (default `0.33`). */
  readonly pupilDilation?: number;
  /** Peripheral sclera vascularity & micro-capillary tint in `[0..1]` (default `0.32`). */
  readonly scleraRedness?: number;
  /** Cornea wetness / specular clearcoat intensity in `[0..1]` (default `1.0`). */
  readonly wetness?: number;
  /** Aqueous chamber refraction depth in normalized eyeball radii (default `0.155`). */
  readonly irisDepth?: number;
  /** Light-driven corneal caustic scatter strength inside the concave iris bowl (default `0.85`). */
  readonly causticStrength?: number;
  /** Key light world direction for physical corneal caustic bounce & iris concavity shading. */
  readonly keyLightDir?: readonly [number, number, number];
  /** Photorealistic (0) to Stylized (1) blend (default `0.0`). */
  readonly stylized?: number;
}

export interface SubstrateEyeMaterialHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uIrisColor: any;
    readonly uSecondaryIrisColor: any;
    readonly uScleraColor: any;
    readonly uLimbalDarkness: any;
    readonly uIrisRadius: any;
    readonly uPupilDilation: any;
    readonly uScleraRedness: any;
    readonly uWetness: any;
    readonly uIrisDepth: any;
    readonly uCausticStrength: any;
    readonly uKeyLightDir: any;
    readonly uStylized: any;
  };
  setParams(patch: Partial<SubstrateEyeParams>): void;
  setKeyLightDirection(dir: THREE.Vector3): void;
  dispose(): void;
}

/**
 * UE5 MetaHuman / Substrate-inspired Physically-Based Eye BSDF for Three.js WebGPU.
 *
 * Designed for anatomically contoured eyeballs whose front corneal apex aligns with local `+Z`:
 * - **True 3D Snell Refraction Parallax** (`IOR = 1.376`) refracting the camera ray through the
 *   cornea dome onto a recessed concave iris bowl (zero flat painted-on marble look!).
 * - **Seamless Anatomical Iris Stroma**: multi-scale radial collagen trabeculae fibers, jagged
 *   raised collarette ring, dark Fuchs' crypt pockets, contraction furrows, and soft translucent
 *   corneal-bevel limbus (zero `atan` 9-o'clock seam).
 * - **Dual-Normal Split**: the diffuse base uses a **concave iris bowl + fibrous stroma normal**
 *   while `clearcoatNormalNode` stays on the **smooth convex cornea dome**, producing a razor-sharp
 *   floating studio catchlight over a deeply shadowed concave iris.
 * - **Light-Driven Corneal Caustics** (zero fake neon shadow emissive): light refracts through the
 *   cornea onto the opposite side of the concave iris bowl and dims naturally in socket shadow.
 * - **Living Vascular Sclera**: warm ivory sclera with delicate branching episcleral capillaries,
 *   medial/lateral canthus blush, and soft upper-eyelid ambient occlusion.
 */
export function createSubstrateEyeMaterial(
  options: SubstrateEyeParams = {},
): SubstrateEyeMaterialHandle {
  const uIrisColor = uniform(new THREE.Color(options.irisColor ?? '#3d6b85'));
  const uSecondaryIrisColor = uniform(new THREE.Color(options.secondaryIrisColor ?? '#9a7a42'));
  const uScleraColor = uniform(new THREE.Color(options.scleraColor ?? '#ddd4c9'));
  const uLimbalDarkness = uniform(options.limbalDarkness ?? 0.84);
  const uIrisRadius = uniform(options.irisRadius ?? 0.415);
  const uPupilDilation = uniform(options.pupilDilation ?? 0.33);
  const uScleraRedness = uniform(options.scleraRedness ?? 0.30);
  const uWetness = uniform(options.wetness ?? 1.0);
  const uIrisDepth = uniform(options.irisDepth ?? 0.155);
  const uCausticStrength = uniform(options.causticStrength ?? 0.68);
  const uKeyLightDir = uniform(
    options.keyLightDir
      ? new THREE.Vector3(options.keyLightDir[0], options.keyLightDir[1], options.keyLightDir[2]).normalize()
      : new THREE.Vector3(0.55, 0.62, 0.56).normalize(),
  );
  const uStylized = uniform(options.stylized ?? 0.0);

  // Normalized front-hemisphere local coordinates (+Z = corneal apex)
  const pUnit = normalize(positionLocal);
  const frontMask = smoothstep(-0.05, 0.22, pUnit.z);
  const nLocal = normalize(normalLocal);
  const nView = normalize(normalView);

  // Transform view direction & world key light into eye-local orthonormal basis
  // (works cleanly across any eyeball bone rotation/saccade without matrix inverses!)
  const exV = normalize(modelViewMatrix.mul(vec4(1.0, 0.0, 0.0, 0.0)).xyz);
  const eyV = normalize(modelViewMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz);
  const ezV = normalize(modelViewMatrix.mul(vec4(0.0, 0.0, 1.0, 0.0)).xyz);
  const viewDirV = normalize(positionViewDirection);
  const viewLocal = normalize(vec3(dot(viewDirV, exV), dot(viewDirV, eyV), dot(viewDirV, ezV)));

  const exW = normalize(modelWorldMatrix.mul(vec4(1.0, 0.0, 0.0, 0.0)).xyz);
  const eyW = normalize(modelWorldMatrix.mul(vec4(0.0, 1.0, 0.0, 0.0)).xyz);
  const ezW = normalize(modelWorldMatrix.mul(vec4(0.0, 0.0, 1.0, 0.0)).xyz);
  const lightLocal = normalize(vec3(dot(uKeyLightDir, exW), dot(uKeyLightDir, eyW), dot(uKeyLightDir, ezW)));

  // 1. TRUE 3D SNELL REFRACTION PARALLAX THROUGH CORNEA DOME (IOR = 1.376)
  const baseXY = vec2(pUnit.x, pUnit.y);
  const baseR = length(baseXY);
  const baseRNorm = clamp(baseR.div(max(uIrisRadius, float(0.05))), 0.0, 2.0);
  const corneaDomeMask = float(1.0).sub(smoothstep(0.92, 1.12, baseRNorm)).mul(frontMask);

  // Snell's law: eta = n_air / n_cornea = 1.0 / 1.376 = 0.7267
  const eta = float(0.7267);
  const cosI = clamp(dot(nLocal, viewLocal), 0.05, 1.0);
  const kSnell = max(float(1.0).sub(eta.mul(eta).mul(float(1.0).sub(cosI.mul(cosI)))), float(0.02));
  const refractRay = viewLocal.negate().mul(eta).add(nLocal.mul(eta.mul(cosI).sub(sqrt(kSnell))));

  // Aqueous chamber depth peaks near corneal center and tapers smoothly to zero at limbus
  const chamberHeight = max(float(0.0), float(1.0).sub(clamp(baseRNorm.mul(baseRNorm), 0.0, 1.0)))
    .mul(uIrisDepth)
    .mul(corneaDomeMask);
  // Shift XY along refracted ray toward the recessed iris plane
  const refractShift = vec2(refractRay.x, refractRay.y)
    .div(max(refractRay.z.negate(), float(0.42)))
    .mul(chamberHeight);

  const irisXY = baseXY.add(refractShift);
  const r = length(irisXY);
  const rNorm = clamp(r.div(max(uIrisRadius, float(0.05))), 0.0, 2.0);

  // Seamless periodic unit direction on the iris disk (ZERO atan +-PI seam!)
  const dirUnit = irisXY.div(max(r, float(0.0008)));
  const angle = atan(irisXY.y, irisXY.x);

  // 2. ANATOMICAL MULTI-LAYER IRIS STROMA (Trabeculae Fibers + Jagged Collarette + Crypts)
  // Subtle organic angular twist so collagen fibers meander naturally rather than rigid spokes
  const fiberWarp = substrateValueNoise(dirUnit.mul(3.8).add(vec2(rNorm.mul(1.8), 2.7))).sub(0.5).mul(0.24);
  const cosW = cos(fiberWarp);
  const sinW = sin(fiberWarp);
  const dirWarped = vec2(
    dirUnit.x.mul(cosW).sub(dirUnit.y.mul(sinW)),
    dirUnit.x.mul(sinW).add(dirUnit.y.mul(cosW)),
  );

  // Three seamless radial trabeculae scales (sampled on unit circle * frequency + radial drift!)
  const fCoarse = substrateValueNoise(dirWarped.mul(7.5).add(dirUnit.mul(rNorm.mul(2.1))).add(vec2(4.1, 8.3)));
  const fMed = substrateValueNoise(dirWarped.mul(17.5).add(dirUnit.mul(rNorm.mul(3.4))).add(vec2(15.7, 3.2)));
  const fFine = substrateValueNoise(dirWarped.mul(36.0).add(dirUnit.mul(rNorm.mul(5.2))).add(vec2(29.3, 19.6)));
  const stromaFibers = fCoarse.mul(0.36).add(fMed.mul(0.40)).add(fFine.mul(0.24));

  // Jagged organic collarette boundary (sphincter ridge around r ~ 0.44)
  const collWarp = substrateValueNoise(dirUnit.mul(5.5).add(vec2(11.4, 6.2))).sub(0.5).mul(0.11);
  const collRipple = sin(angle.mul(8.0)).mul(0.018).add(sin(angle.mul(15.0).add(1.7)).mul(0.012));
  const collRadius = float(0.45).add(collWarp).add(collRipple);
  const distColl = abs(rNorm.sub(collRadius));
  const collRidge = float(1.0).sub(smoothstep(0.02, 0.14, distColl));
  const innerZone = float(1.0).sub(smoothstep(collRadius.sub(0.04), collRadius.add(0.08), rNorm));

  // Deep velvety Fuchs' crypts (dark diamond recesses outside the collarette)
  const cryptNoise = substrateFbm3(dirWarped.mul(11.0).add(dirUnit.mul(rNorm.mul(4.5))).add(vec2(7.3, 21.8)));
  const cryptBand = smoothstep(0.34, 0.54, rNorm).mul(float(1.0).sub(smoothstep(0.76, 0.94, rNorm)));
  const crypts = smoothstep(0.58, 0.78, cryptNoise).mul(cryptBand);

  // Subtle concentric contraction furrows in outer ciliary zone
  const furrowWave = abs(sin(rNorm.mul(26.0).add(fCoarse.mul(2.4))));
  const furrows = float(1.0).sub(smoothstep(0.0, 0.16, furrowWave))
    .mul(smoothstep(0.60, 0.78, rNorm))
    .mul(float(1.0).sub(smoothstep(0.86, 0.96, rNorm)));

  // Rich chromatic iris stroma composition:
  // Realistic biological iris pigment is deeper & subtler than flat graphic paint:
  // deep outer ciliary melanin -> layered fibrous mid-stroma -> warm amber/hazel collarette!
  const irisDesat = dot(uIrisColor as any, vec3(0.299, 0.587, 0.114));
  const naturalIrisCol = mix(uIrisColor as any, vec3(irisDesat, irisDesat, irisDesat), float(0.24)).mul(0.68);
  const naturalSecCol = (uSecondaryIrisColor as any).mul(0.76);

  const outerTint = naturalIrisCol.mul(mix(float(0.58), float(1.06), stromaFibers));
  const collaretteTint = mix(naturalIrisCol.mul(1.16), naturalSecCol.mul(1.10), float(0.76));
  const innerIrisCol = mix(naturalSecCol.mul(0.72), naturalIrisCol.mul(0.60), float(0.42));

  let irisCol: any = mix(outerTint, innerIrisCol, innerZone.mul(0.65));
  // Bright fibrous strands & raised collarette ridge
  irisCol = mix(irisCol, collaretteTint, collRidge.mul(0.68).mul(float(0.55).add(fMed.mul(0.45))));
  // Fine radial highlights on top of collagen trabeculae
  irisCol = irisCol.mul(float(0.72).add(pow(stromaFibers, float(1.35)).mul(0.56)));
  // Deepen Fuchs' crypts & contraction furrows for genuine 3D stroma depth
  irisCol = irisCol.mul(float(1.0).sub(crypts.mul(0.44)).sub(furrows.mul(0.20)));

  // Stylized graphic iris blend option
  const stylizedIris = mix(uIrisColor.mul(0.85), uSecondaryIrisColor.mul(1.15), collRidge.mul(0.65));
  irisCol = mix(irisCol, stylizedIris, uStylized.mul(0.72));

  // 3. SOFT TRANSLUCENT LIMBUS & CORNEAL BEVEL
  const limbalBand = smoothstep(0.72, 0.95, rNorm).mul(float(1.0).sub(smoothstep(0.96, 1.07, rNorm)));
  const limbalCol = naturalIrisCol.mul(vec3(0.16, 0.18, 0.22));
  irisCol = mix(irisCol, limbalCol, limbalBand.mul(uLimbalDarkness));

  // Soft dark pupil aperture with subtle inner sphincter rim
  const pupilEdge = clamp(uPupilDilation, 0.16, 0.68);
  const pupilRim = float(1.0).sub(smoothstep(0.0, 0.055, abs(rNorm.sub(pupilEdge))));
  irisCol = irisCol.mul(float(1.0).sub(pupilRim.mul(0.35)));
  const pupilMask = float(1.0).sub(smoothstep(pupilEdge.sub(0.025), pupilEdge.add(0.032), rNorm));
  irisCol = mix(irisCol, vec3(0.005, 0.005, 0.007), pupilMask);

  // 4. LIGHT-DRIVEN CORNEAL CAUSTICS (Opposite-Side Concave Iris Bowl Illumination!)
  // Light entering the convex cornea from `lightLocal.xy` focuses onto the opposite side (-lightLocal.xy)
  // of the concave iris bowl! Tightly gated by forward light so shadowed eyes stay naturally deep!
  const lightXYLen = max(length(vec2(lightLocal.x, lightLocal.y)), float(0.08));
  const oppLightXY = vec2(lightLocal.x.negate(), lightLocal.y.negate()).div(lightXYLen);
  const causticDir = clamp(dot(dirUnit, oppLightXY), 0.0, 1.0);
  const causticAngular = pow(causticDir.mul(0.65).add(0.35), float(2.6));
  const causticRadial = smoothstep(pupilEdge.mul(0.95), pupilEdge.add(0.24), rNorm)
    .mul(float(1.0).sub(smoothstep(0.76, 0.98, rNorm)));
  const frontLightGate = smoothstep(0.05, 0.65, lightLocal.z);
  const upperLidCausticShade = float(1.0).sub(smoothstep(0.02, 0.50, pUnit.y).mul(0.65));

  // Modulate iris diffuse albedo by refracted caustic concentration
  const causticFactor = causticAngular
    .mul(causticRadial)
    .mul(frontLightGate)
    .mul(upperLidCausticShade)
    .mul(uCausticStrength);
  irisCol = irisCol.mul(float(0.84).add(causticFactor.mul(0.62)));

  // 5. ORGANIC LIVING VASCULAR SCLERA (Branching Capillaries + Corner Blush + Lid AO)
  const scleraVec: any = uScleraColor;
  // Slightly warmer yellowish-ivory outer sclera, cleaner ivory near limbus
  const limbusProximity = float(1.0).sub(smoothstep(0.95, 1.38, baseRNorm));
  const outerWarmth = smoothstep(1.08, 1.85, baseRNorm);
  let scleraCol: any = mix(scleraVec, scleraVec.mul(vec3(1.02, 0.96, 0.90)), outerWarmth.mul(0.42));

  // Delicate meandering episcleral micro-capillaries concentrated toward medial/lateral corners!
  const vesselDomain = vec2(pUnit.x.mul(8.5), pUnit.y.mul(13.5));
  const vesselWarp = vec2(
    substrateValueNoise(vesselDomain.mul(0.7).add(vec2(3.1, 9.4))),
    substrateValueNoise(vesselDomain.mul(0.7).add(vec2(14.8, 2.6))),
  ).sub(0.5).mul(1.65);
  const vFieldA = substrateValueNoise(vesselDomain.add(vesselWarp));
  const vFieldB = substrateValueNoise(vesselDomain.mul(1.9).add(vesselWarp.mul(1.4)).add(vec2(7.9, 11.2)));
  const capA = float(1.0).sub(smoothstep(0.0, 0.048, abs(vFieldA.sub(0.5))));
  const capB = float(1.0).sub(smoothstep(0.0, 0.042, abs(vFieldB.sub(0.5)))).mul(0.65);

  const cornerBand = smoothstep(0.28, 0.78, abs(pUnit.x)).mul(float(1.0).sub(smoothstep(0.32, 0.68, abs(pUnit.y))));
  const periphBand = smoothstep(uIrisRadius.mul(1.16), float(0.86), baseR);
  const capillaryMask = max(capA, capB).mul(periphBand).mul(float(0.38).add(cornerBand.mul(0.62)));

  // Soft salmon-pink peripheral conjunctiva blush + crisp fine capillaries
  const pinkBlushCol = scleraVec.mul(vec3(1.0, 0.72, 0.68));
  const capillaryCol = vec3(0.56, 0.14, 0.13);
  scleraCol = mix(scleraCol, pinkBlushCol, periphBand.mul(uScleraRedness).mul(0.45).add(cornerBand.mul(uScleraRedness).mul(0.38)));
  scleraCol = mix(scleraCol, capillaryCol, capillaryMask.mul(uScleraRedness).mul(0.52));

  // Subtle translucent bluish-grey corneal bevel right outside the limbus (anatomical scleral overlap)
  const bevelBand = smoothstep(0.94, 1.03, baseRNorm).mul(float(1.0).sub(smoothstep(1.03, 1.18, baseRNorm)));
  scleraCol = mix(scleraCol, scleraCol.mul(vec3(0.78, 0.82, 0.88)), bevelBand.mul(0.42));

  // Soft anatomical transition from iris across limbus into sclera (smooth corneal overhang)
  const irisMask = float(1.0).sub(smoothstep(0.95, 1.07, rNorm)).mul(frontMask);
  const finalAlbedo = mix(scleraCol, irisCol, irisMask);

  // 6. DUAL-NORMAL SPLIT:
  //    - Base diffuse normal = CONCAVE iris bowl + fine fibrous stroma relief over iris, smooth over sclera!
  //    - Clearcoat normal    = SMOOTH CONVEX cornea dome (`normalView`) for razor-sharp catchlights!
  const irisFiberRelief = stromaFibers.sub(0.5).mul(0.22).add(collRidge.mul(0.18)).sub(crypts.mul(0.24));
  // Concave bowl tilts local normal INWARD toward the pupil (-dirUnit) across the iris ring!
  const concaveTilt = smoothstep(pupilEdge, pupilEdge.add(0.20), rNorm)
    .mul(float(1.0).sub(smoothstep(0.85, 1.02, rNorm)))
    .mul(irisMask)
    .mul(float(0.52).add(irisFiberRelief));
  const irisLocalN = normalize(
    vec3(
      nLocal.x.sub(dirUnit.x.mul(concaveTilt)),
      nLocal.y.sub(dirUnit.y.mul(concaveTilt)),
      max(nLocal.z, float(0.25)),
    ),
  );
  const baseNormalView = normalize(
    exV.mul(irisLocalN.x).add(eyV.mul(irisLocalN.y)).add(ezV.mul(irisLocalN.z)),
  );
  const finalBaseNormal = normalize(mix(nView, baseNormalView, irisMask.mul(float(1.0).sub(pupilMask))));

  // 7. AMBIENT SOCKET OCCLUSION (Upper Lid + Corners) — applied strictly via `aoNode`!
  const upperLidAO = float(1.0).sub(smoothstep(0.04, 0.54, pUnit.y).mul(0.66));
  const lowerLidAO = float(1.0).sub(smoothstep(-0.28, -0.72, pUnit.y).mul(0.28));
  const sideCanthusAO = float(1.0).sub(smoothstep(0.42, 0.84, abs(pUnit.x)).mul(0.40));
  const eyeAO = clamp(upperLidAO.mul(lowerLidAO).mul(sideCanthusAO).add(limbusProximity.mul(0.03)), 0.22, 1.0);

  // 8. ROUGHNESS & ULTRA-CRISP CORNEA CLEARCOAT
  // Sclera is satin-wet tissue (roughness ~0.18 base + glossy wet tear film clearcoat ~0.052);
  // Iris stroma underneath cornea is matte-velvet diffuse (0.50) topped by mirror-smooth cornea clearcoat (0.022)!
  const finalRoughness = mix(float(0.18), float(0.50), irisMask);
  const finalClearcoat = clamp(uWetness, 0.0, 1.0);
  const finalClearcoatRoughness = mix(float(0.052), float(0.022), corneaDomeMask);

  // Light-driven subtle caustic scatter glow ONLY on directly front-lit opposite iris bowl (ZERO glow in shadow!)
  const causticEmissive = irisCol
    .mul(irisMask)
    .mul(float(1.0).sub(pupilMask))
    .mul(causticFactor)
    .mul(float(0.11));

  // Keep uv attribute cleanly bound
  const _keepUv = uv().x.mul(0.0);

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.16,
    metalness: 0.0,
    ior: 1.376,
  });
  material.colorNode = vec4(finalAlbedo.add(vec3(_keepUv)), float(1.0));
  material.normalNode = finalBaseNormal;
  material.aoNode = eyeAO;
  material.roughnessNode = finalRoughness;
  material.metalnessNode = float(0.0);
  material.specularIntensityNode = mix(float(0.85), float(0.35), irisMask);
  material.clearcoatNode = finalClearcoat;
  material.clearcoatRoughnessNode = finalClearcoatRoughness;
  // Clearcoat uses the smooth convex cornea bulge normal (`nView`), decoupling sharp catchlights from concave iris!
  material.clearcoatNormalNode = nView;
  material.emissiveNode = causticEmissive;

  const uniforms = {
    uIrisColor,
    uSecondaryIrisColor,
    uScleraColor,
    uLimbalDarkness,
    uIrisRadius,
    uPupilDilation,
    uScleraRedness,
    uWetness,
    uIrisDepth,
    uCausticStrength,
    uKeyLightDir,
    uStylized,
  };

  return {
    material,
    uniforms,
    setParams(patch: Partial<SubstrateEyeParams>) {
      if (patch.irisColor !== undefined) uIrisColor.value.set(patch.irisColor);
      if (patch.secondaryIrisColor !== undefined) uSecondaryIrisColor.value.set(patch.secondaryIrisColor);
      if (patch.scleraColor !== undefined) uScleraColor.value.set(patch.scleraColor);
      if (patch.limbalDarkness !== undefined) uLimbalDarkness.value = patch.limbalDarkness;
      if (patch.irisRadius !== undefined) uIrisRadius.value = patch.irisRadius;
      if (patch.pupilDilation !== undefined) uPupilDilation.value = patch.pupilDilation;
      if (patch.scleraRedness !== undefined) uScleraRedness.value = patch.scleraRedness;
      if (patch.wetness !== undefined) uWetness.value = patch.wetness;
      if (patch.irisDepth !== undefined) uIrisDepth.value = patch.irisDepth;
      if (patch.causticStrength !== undefined) uCausticStrength.value = patch.causticStrength;
      if (patch.keyLightDir !== undefined) {
        uKeyLightDir.value.set(patch.keyLightDir[0], patch.keyLightDir[1], patch.keyLightDir[2]).normalize();
      }
      if (patch.stylized !== undefined) uStylized.value = patch.stylized;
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

export interface SubstrateEyeOcclusionParams {
  /** Warm deep shadow tint under eyelids (default `#190b08`). */
  readonly shadowColor?: THREE.ColorRepresentation;
  /** Overall shadow opacity multiplier in `[0..1]` (default `0.78`). */
  readonly shadowStrength?: number;
}

export interface SubstrateEyeOcclusionHandle {
  readonly material: MeshBasicNodeMaterial;
  readonly uniforms: {
    readonly uShadowColor: any;
    readonly uShadowStrength: any;
  };
  setParams(patch: Partial<SubstrateEyeOcclusionParams>): void;
  dispose(): void;
}

/**
 * UE5 MetaHuman-style Eye Occlusion / Eyelid Contact Shadow Shell material.
 *
 * Uses soft vertex-alpha occlusion shaped tightly to the upper eyelid overhang, upper lash shadow,
 * and medial/lateral canthus recesses so the eyeball sits warmly grounded inside the socket
 * without turning muddy or grey.
 */
export function createSubstrateEyeOcclusionMaterial(
  options: SubstrateEyeOcclusionParams = {},
): SubstrateEyeOcclusionHandle {
  const uShadowColor = uniform(new THREE.Color(options.shadowColor ?? '#160907'));
  const uShadowStrength = uniform(options.shadowStrength ?? 0.78);

  const vCol = vertexColor();
  // Smooth gamma-shaped vertex alpha so shadow rolls off cleanly without banding
  const softAlpha = clamp(pow(clamp(vCol.a, 0.0, 1.0), float(1.15)).mul(uShadowStrength), 0.0, 0.82);

  const material = new MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.FrontSide,
  });
  material.colorNode = vec4(uShadowColor, float(1.0));
  material.opacityNode = softAlpha;

  return {
    material,
    uniforms: { uShadowColor, uShadowStrength },
    setParams(patch: Partial<SubstrateEyeOcclusionParams>) {
      if (patch.shadowColor !== undefined) uShadowColor.value.set(patch.shadowColor);
      if (patch.shadowStrength !== undefined) uShadowStrength.value = patch.shadowStrength;
    },
    dispose() {
      material.dispose();
    },
  };
}

export interface SubstrateTearMeniscusParams {
  /** Tear film wetness / specular intensity in `[0..1]` (default `1.0`). */
  readonly wetness?: number;
  /** Base translucent sheen opacity at the curved meniscus crest (default `0.26`). */
  readonly opacity?: number;
}

export interface SubstrateTearMeniscusHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uWetness: any;
    readonly uOpacity: any;
  };
  setParams(patch: Partial<SubstrateTearMeniscusParams>): void;
  dispose(): void;
}

/**
 * UE5 MetaHuman-style Tear Line / Tear Meniscus Wet Water-Film material.
 *
 * Designed for a curved meniscus ribbon bridging the lower (and subtle upper) eyelid waterline
 * seamlessly onto the eyeball (`uv.y = 0` skin edge -> `0.5` curved fluid crest -> `1` eyeball edge,
 * `uv.x` tapers softly at inner & outer canthus corners). Ultra-low roughness (`0.015`) + water
 * `IOR = 1.333` catches a crisp continuous shimmering wet line along the lower lid!
 */
export function createSubstrateTearMeniscusMaterial(
  options: SubstrateTearMeniscusParams = {},
): SubstrateTearMeniscusHandle {
  const uWetness = uniform(options.wetness ?? 1.0);
  const uOpacity = uniform(options.opacity ?? 0.26);

  const uvCoord = uv();
  // Cross-section feathering: 0 at both skin & eyeball edges, 1 at concave meniscus crest
  const acrossMask = sin(clamp(uvCoord.y, 0.0, 1.0).mul(Math.PI));
  const acrossSoft = pow(clamp(acrossMask, 0.0, 1.0), float(1.35));
  // Taper cleanly to zero at inner & outer canthus corners so ends never pop out
  const alongFade = smoothstep(0.0, 0.14, uvCoord.x).mul(smoothstep(1.0, 0.86, uvCoord.x));

  // Schlick Fresnel boost along grazing fluid curvature
  const nV = normalize(normalView);
  const vV = normalize(positionViewDirection);
  const fresnel = pow(float(1.0).sub(clamp(abs(dot(nV, vV)), 0.0, 1.0)), float(3.0));

  const alpha = clamp(acrossSoft.mul(alongFade).mul(uOpacity.add(fresnel.mul(0.55))).mul(uWetness), 0.0, 0.88);

  const material = new MeshPhysicalNodeMaterial({
    color: new THREE.Color('#f7ece8'),
    roughness: 0.016,
    metalness: 0.0,
    ior: 1.333,
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  material.roughnessNode = float(0.016);
  material.specularIntensityNode = clamp(uWetness, 0.0, 1.0);
  material.clearcoatNode = clamp(uWetness, 0.0, 1.0);
  material.clearcoatRoughnessNode = float(0.012);
  material.opacityNode = alpha;

  return {
    material,
    uniforms: { uWetness, uOpacity },
    setParams(patch: Partial<SubstrateTearMeniscusParams>) {
      if (patch.wetness !== undefined) uWetness.value = patch.wetness;
      if (patch.opacity !== undefined) uOpacity.value = patch.opacity;
    },
    dispose() {
      material.dispose();
    },
  };
}

export interface SubstrateCaruncleParams {
  /** Moist rose-salmon mucosal tint (default `#c66c67`). */
  readonly baseColor?: THREE.ColorRepresentation;
  /** Wet mucosal sheen in `[0..1]` (default `1.0`). */
  readonly wetness?: number;
}

export interface SubstrateCaruncleHandle {
  readonly material: MeshPhysicalNodeMaterial;
  readonly uniforms: {
    readonly uBaseColor: any;
    readonly uWetness: any;
  };
  setParams(patch: Partial<SubstrateCaruncleParams>): void;
  dispose(): void;
}

/**
 * Medial Lacrimal Caruncle & Plica Semilunaris wet mucosal material for the inner eye corner.
 */
export function createSubstrateCaruncleMaterial(
  options: SubstrateCaruncleParams = {},
): SubstrateCaruncleHandle {
  const uBaseColor = uniform(new THREE.Color(options.baseColor ?? '#c98882'));
  const uWetness = uniform(options.wetness ?? 1.0);

  const uvCoord = uv();
  // Subtle fleshy translucency darkening toward deep recess (`uv.x` near 0)
  const shade = mix(vec3(0.68, 0.44, 0.44), vec3(1.06, 0.96, 0.94), smoothstep(0.15, 0.85, uvCoord.x));

  const material = new MeshPhysicalNodeMaterial({
    roughness: 0.16,
    metalness: 0.0,
    ior: 1.38,
  });
  material.colorNode = vec4((uBaseColor as any).mul(shade), float(1.0));
  material.roughnessNode = float(0.16);
  material.specularIntensityNode = float(0.9);
  material.clearcoatNode = clamp(uWetness.mul(0.92), 0.0, 1.0);
  material.clearcoatRoughnessNode = float(0.055);

  return {
    material,
    uniforms: { uBaseColor, uWetness },
    setParams(patch: Partial<SubstrateCaruncleParams>) {
      if (patch.baseColor !== undefined) uBaseColor.value.set(patch.baseColor);
      if (patch.wetness !== undefined) uWetness.value = patch.wetness;
    },
    dispose() {
      material.dispose();
    },
  };
}
