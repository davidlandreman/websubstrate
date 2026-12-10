import * as THREE from 'three';
import { describe, expect, it } from 'vitest';
import {
  SKIN_MASK_ATTR,
  STRAND_TANGENT_ATTR,
  createSubstrateClothMaterial,
  createSubstrateEyeMaterial,
  createSubstrateHairMaterial,
  createSubstrateSkinMaterial,
  createSubstrateStrandHairMaterial,
} from '../src/lib/index';

describe('WebSubstrate Organic & Character BSDF Slabs', () => {
  it('creates a zero-recompile Skin BSDF material with live parameter updates', () => {
    expect(SKIN_MASK_ATTR).toBe('aSkinMask');
    const skin = createSubstrateSkinMaterial({
      baseColor: '#d8a080',
      subsurfaceStrength: 0.6,
      freckles: 0.25,
      useSkinMaskAttribute: true,
      useVertexColor: true,
    });

    expect(skin.material).toBeDefined();
    expect(skin.uniforms.uSubsurfaceStrength.value).toBeCloseTo(0.6);
    expect(skin.uniforms.uFreckles.value).toBeCloseTo(0.25);

    skin.setParams({ freckles: 0.8, stylized: 1.0, ageWrinkles: 0.55 });
    expect(skin.uniforms.uFreckles.value).toBeCloseTo(0.8);
    expect(skin.uniforms.uStylized.value).toBeCloseTo(1.0);
    expect(skin.uniforms.uAgeWrinkles.value).toBeCloseTo(0.55);

    skin.setKeyLightDirection(new THREE.Vector3(2, 3, 1));
    expect(skin.uniforms.uKeyLightDir.value.length()).toBeCloseTo(1.0, 5);
    skin.dispose();
  });

  it('creates an Eye BSDF material with iris/pupil/wetness controls', () => {
    const eye = createSubstrateEyeMaterial({
      irisColor: '#2e6b8a',
      secondaryIrisColor: '#b58d3d',
      pupilDilation: 0.36,
    });

    expect(eye.material).toBeDefined();
    expect(eye.uniforms.uPupilDilation.value).toBeCloseTo(0.36);
    eye.setParams({ pupilDilation: 0.48, stylized: 0.5 });
    expect(eye.uniforms.uPupilDilation.value).toBeCloseTo(0.48);
    expect(eye.uniforms.uStylized.value).toBeCloseTo(0.5);
    eye.dispose();
  });

  it('creates an Anisotropic Hair BSDF material with salt-and-pepper graying', () => {
    const hair = createSubstrateHairMaterial({
      baseColor: '#2a1c14',
      grayness: 0.2,
      useStrandVertexColor: true,
    });

    expect(hair.material).toBeDefined();
    expect(hair.uniforms.uGrayness.value).toBeCloseTo(0.2);
    hair.setParams({ grayness: 0.75, specularIntensity: 0.9 });
    expect(hair.uniforms.uGrayness.value).toBeCloseTo(0.75);
    expect(hair.uniforms.uSpecularIntensity.value).toBeCloseTo(0.9);
    hair.dispose();
  });

  it('creates a Woven Cloth BSDF material supporting cotton/denim/knit/leather weaves', () => {
    const cloth = createSubstrateClothMaterial({
      baseColor: '#2c3e50',
      weaveType: 'denim',
      sheen: 0.5,
    });

    expect(cloth.material).toBeDefined();
    expect(cloth.uniforms.uWeaveType.value).toBe(1);
    cloth.setParams({ weaveType: 'leather', roughness: 0.42 });
    expect(cloth.uniforms.uWeaveType.value).toBe(3);
    expect(cloth.uniforms.uRoughness.value).toBeCloseTo(0.42);
    cloth.dispose();
  });

  it('creates a GPU Camera-Facing Strand Hair BSDF material with Marschner controls', () => {
    expect(STRAND_TANGENT_ATTR).toBe('aStrandTangent');
    const strand = createSubstrateStrandHairMaterial({
      baseColor: '#2d1c13',
      grayness: 0.15,
      minPixelWidthScale: 0.0005,
    });
    expect(strand.material).toBeDefined();
    expect(strand.uniforms.uGrayness.value).toBeCloseTo(0.15);
    strand.setParams({ grayness: 0.65, stylized: 0.5 });
    expect(strand.uniforms.uGrayness.value).toBeCloseTo(0.65);
    expect(strand.uniforms.uStylized.value).toBeCloseTo(0.5);
    strand.dispose();
  });
});
